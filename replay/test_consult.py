"""Causal timing, executable materials and shared preparation. No network."""

import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from teaching_pilot.board_plan import compile_plan
from teaching_pilot.consult_actor import Remote, actions, apply, form, message, teach
from teaching_pilot.consult_bounds import Link, sections, solve, verify
from teaching_pilot.consult_paths import disclosed, downstream
from teaching_pilot.consult_policy import policy, replay, signals
from teaching_pilot.consult_study import grade, rosters, schedule
from teaching_pilot.workshop_actor import request
from teaching_pilot.workshop_math import expression, transform
from teaching_pilot.workshop_public import classroom
from teaching_pilot.workshop_records import timeline
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_board import OUTLINE, plan
from test_tutorial_class import lesson


def clinic(*rows):
    topic = lesson(*rows)
    return topic, classroom(topic, None), compile_plan(OUTLINE)


class Consult(unittest.TestCase):
    def test_exact_roster_marginals(self):
        rows = rosters([2, 3, 5])
        self.assertEqual(len(rows), 8)
        for i, n in enumerate((2, 3, 5)):
            self.assertEqual(
                [sum(w for r, w in rows if r[i] == k) for k in range(n)], [30 // n] * n
            )
        with self.assertRaises(ValueError):
            rosters([2, 1])

    def test_independent_cycles_frozen_before_seeing_outcomes(self):
        t = lesson([FIRST, WAIT], [LAST, WAIT], [ERROR, WAIT])
        other = lesson([FIRST, WAIT], [LAST, WAIT])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "schedule.json"
            rows = schedule([t, other], path)
            self.assertEqual(rows, schedule([t, other], path))
            versions = rows[0][2]
            self.assertEqual(len(versions), 3)
            self.assertEqual(sorted(r[0] for r, _ in versions), [0, 1, 2])
            self.assertEqual(sorted(r[1] for r, _ in versions[:2]), [0, 1])
            with self.assertRaises(ValueError):
                schedule([other, t], path)
            data = json.loads(path.read_text())
            data["classes"]["-"][1][0] = data["classes"]["-"][0][0]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                schedule([t, other], path)

    def test_worker_receipt_must_match_the_public_observation(self):
        with tempfile.TemporaryDirectory() as d:
            process = SimpleNamespace(
                stdin=StringIO(), stdout=StringIO('{"key":"wrong"}\n')
            )
            path = Path(d) / "receipt"
            api = Remote(path, process)
            with self.assertRaises(ValueError):
                api.query("consult", [{"round": 1}])
            self.assertFalse(path.exists())

    def test_unopened_quotes_and_future_turns_are_absent(self):
        special = (FIRST[0], "Private comment. 12 + 3 = 15.")
        _, v, p = clinic([special, LAST], [ERROR, WAIT])
        collected = []
        for i in (0, 1):
            slate, records = actions([v], [p], [i], [{}], set(), 1)
            data = message([p], slate, records, set(), 1, [])
            collected.append(request("consult", data))
            self.assertNotIn("Private comment", str(data))
            self.assertNotIn("15 - 5", str(data))
            self.assertEqual([x["review"] for x in slate], ["+"])
        self.assertEqual(*collected)

    def test_opening_a_submission_really_changes_the_next_action(self):
        _, v, p = clinic([FIRST, WAIT])
        for opened in ({}, {(1, 0): 1}):
            a, _ = actions([v], [p], [0], [opened], set(), 2)
            self.assertEqual(bool(opened), any("teach" in x for x in a))

    def test_no_automatic_access_to_a_new_submission_after_review(self):
        _, v, p = clinic([FIRST, ERROR, WAIT])
        a, _ = actions([v], [p], [0], [{(1, 0): 1}], set(), 2)
        self.assertEqual(a[0]["lines"], [(0, 2, 0)])
        self.assertEqual(a[1]["group"][0]["claim"]["turn"], 1)
        b, _ = actions([v], [p], [0], [{(1, 0): 1, (2, 0): 2}], set(), 3)
        self.assertEqual(b[0]["group"][0]["claim"]["move"], "recalculate")

    def test_timing_and_retention(self):
        t, v, p = clinic([FIRST, WAIT, WAIT])
        a, _ = actions([v], [p], [0], [{(1, 0): 1}], set(), 3)
        b, _ = actions([v], [p], [0], [{(1, 0): 1}], set(), 3, True)
        self.assertTrue(a)
        self.assertFalse(b)
        log = teach([v], [p], [0], "order")
        self.assertEqual(grade([t], [0], [0], {0: timeline(t)}, log)["accepted"], 1)
        self.assertEqual(log[0]["issued"], [])
        self.assertFalse(log[2]["issued"])
        log[0]["action"] = "-"
        with self.assertRaises(ValueError):
            grade([t], [0], [0], {0: timeline(t)}, log)

    def test_retraction_survives_delayed_access(self):
        _, v, p = clinic([FIRST, ("Correction?", "It is not 15."), WAIT])
        a, _ = actions([v], [p], [0], [{(1, 0): 2}], set(), 3)
        self.assertFalse(a)

    def test_disclosure_requires_a_calculation(self):
        _, v, p = clinic([FIRST, ("Have you seen 10?", WAIT[1])])
        self.assertNotIn(1, disclosed(p, v, 0, 2, {(1, 0): 1}))
        v["rounds"][1][0]["history"] = [("15 - 5 = 10.", WAIT[1])]
        self.assertIn(1, disclosed(p, v, 0, 2, {(1, 0): 1}))

    def test_live_quantity_through_subtotal(self):
        p = compile_plan(plan("4*2", "s1+4", "43-s2"))
        routes = dict(downstream(p, 0))
        self.assertEqual(transform(routes[2]), transform(expression("43-4-x")))
        self.assertEqual(set(routes), {2})
        self.assertFalse(
            dict(downstream(compile_plan(plan("4*2", "s1+4", "s2-s1")), 0))
        )

    def test_both_lines_are_rebound_for_each_learner(self):
        a = {"check": "12+3", "next": "x-5", "value": "10"}
        b = {"check": "6+2", "next": "x-3", "value": "5"}
        self.assertEqual(apply(a, b), {"x": "8", "y": "5"})
        for bad in (dict(b, check="4*2"), dict(b, next="13-x")):
            with self.assertRaises(ValueError):
                apply(a, bad)

    def test_feedback_uses_only_new_masked_work(self):
        t, _, _ = clinic([FIRST, WAIT, WAIT], [ERROR, WAIT, WAIT])
        data = signals([t], [0], rosters([2]), 3)
        self.assertEqual(data[0], data[1])
        self.assertNotIn("15", str(data))
        self.assertFalse(data[0][1]["+"])
        self.assertFalse(data[0][0]["-"])


@unittest.skipUnless(find_spec("ortools"), "Optional CP-SAT dependency")
class Materials(unittest.TestCase):
    def fork(self):
        a = form({"check": "12+3", "next": "x-5"})
        b = form({"check": "7+3", "next": "x/2"})
        groups = [[set(), {Link(0, i, 1, 0, "+", 1, m)}] for i, m in enumerate([a, b])]
        obs = [[{"+": (label,)}, {"+": ()}] for label in ("stock", "pairs")]
        return groups, obs

    def test_fork_loses_one_even_with_free_reordering(self):
        g, obs = self.fork()
        caps = solve(g)["scores"]
        self.assertEqual(caps, [1, 1])
        prepared = solve(g, mode="prepared", caps=caps)
        shared = solve(g, mode="prepared_feedback", responses=obs, caps=caps)
        self.assertEqual(shared["count"], 1)
        self.assertEqual(prepared["count"], 1)
        self.assertEqual(solve(g, mode="match", caps=caps)["pages"], 3)
        cert = solve(g, mode="feedback", responses=obs, caps=caps)
        self.assertEqual(cert["count"], 2)
        tree, n = policy(obs, cert)
        self.assertEqual(n, 1)
        histories = [
            list(replay(tree, 2, lambda t, op, row=row: row[t - 1][op])) for row in obs
        ]
        self.assertEqual(histories[0][0], histories[1][0])
        self.assertNotEqual(histories[0][1], histories[1][1])
        with self.assertRaises(ValueError):
            policy([obs[0], obs[0]], cert)

    def test_future_difference_cannot_change_today(self):
        g, obs = self.fork()
        obs[1][0] = obs[0][0]
        obs[1][1] = {"+": ("too late",)}
        result = solve(g, mode="feedback", responses=obs, caps=[1, 1])
        self.assertEqual(result["count"], 0)

    def test_roundtrip_and_invalid_claims(self):
        t, _, _ = clinic([FIRST, WAIT], [ERROR, WAIT])
        g = sections([t], [0], rosters([2]))
        cert = json.loads(json.dumps(solve(g)))
        verify(g, cert)
        for field in ("index", "case", "turn"):
            broken = deepcopy(cert)
            broken["paths"][0][-1]["items"][0][field] += 1
            with self.assertRaises(ValueError):
                verify(g, broken)
        cert["paths"][0].pop(0)
        with self.assertRaises(ValueError):
            verify(g, cert)

    def test_method_shared_but_learner_cannot_earn_two_in_a_period(self):
        g, _ = self.fork()
        link = next(iter(g[0][1]))
        g[0][1].add(Link(0, 0, 1, 0, "+", 2, link.method))
        g[0][1].add(Link(1, 0, 1, 0, "+", 2, link.method))
        self.assertEqual(solve([g[0]])["count"], 2)
