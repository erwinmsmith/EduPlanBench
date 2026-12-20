"""Synthetic evidence, intervention timing and measurement checks."""

import json
import unittest
from dataclasses import replace
from itertools import pairwise, product

import numpy as np

from teaching_pilot.archive_reader import File, match, orders
from teaching_pilot.archive_worker import access, request, staged
from teaching_pilot.case_file import CaseFile, Work, grade, parents, targets
from teaching_pilot.handoff import Session
from teaching_pilot.portfolio_flash import make_request
from teaching_pilot.preparation import sequence
from teaching_pilot.review_schedule import packet, practice, solve, totals


class CaseTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(
            "key",
            "Cost",
            "3+2=6",
            "10",
            (
                ("How many?", "I add 3 and 2 for 5"),
                ("What comes next?", "5 x 2 = 10"),
                ("Good", "Thanks"),
            ),
            "hidden",
        )
        self.case = {
            "steps": [["count", "+", 3, 2], ["price", "*", "count", 2]],
            "draft": [6, "!12"],
        }
        self.row = {
            "probes": ["Add the two groups.", "Each costs p. Find the total."],
            "given": [],
            "worked": [],
        }
        self.spec = {"sessions": [{"replies": [{"0": 5}, {"1": 10}, {}]}]}
        self.truth = targets(
            self.case, self.spec, self.row, 0, [{0}, {1}, set()], "relation"
        )

    def env(self):
        return CaseFile(self.session, self.case, self.row, self.truth)

    def test_evidence_order(self):
        w = Work("model")
        w.observe(0, False, "clear", True)
        w.observe(1, True, "keep", False)
        self.assertEqual(w.target(), ("reuse", {0}))
        w.observe(2, False, "model", False)
        self.assertEqual(w.target(), ("contrast", {0}))
        w.observe(3, False, "clear", True)
        self.assertEqual(w.target(), ("transfer", set()))

    def test_same_numbers_different_support(self):
        changed = {**self.row, "worked": [[0, 0, 0]]}
        alt = targets(self.case, self.spec, changed, 0, [{0}, {1}, set()], "relation")
        self.assertEqual(alt[0][0], "transfer")
        self.assertEqual(self.truth[0][0], "reuse")
        self.assertEqual(
            targets(self.case, self.spec, changed, 0, [{0}, {1}, set()], "value"),
            self.truth,
        )
        bare = targets(
            self.case, self.spec, self.row, 0, [set(), {1}, set()], "relation"
        )
        self.assertEqual(bare[0][0], "justify")

    def test_hidden_and_binding(self):
        env = self.env()
        self.assertIsNone(env.observe()["index"][0][1])
        self.assertNotIn("hidden", str(env.observe()))
        with self.assertRaises(RuntimeError):
            env.score()
        with self.assertRaises(RuntimeError):
            env.worksheet()
        with self.assertRaises(ValueError):
            env.assign(1, "reuse", 1)
        env.read(1)
        self.assertIsNone(env.observe()["index"][0][1])
        with self.assertRaises(ValueError):
            env.read(1)
        env.assign(0, "reuse", 0)
        with self.assertRaises(ValueError):
            env.assign(0, "model")
        self.assertEqual(env.observe()["ready"], {1: ((0, 0),)})
        env.assign(1, "reuse", 1)
        self.assertIn(self.session.turns[0][1], str(env.worksheet()[1]))
        self.assertEqual(env.score()[1]["carried"], 1)
        with self.assertRaises(RuntimeError):
            env.read(0)

    def test_wrong_source_does_not_change_choice_metric(self):
        s = grade({0: ("reuse", 2), 1: ("reuse", 1)}, self.truth, parents(self.case))
        self.assertEqual((s[0]["correct"], s[0]["grounded"]), (1, 0))
        self.assertEqual((s[1]["stale"], s[1]["carried"]), (1, 0))

    def test_alternative_path(self):
        env = self.env()
        env.assign(0, "transfer")
        self.assertFalse(env.observe()["ready"][1])
        env.assign(1, "model")
        self.assertIn(self.row["probes"][0], str(env.worksheet()[1]))
        self.assertNotIn(self.session.turns[0][1], str(env.worksheet()[1]))

    def test_unopened_replies_cannot_change_inputs(self):
        s = self.session
        other = replace(s, turns=(("How many?", "No 5 and 66"), *s.turns[1:]))

        def attrs(s):
            f = File(0, 0, self.case, s.turns, True)
            return f.attributes(0, {1, 2}, True)

        self.assertEqual(attrs(s), attrs(other))

        def msg(s):
            return request(make_request(s, self.case, 0, "full"), [1], "index")

        self.assertEqual(msg(s), msg(other))
        self.assertNotIn(
            "5 x 2", request(make_request(s, self.case, 0, "full"), [], "fixed")
        )

    def test_indices_and_acquisition(self):
        f = File(0, 0, self.case, self.session.turns, True)
        prior = np.array([[0.9, 0.1, 0.5], [0.1, 0.1, 0.5]])
        original = np.array([[0.4, 0.3, 0.2], [0.3, 0.4, 0.1]])
        altered = original.copy()
        altered[:, :2] = 1.0
        self.assertEqual(
            [x[1][0] for x in orders(f, (original, prior))],
            [x[1][0] for x in orders(f, (altered, prior))],
        )
        self.assertEqual(match(self.case, f.turns)[0], ("reuse", 0))

    def test_select_then_commit(self):
        payload = make_request(self.session, self.case, 0, "full")
        messages = []

        def respond(data):
            messages.append(
                json.loads(json.loads(data)["messages"][1]["content"])["records"]
            )
            return [
                '{"read":0}',
                '{"read":-1}',
                '{"activity":"model"}',
                '{"activity":"justify"}',
            ][len(messages) - 1]

        dates, decision, control, failed = staged(payload, respond)
        self.assertEqual(dates, (0,))
        self.assertNotEqual(decision, control)
        self.assertFalse(failed)
        self.assertIsNone(messages[0][0][2])
        self.assertIsNone(messages[2][1][2])
        self.assertIsNone(messages[3][0][2])
        self.assertEqual(messages[3][1][2], self.session.turns[1][1])
        self.assertTrue(staged(payload, lambda p: '{"read":42}')[3])
        self.assertEqual(access(payload, lambda p: '{"read":42}')[1], "{}")

    def test_parent_across_initially_clear_quantity(self):
        graph = {
            "steps": [
                ["box", "+", 1, 2],
                ["group", "*", "box", 2],
                ["final", "+", 3, "group"],
            ],
            "draft": [None, 6, None],
        }
        self.assertEqual(parents(graph), {0: set(), 2: {0}})


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.public = ((0.2, 0.55, 0.4, 0.85), (0.1, 0.59, 0.49, 0.9))
        self.forms = tuple((v,) for v in self.public)
        self.move = (0.15, 0.94)
        self.start = (0.27, 0.52, 0.45)
        self.bank = tuple(
            [(0.25, 0.83), (0.1, 0.6), (0.4, 0.89), (0.34, 0.88)] for k in range(3)
        )

    def plan(self, n=2, h=2, **kwargs):
        return solve(
            self.start,
            self.public,
            kwargs.get("forms", self.forms),
            kwargs.get("tools", self.bank),
            kwargs.get("transition", self.move),
            n,
            h,
            sizes=kwargs.get("sizes"),
        )

    def test_observation_integration(self):
        p = totals((self.public[0],) * 2)
        np.testing.assert_allclose(np.sum(p, axis=0), np.ones(4))
        np.testing.assert_allclose(p[2], np.square(self.public[0]))

    def test_no_learning_no_gain(self):
        for v in self.plan(transition=(0.0, 1.0)).values():
            self.assertAlmostEqual(v["total"], 0.0, places=10)

    def test_hidden_forms_and_nested_plans(self):
        x = self.plan()
        different = self.plan(
            forms=tuple((tuple(1 - z for z in e),) for e in self.public)
        )
        for k, v in x.items():
            self.assertEqual(v["opening"], different[k]["opening"])
            self.assertEqual(v["review"], different[k]["review"])
            self.assertAlmostEqual(v["public_gap"], different[k]["public_gap"])
            self.assertGreaterEqual(v["feedback"], v["repeat"] - 1e-12)
        order = ("adaptive", "trigger_once", "best_once", "after_test", "locked")
        for a, b in pairwise(order):
            self.assertGreaterEqual(x[a]["total"] + 1e-10, x[b]["total"])
        self.assertAlmostEqual(x["locked"]["feedback"], 0.0)
        self.assertAlmostEqual(x["best_once"]["repeat"], 0.0)

    def test_short_horizon_has_no_second_review(self):
        x = self.plan(1, 1)
        for k in ("after_test", "best_once", "trigger_once"):
            self.assertAlmostEqual(x[k]["total"], x["adaptive"]["total"])
        self.assertEqual(x["adaptive"]["repeat"], 0.0)

    def test_packet_against_raw_paths(self):
        items = self.bank[1][:3]
        mass = np.zeros(4)
        mastered = np.zeros(4)
        for path in product((0, 1), repeat=len(items)):
            prob, p = 1.0, self.start[0]
            for item, outcome in zip(items, path, strict=True):
                u, p = practice(p, item, self.move, outcome)
                prob *= u
            mass[sum(path)] += prob
            mastered[sum(path)] += prob * p
        actual = packet(self.start[0], items, self.move)
        np.testing.assert_allclose([v[0] for v in actual], mass)
        np.testing.assert_allclose([v[1] for v in actual], mastered / mass)
        self.assertAlmostEqual(
            packet(self.start[0], items, self.move, True)[0][1], sum(mastered)
        )

    def test_cannot_split_a_date_or_reuse_exercises(self):
        x = self.plan(1, 1, sizes=(2, 2))
        self.assertEqual(x["adaptive"]["repeat"], 0.0)
        with self.assertRaises(ValueError):
            self.plan(
                1, 1, sizes=(2, 3), tools=tuple(self.bank[k][:2] for k in range(3))
            )

    def test_restore_earliest_and_keep_tied_volume(self):
        items = {"kc": [1, 2, 3], "strata": []}
        model = {"pi": [0.37], "T": [self.move], "B": [0] * 4, "E": self.bank[0]}
        tags = {1: (1,), 2: (2,), 3: (3,), 4: (1, 2), 5: (1, 3), 6: (2,)}
        rows = [(t, 9, 1, 0) for t in range(150)] + [
            (150, 2, 2, 1),
            (150, 6, 2, 0),
            (151, 2, 2, 0),
            (152, 4, 1, 0),
            (153, 3, 3, 1),
            (154, 5, 1, 0),
        ]

        def generate(rows):
            return next(
                sequence(
                    rows,
                    items,
                    model,
                    tags,
                    {1: 0, 2: 1, 3: 2, 6: 3},
                    {4: tags[4], 5: tags[5]},
                    {1, 2, 3, 6},
                )
            )

        a = generate(rows)
        self.assertEqual(a.sizes, (2, 1, 1))
        self.assertEqual(a.first_start, (0.37,) * 3)
        self.assertNotEqual(a.first_start, a.start)
        b = generate(rows[:150] + [(t, q, k, 1 - y) for t, q, k, y in rows[150:]])
        self.assertEqual(a.first_start, b.first_start)
        self.assertEqual((a.pre_slots, a.duration), (2, 1))
