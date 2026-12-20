"""Isolation, first-use order and exact comparisons on synthetic classrooms."""

import json
import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from teaching_pilot.course_kt import (
    Course,
    Unit,
    Visit,
    calendar,
    certificate,
    exact,
    joint,
    likelihood,
    predictive,
    split,
    transfer,
    update_axis,
    work,
)
from teaching_pilot.course_study import simulate
from teaching_pilot.handoff import Session
from teaching_pilot.lesson_edit import (
    activity_frontier,
    assemble,
    controls,
    export_case,
    optimal_reads,
    score,
)
from teaching_pilot.lesson_worker import play, retrieve, view


class LessonTests(unittest.TestCase):
    def setUp(self):
        self.s = Session(
            "hidden",
            "Travel",
            "2+3=6",
            "10",
            (
                ("How many tickets?", "I add 2 and 3 for 5."),
                ("Their cost?", "Each costs 2 so 5 times 2 makes 10."),
                ("Explain", "My total is 10."),
                ("Check", "Thanks!"),
            ),
            "hidden_grade",
        )
        self.c = {
            "steps": [["tickets", "+", 2, 3], ["price", "*", "tickets", 2]],
            "draft": [6, "!12"],
        }
        self.row = {
            "probes": ["Find the count.", "Find the new cost."],
            "given": [],
            "worked": [],
        }
        self.public = export_case(self.s, self.c, self.row)
        self.truth = {0: ("reuse", {0}), 1: ("reuse", {1})}

    def test_only_visible_quotes_cross_the_boundary(self):
        self.assertNotIn("hidden", json.dumps(self.public))

        def check(mode):
            calls = []

            def ask(payload):
                o = json.loads(payload)
                calls.append(json.loads(o["messages"][1]["content"]))
                return '{"activity":"reuse","date":0}'

            play(self.public, mode, ask)
            return calls[1]["issued_prerequisites"]

        self.assertIsNone(check("latest")[0]["example"])
        self.assertEqual(check("numbers")[0]["example"], ["2", "3", "5"])
        self.assertEqual(check("full")[0]["example"], self.s.turns[0][1])
        self.assertEqual(check("separate"), [])

    def test_legal_query_and_shared_notebook(self):
        calls = []
        answers = iter(
            [
                {"query": "how many tickets"},
                {"query": ""},
                {"activity": "reuse", "date": 0},
                {"query": "their cost"},
                {"query": ""},
                {"activity": "reuse", "date": 1},
            ]
        )

        def ask(payload):
            calls.append(json.loads(json.loads(payload)["messages"][1]["content"]))
            return json.dumps(next(answers))

        seq = play(self.public, "search", ask)
        self.assertEqual([x[2] for x in seq], [(0,), (1,)])
        self.assertIsNone(calls[0]["records"][0][2])
        self.assertEqual(calls[3]["records"][0][2], self.s.turns[0][1])
        self.assertEqual(calls[3]["issued_prerequisites"][0]["date"], 0)
        self.assertEqual(retrieve(self.s.turns, {0, 3}, "cost"), 1)
        self.assertEqual(retrieve(self.s.turns, {0, 3}, ""), -1)
        recent = play(
            self.public,
            "search_newest",
            lambda _: '{"activity":"justify","date":-1}',
            [1, 1],
        )
        self.assertEqual([x[2] for x in recent], [(2,), (1,)])

    def test_other_student_reply_never_used_for_ranking(self):
        edited = (("How many tickets?", "private"), *self.s.turns[1:])
        for func in (
            lambda s: retrieve(s, {3}, "tickets"),
            lambda s: view(s, {3}, "search"),
        ):
            self.assertEqual(func(self.s.turns), func(edited))

    def test_repeated_lookup_is_a_failure(self):
        ans = iter(
            [
                {"read": 0},
                {"read": 0},
                {"activity": "transfer", "date": -1},
                {"read": -1, "type": "json_object"},
                {"activity": "transfer", "date": -1},
            ]
        )
        result = play(self.public, "active", lambda _: json.dumps(next(ans)))
        self.assertEqual([x[3] for x in result], [True, False])
        self.assertEqual(result[0][2], (0,))

    def test_propagation_and_grades(self):
        plan = {0: ("transfer", -1), 1: ("reuse", 1)}
        doc = assemble(self.c, plan, self.s, self.row["probes"])
        self.assertEqual(doc[1]["exercise"], "Find the new cost.")
        g = score(self.c, self.s, self.row["probes"], self.truth, plan)
        self.assertTrue(g[1]["correct"])
        self.assertFalse(g[1]["ready"])
        self.assertEqual(activity_frontier(self.c, plan), ((0, "transfer"),))
        plan[0] = ("reuse", 0)
        self.assertTrue(
            score(self.c, self.s, self.row["probes"], self.truth, plan)[1]["ready"]
        )
        self.assertIsNone(
            assemble(self.c, plan, self.s, self.row["probes"])[1]["exercise"]
        )
        plan[0] = ("reuse", 29)
        self.assertEqual(
            score(self.c, self.s, self.row["probes"], self.truth, plan)[0]["invalid"], 1
        )

    def test_all_orientation_cases_including_ties(self):
        spec = {"sessions": [{"replies": [{"0": 5}, {"1": 10}, {}, {}]}]}
        pairs = list(
            controls(self.s, self.c, spec, self.row, 0, [{0}, {1}, set(), set()])
        )
        self.assertEqual(len(pairs), 3)
        for _, _, _, values in pairs:
            self.assertEqual(len(values), 4)
        first = pairs[0][3]
        self.assertNotEqual(first[0, 1], first[1, 1])

    def test_known_decision_tree(self):
        same = {(i,): 1 for i in range(2)}
        self.assertEqual(optimal_reads(same), (0, 0, 0))
        lookup = {x: x[1] if x[0] else x[2] for x in product((0, 1), repeat=3)}
        self.assertEqual(optimal_reads(lookup), (16, 20, 16))
        with self.assertRaises(ValueError):
            optimal_reads({(0, 1): "a"})


class CourseTests(unittest.TestCase):
    def unit(self, n=2, shift=0, early=False):
        prior = joint((0.45, 0.45))
        e = np.asarray([0.10, 0.50, 0.50, 0.90])
        exam = ((0, 1), e, e, 1)
        u = [Visit(i + shift, (), (0, 1), ()) for i in range(n)]
        if early:
            u.insert(0, Visit(shift - 1, (exam,), (), ()))
        u.append(Visit(shift + n, (exam,), (), ()))
        return Unit(
            prior, tuple(u), tuple(((0.10, 0.90),) * n for _ in range(2)), (0.28, 0.98)
        )

    def test_transition_duality_and_total_probability(self):
        c = Course(self.unit())
        for k in (0, 1):
            p = c.unit.prior
            e = c.reward[-1][0]
            f = update_axis(p, k, c.unit.move)
            self.assertAlmostEqual(f.sum(), 1.0)
            self.assertAlmostEqual(f @ e, p @ update_axis(e, k, c.unit.move, False))
            np.testing.assert_allclose(
                f, split(c, c.initial, k, p[None, :], 1).sum(axis=0)
            )
        self.assertAlmostEqual(likelihood(p[None, :], [e[None, :]] * 2, 0).sum(), 1)

    def test_locked_optimal_value_by_direct_enumeration(self):
        c = Course(self.unit(n=3))
        plans, values = c.schedules(c.initial)
        self.assertEqual(len(plans), 4)
        for seq, v in zip(plans, values, strict=True):
            p = c.unit.prior
            for k in seq:
                p = update_axis(p, k, c.unit.move)
            self.assertAlmostEqual(p @ c.reward[-1][1], c.unit.prior @ v[1])

    def test_tied_assessment_precedes_teaching(self):
        u = self.unit(n=1)
        test = u.visits[-1].tests
        unit = replace(u, visits=(replace(u.visits[0], tests=test), u.visits[-1]))
        c = Course(unit)
        first = u.prior @ test[0][1]
        nxt = update_axis(u.prior, 0, u.move) @ test[0][1]
        self.assertAlmostEqual(exact(c)[0], first + nxt)

    def test_single_review_suffices_for_short_unit(self):
        c = Course(self.unit())
        self.assertEqual(work(c), 8)
        opt, stop, locked = exact(c)
        self.assertAlmostEqual(opt, stop)
        self.assertGreater(stop, locked)
        np.testing.assert_allclose(transfer(c)[0], opt)
        np.testing.assert_allclose(transfer(c)[1], stop)

    def test_shared_course_revision_is_binding(self):
        a, b = Course(self.unit()), Course(self.unit(shift=4))
        gap = certificate([a, b], 1)
        self.assertGreater(gap["bound"], 0)
        self.assertAlmostEqual(gap["local_gap"], 0)
        self.assertAlmostEqual(certificate([a, a], 1)["bound"], 0)

    def test_hidden_parameters_and_observations(self):
        u = self.unit(n=3, early=True)

        def change(v):
            return replace(
                v, tests=tuple((ks, a, 1 - b, 1 - y) for ks, a, b, y in v.tests)
            )

        other = replace(u, visits=tuple(map(change, u.visits)))
        for a, b in zip(transfer(Course(u)), transfer(Course(other)), strict=True):
            self.assertAlmostEqual(a[0], b[0])
        self.assertGreaterEqual(
            transfer(Course(u))[0][0] + 1e-12,
            transfer(Course(u), observe_tests=False)[0][0],
        )
        flipped = replace(
            u,
            visits=tuple(
                replace(v, tests=tuple((k, a, b, 1 - y) for k, a, b, y in v.tests))
                for v in u.visits
            ),
        )
        x, _ = simulate(Course(u), 32, 3)
        y, _ = simulate(Course(flipped), 32, 3)
        for k in x:
            np.testing.assert_allclose(x[k], y[k])
        self.assertFalse(np.allclose(predictive(u), predictive(flipped)))

    def test_no_transition_no_gain(self):
        u = replace(self.unit(3, early=True), move=(0.0, 1.0))
        gain, _ = simulate(Course(u), 32, 1)
        for v in gain.values():
            np.testing.assert_allclose(v, 0, atol=1e-12)

    def test_calendar_hides_future_marks_and_preserves_cross_skill_history(self):
        items = {"kc": [1, 2, 3], "strata": [], "rate": [0.51] * 6}
        model = {
            "pi": [0.45],
            "T": [(0.18, 0.93)],
            "E": [(0.15, 0.85)] * 6,
            "B": [0] * 6,
        }
        pairs = {4: (1, 2), 5: (2, 3)}
        pool = {1: [1], 2: [2, 6], 3: [3]}
        idx = {j: j - 1 for j in range(1, 7)}
        rows = [(t, 8, 1, 0) for t in range(150)]
        rows[99] = (99, 4, 1, 1)
        rows += [(150, 2, 2, 0), (151, 5, 2, 1), (152, 1, 1, 1)]

        def make(s):
            return next(
                calendar(
                    s,
                    items,
                    model,
                    idx,
                    pairs,
                    pool,
                    {(1, 2): [4], (2, 3): [5]},
                    set(pool),
                    [-1, 0, 0.1, 1, 0.5],
                )
            )

        x = make(rows)
        y = make(rows[:150] + [(t, q, k, 1 - z) for t, q, k, z in rows[150:]])
        z = make(rows[:99] + [(99, 4, 1, 0)] + rows[100:])
        np.testing.assert_allclose(x.prior, y.prior)
        self.assertFalse(np.allclose(x.prior, z.prior))
        np.testing.assert_allclose(x.solo_start, z.solo_start)
        self.assertEqual(x.slots, 1)
        self.assertEqual(x.visits[0].choices, (1, 2))
        self.assertEqual(tuple(map(len, x.tools)), (0, 1, 1))
