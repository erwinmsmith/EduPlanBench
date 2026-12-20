"""Checks for transfer commitments, intervention support and exact KT control."""

import unittest
from collections import defaultdict
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import numpy as np

from teaching_pilot.branch_tutor import Edge
from teaching_pilot.retest import (
    integrate_diagnostic,
    intervals,
    lik,
    matrices,
    policy,
    posterior,
    probe,
)
from teaching_pilot.revision_tutor import (
    Revision,
    annotations,
    landmarks,
    transcript_bound,
)
from teaching_pilot.transfer_cycle import (
    Choice,
    calendar,
    candidates,
    ceiling,
    collision_audit,
    run,
    summarize_collisions,
    valid,
)
from teaching_pilot.worksheet import derive


class Cycle(unittest.TestCase):
    def setUp(self):
        self.h = (((1, 0), (6, 0)), ((2, 1),), ((3, 1),), ((4, 0),), ((5, 1),))
        book = SimpleNamespace(text=list("abcdef"), rank=[1, 1, 1, 2, 3, 1])
        spec = [
            ("A", "compare A", [1, 2, 3, 6], [4]),
            ("B", "compare B", [1, 2, 3, 6], [5]),
        ]
        self.c = calendar(book, spec, self.h, (), {i: 0.5 for i in range(1, 7)})
        self.a = Choice(1, "A", 2, 3, "check")
        self.b = Choice(1, "B", 2, 3, "check")

    def test_commitment(self):
        for check, k in ((self.a, 4), (self.b, 5)):
            active = candidates(self.c, 3, {}, {1: check}, set())
            self.assertEqual(list(active[1]), [k])
            self.assertEqual(active[1][k][0].example, 3)

    def test_delayed(self):
        other = Choice(1, "B", 3, 5, "transfer")
        self.assertFalse(valid(self.c, 4, other, {1: self.a}, set()))
        self.c.reuse = True
        self.assertTrue(valid(self.c, 4, other, {1: self.a}, set()))
        self.assertFalse(valid(self.c, 4, other, {1: self.a}, {1}))

    def test_time(self):
        self.assertFalse(valid(self.c, 2, Choice(1, "A", 6, 3, "check"), {}, set()))
        self.assertFalse(valid(self.c, 2, Choice(1, "B", 2, 5, "check"), {}, set()))
        self.assertFalse(valid(self.c, 4, Choice(1, "B", 3, 5, "transfer"), {}, set()))

    def test_sealed(self):
        def coach(c, w, seen, records, closed):
            self.assertTrue(all(c.days[i] < w for i in seen))
            if w == 2:
                return [self.b]
            if w == 4:
                self.assertEqual(records, {1: self.b})
                return [Choice(1, "B", 3, 5, "transfer")]
            return []

        result = run(self.c, self.h, "case", agent=coach)
        self.assertEqual(result["completed"], 1)
        self.assertEqual(ceiling(self.c, self.h), 1)

    def test_failed(self):
        h = (*self.h[:2], ((3, 0),), *self.h[3:])
        for mode in ("schedule", "structural", "shared", "horizon", "local", "scarce"):
            self.assertEqual(run(self.c, h, mode)["transfers"], 0)
        self.assertEqual(ceiling(self.c, h), 0)

    def test_conflict(self):
        def conflict(c, w, seen, records, closed):
            return [self.a, Choice(6, "B", 2, 3, "check")] if w == 2 else []

        with self.assertRaises(ValueError):
            run(self.c, self.h, "case", agent=conflict)

    def test_legacy_collision(self):
        records = defaultdict(lambda: defaultdict(list))
        # Opposite outcomes on two old cases. The same goal-level flag and
        # same latest answer leave no common error to address on probe 3.
        for y in (0, 1):
            seen = {1: y, 6: 1 - y, 2: 1}
            pool = candidates(self.c, 2, seen, {}, set())
            citations = (("old", ((3, (1, 6)),)),)
            past = ((1, y, 0), (6, 1 - y, 0))
            collision_audit(
                self.c, 2, seen, {}, set(), pool, ("c", citations, past), records
            )
        rows = {r["view"]: r for r in summarize_collisions(records)}
        self.assertEqual(rows["legacy"]["disjoint"], 1)
        self.assertEqual(rows["roots"]["repeated"], 0)
        self.assertEqual(rows["roots_goal_flags"]["min_missed"], 0)

    def test_collision_with_roots(self):
        records = defaultdict(lambda: defaultdict(list))
        for y in (0, 1):
            seen = {1: y, 6: 1 - y, 2: 1}
            pool = candidates(self.c, 2, seen, {}, set())
            collision_audit(
                self.c, 2, seen, {}, set(), pool, ("c", (), ((2, 1, 1),)), records
            )
        for r in summarize_collisions(records):
            self.assertEqual(r["min_missed"], 1)
            self.assertEqual(r["disjoint"], 1)

    def test_packing(self):
        h = (*self.h[:3], ((4, 1),), self.h[4])
        self.assertEqual(ceiling(self.c, h), 1)
        for mode in (
            "fixed",
            "scarce",
            "schedule",
            "structural",
            "shared",
            "horizon",
            "local",
        ):
            self.assertEqual(run(self.c, h, mode)["completed"], 1)


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.graph = {
            (): [
                Edge("retry", "One", ("end", 0), 0, False, False),
                Edge("retry", "Two", ("end", 1), 1, True, False),
            ]
        }
        self.targets = {(0, 0): {("check", "total")}, (1, 0): {("close", "")}}

    def test_choices(self):
        for j in (0, 1):
            env = Revision(self.graph, lambda options, j=j: options[j], self.targets)
            self.assertEqual(env.show(), ((), ("retry",)))
            env.ask("retry")
            with self.assertRaises(RuntimeError):
                env.result()
            with self.assertRaises(RuntimeError):
                env.show()
            env.diagnose(("close", ""))
            self.assertEqual(env.result(), (j, (j,)))

    def test_teacher_limit(self):
        self.assertEqual(transcript_bound(self.graph, self.targets), 1)

    def test_percentages(self):
        self.assertEqual(derive([["z", "*", 10, [60, 100]]])["z"], Fraction(6))

    def test_specs(self):
        cases = annotations()
        self.assertEqual(len(cases), len({x["unit"] for x, y in cases}))
        self.assertEqual(len(cases), 20)
        for case, spec in cases:
            self.assertEqual(len(spec["sessions"]), len(spec["openers"]))
            self.assertTrue(all(bool(m) for key, m in landmarks(case, spec)))

    def test_leak(self):
        case = {"steps": [["z", "+", 1, 1]], "draft": [1]}
        spec = {"sessions": [{"replies": [{"0": 2}, {}, {}], "disclosures": [1]}]}
        self.assertEqual(
            [next(iter(m))[0] for _, m in landmarks(case, spec)],
            ["close", "transfer", "transfer"],
        )


class Retest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([0.3, 0.1, 0.4, 0.2])
        self.T = matrices([0.18, 0.94])
        self.z = np.array([[0.1, 0.2], [0.25, 0.55], [0.3, 0.42], [0.97, 0.91]])
        self.tools = [[lik([0.18, 0.9], k)] * 3 for k in (0, 1)]

    def test_order(self):
        swapped = probe(
            (0, 1),
            7,
            {7: (1, 0)},
            {"rate": [0.5]},
            {7: 0},
            np.array([0, 0.2, 0.4, 0.6, 0]),
            0,
        )
        self.assertGreater(swapped[1], swapped[2])

    def test_static(self):
        a, _ = policy(self.p, self.z, self.tools, self.T, "static", 3)
        best = max(
            self.p @ self.T[i] @ self.T[j] @ self.T[k] @ self.z[:, 0]
            for i, j, k in product(range(2), repeat=3)
        )
        self.assertAlmostEqual(self.p @ a[:, 0], best)
        dynamic, _ = policy(self.p, self.z, self.tools, self.T, "joint", 3)
        self.assertGreaterEqual(self.p @ dynamic[:, 0] + 1e-12, best)

    def test_public_target(self):
        _, a = policy(self.p, self.z, self.tools, self.T, "joint", 3)
        changed = self.z.copy()
        changed[:, 1] = 1 - changed[:, 1]
        _, b = policy(self.p, changed, self.tools, self.T, "joint", 3)
        self.assertEqual(a, b)

    def test_average(self):
        p = self.p
        a = self.z[:, 0]
        np.testing.assert_allclose(
            sum((p @ v) * posterior(p, v) for v in (1 - a, a)), p
        )
        one, _ = integrate_diagnostic(p, [a], self.z, self.tools, self.T, 1)
        self.assertAlmostEqual(one["joint"], one["once"])
        self.assertAlmostEqual(one["joint"], one["greedy"])

    def test_transition_free(self):
        r, _ = integrate_diagnostic(
            self.p, [self.z[:, 0]], self.z, self.tools, matrices([0.0, 1.0]), 2
        )
        np.testing.assert_allclose(list(r.values()), 0, atol=1e-12)

    def test_interval(self):
        prefix = [(i, i, 0, 1) for i in range(40)]
        tail = [
            (41, 41, 0, 1),
            (41, 42, 1, 0),
            (42, 43, 1, 1),
            (42, 44, 0, 1),
            (43, 45, 0, 1),
            (43, 46, 0, 0),
        ]
        m = {"pi": [0.5], "E": [[0.2, 0.8]] * 6, "T": [[0.1, 0.9]], "B": [0] * 6}

        def get(seq):
            return next(
                iter(
                    intervals(
                        prefix + seq,
                        40,
                        {i: i - 41 for i in range(41, 47)},
                        m,
                        {"kc": [0, 1], "strata": []},
                        {41: (0, 1), 45: (1, 0)},
                        {42, 43, 44, 46},
                    )
                )
            )

        a = get(tail)
        b = get([(t, q, k, 1 - y) for t, q, k, y in tail])
        self.assertEqual(a.start, b.start)
        self.assertEqual(len(a.appointments), 1)
        self.assertEqual(len(a.appointments[0]), 2)
        self.assertEqual(a.final, ((45, 1),))
        self.assertEqual(a.diagnostic, ((41, 1),))
