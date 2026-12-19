"""Independent small-menu exhaustive checks for goal delivery and FIFO scheduling."""

import json
import unittest
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import pairwise, permutations
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from eduplan_v3.derivation.core import Rule
from eduplan_v3.goals import source
from eduplan_v3.goals.core import Advisor, cost, curriculum, neighborhood, replay
from eduplan_v3.goals.solver import (
    Problem,
    compile_solver,
    hindsight,
    problem,
    retrospective,
    search,
    verify,
)
from eduplan_v3.handoff.source import interval as third
from eduplan_v3.seminar.source import interval
from test_derivation import data, materials
from test_seminar import example


def exercise():
    t = data()[0]
    return replace(t, request=replace(t.request, module=example().lesson))


def brute(p, papers=()):
    """Keep full papers. Literally pass or teach the next item on each priority list."""
    n = len(p.counts)
    weights = {
        m: papers.count(m)
        if papers
        else prod(pair[int(not (m & 1 << i))] for i, pair in enumerate(p.counts))
        for m in range(1 << n)
    }

    @lru_cache(None)
    def value(rows, done, method, left, queue):
        if done == (1 << n) - 1:
            return 0
        if method == "defer" and left:
            skip = value(rows, done, method, left[1:], queue + left[:1])
        else:
            skip = -1
        if method in ("adaptive", "myopic"):
            actions = [i for i in range(n) if not done & 1 << i]
        else:
            actions = (left or queue)[:1]
        choices = []
        for j in actions:
            after = done | 1 << j
            buckets = defaultdict(list)
            gain = 0
            for row in rows:
                buckets[row & p.batches[j]].append(row)
                gain += weights[row] * sum(
                    1 for m, h in p.goals if m & after == m and (h or m & row)
                )
            future = sum(
                value(tuple(b), after, method, left[1:], queue if left else queue[1:])
                for b in buckets.values()
            )
            choices.append((gain if method == "myopic" else 0, gain + future))
        return max(skip, max(choices)[1])

    rows = tuple(r for r, w in weights.items() if w)
    return {
        name: max(
            value(rows, 0, name, perm, ())
            for perm in (permutations(range(n)) if name in ("defer", "fixed") else [()])
        )
        for name in ("adaptive", "myopic", "defer", "fixed")
    }


class Goals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.exe = compile_solver(d.name)

    def test_receipts(self):
        hashes = json.loads(Path(source.__file__).with_name("windows.json").read_text())
        self.assertEqual(len(set(hashes)), 128)
        self.assertTrue(all(len(bytes.fromhex(x)) == 32 for x in hashes))
        ranges = sorted(
            pair
            for j in range(128)
            for pair in (interval(j), interval(j, True), third(j), source.interval(j))
        )
        self.assertTrue(all(x[1] < y[0] for x, y in pairwise(ranges)))
        self.assertLess(ranges[-1][1], source.SIZE)

    def test_duplicate_goal_holds_both_prerequisites(self):
        req = exercise().request
        lesson = req.module
        rules = (*lesson.rules, Rule((2,), 3, "another source"))
        goals = curriculum(replace(req, module=replace(lesson, rules=rules)))
        self.assertEqual(len(goals), len(curriculum(req)))
        g = next(x for x in goals if x.current == (3,))
        self.assertEqual(g.prior, (1, 2))
        self.assertEqual(len(g.prompts), 2)
        self.assertNotIn(6, neighborhood(goals, 4, "direct"))
        self.assertEqual(neighborhood(goals, 4, "single"), (4,))

    def test_optimality(self):
        t = exercise()
        for mode in ("direct", "single"):
            for weights in (
                ((2, 3), (4, 1), (1, 4), (3, 1)),
                ((0, 1), (1, 0), (1, 3), (2, 2)),
            ):
                p = problem(t.request, t.old, weights, mode)
                answer = search(p, self.exe)
                actual = verify(p, answer)
                self.assertEqual(actual.values, brute(p))
                self.assertEqual(
                    verify(p, search(p, self.exe, partial=True), True).values[
                        "adaptive"
                    ],
                    actual.values["adaptive"],
                )
                with self.assertRaises(ValueError):
                    verify(p, answer.strip() + "b")
                papers = (1, 1, 2, 3, 7, 8, 11, 14)
                self.assertEqual(
                    retrospective(p, papers, self.exe).values, brute(p, papers)
                )

    def test_strict_fifo_gap(self):
        masks = (1, 3, 6, 12, 24, 16)
        batches = tuple(
            sum(1 << k for k in range(5) if abs(i - k) <= 1) for i in range(5)
        )
        p = Problem(((1, 2),) * 5, batches, tuple((m, 0) for m in masks))
        actual = verify(p, search(p, self.exe))
        self.assertEqual(actual.values, brute(p))
        self.assertGreater(actual.values["adaptive"], actual.values["defer"])

    def test_history_leak(self):
        t = exercise()
        bad = replace(t, history=(*t.history, replace(t.history[-1], marks=((2, 0),))))
        with self.assertRaisesRegex(ValueError, "Invalid paper"):
            replay(bad, None, "direct", *materials())

    def test_replay(self):
        t = exercise()
        kit = materials()
        p = problem(t.request, t.old, ((1, 2),) * 4, "direct")
        policy = verify(p, search(p, self.exe))

        def plan(req, past):
            self.assertEqual((req, past), (t.request, t.old))
            return policy.roots["adaptive"]

        logs = []
        for marks in (t.marks, (1,) * 4, (1, 0, 0, 1)):
            log = replay(replace(t, marks=marks), Advisor(plan, *kit), "direct", *kit)
            logs.append(log)
            discussed = set()
            seen = set()
            for x in log:
                discussed.add(x.case)
                self.assertFalse(seen.intersection(dict(x.revealed)))
                seen.update(dict(x.revealed))
                for lesson in x.delivered:
                    self.assertTrue(set(lesson.current) <= discussed)
            self.assertGreater(len(log[0].revealed), 1)
            self.assertEqual(len(seen), 4)
            errors = sum(1 << i for i, y in enumerate(marks) if not y)
            active = tuple(m for m, h in p.goals if h or m & errors)
            self.assertGreaterEqual(cost(log), hindsight(4, active))
            best = min(
                sum(
                    max(order.index(j) + 1 for j in range(4) if m & 1 << j)
                    for m in active
                )
                for order in permutations(range(4))
            )
            self.assertEqual(best, hindsight(4, active))
            self.assertEqual(
                cost(log),
                5 * len(active)
                - sum(
                    (5 - j)
                    for j, x in enumerate(log, 1)
                    for lesson in x.delivered
                    if lesson.corrections
                ),
            )
        self.assertEqual(len({log[0].case for log in logs}), 1)
        self.assertIn("revisit", [x.route for s in logs[1] for x in s.delivered])

        class Fake(Advisor):
            def respond(self, case, feedback):
                super().respond(case, feedback)
                return ()

        with self.assertRaisesRegex(ValueError, "unsupported"):
            replay(t, Fake(plan, *kit), "direct", *kit)
