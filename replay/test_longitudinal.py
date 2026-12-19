"""Regression tests for personalized lessons, matched data and diagnostic search."""

import unittest
from dataclasses import replace
from itertools import product

from eduplan_v3.longitudinal.core import (
    Goal,
    Ledger,
    Pair,
    RecentOperation,
    Return,
    evaluate_pair,
    fixed,
    plan,
    play,
    replay,
    timeline,
    valid,
)
from eduplan_v3.longitudinal.memory import (
    collisions,
    flexible,
    rectangles,
    squares,
    summarize,
    transfer_control,
)
from eduplan_v3.longitudinal.search import (
    Series,
    bounds,
    change,
    held_out,
    inspect,
    priority,
    series,
)
from eduplan_v3.longitudinal.source import manifest
from test_transfer import fixture


def event(i, y):
    return Return(((i, ((0, y),)),), ((i, y),))


def sample(a, b, middle=(1,)):
    earlier = tuple(Return(((j + 10, ((0, y),)),), ()) for j, y in enumerate(middle))
    return Pair("class", Goal(0, 1), 0, (event(0, a), *earlier, event(1, b)))


class Review(unittest.TestCase):
    def test_provenance(self):
        self.assertEqual(list(manifest())[-2:], ["release", "repeat"])
        work = [
            {"start": 0, "end": 2, "slot": 1, "marks": [(0, 1)], "paper": [(0, 1)]},
            {"start": 2, "end": 3, "slot": 3, "marks": [(1, 0)], "paper": [(0, 0)]},
        ]
        b = fixture()
        stream = timeline(b, {0: 1, 1: 3}, work)
        self.assertEqual(list(replay("cls", b, stream)), [])
        work[1]["start"] = 3
        self.assertEqual(
            len(list(replay("cls", b, timeline(b, {0: 1, 1: 3}, work)))), 1
        )
        with self.assertRaises(ValueError):
            timeline(b, {0: 1, 1: 2}, work)

    def test_course_and_grades(self):
        b = fixture()
        g = Goal(0, 1)
        for x, y in product(range(2), repeat=2):
            p = plan(b, g, x, y)
            truth = {0: x, 1: y}
            self.assertTrue(valid(b, g, truth, p))
            self.assertIn(p, list(fixed(b, g)))
            self.assertFalse(valid(b, g, {0: 1 - x, 1: y}, p))
            self.assertFalse(valid(b, g, {0: x, 1: 1 - y}, p))
            self.assertFalse(valid(b, g, truth, replace(p, operation="other")))
            self.assertEqual(
                valid(b, g, truth, replace(p, steps=p.steps[::-1])), x == y
            )
        p = plan(b, g, 1, 0)
        a, c = p.steps
        self.assertFalse(
            valid(b, g, {0: 1, 1: 0}, replace(p, steps=(a, replace(c, video="absent"))))
        )

    def test_observations(self):
        b = fixture()
        x = sample(0, 1)
        transcript = []

        class Teacher:
            def respond(self, batch, goals):
                transcript.append((batch, goals))
                return {}

        self.assertEqual(list(play("class", b, x.history, Teacher())), [(x, False)])
        self.assertEqual(
            transcript,
            [(d, (x.goal,) if d == x.history[-1] else ()) for d in x.history],
        )
        self.assertEqual(list(play("class", b, x.history, Ledger(b))), [(x, True)])
        self.assertEqual(list(replay("class", b, x.history)), [x])

    def test_duplicate_stems_excluded(self):
        b = fixture(duplicates=True)
        self.assertEqual(list(replay("cls", b, (event(1, 0), event(3, 1)))), [])

    def test_four_observed_cells(self):
        rows = [sample(a, b) for a, b in product(range(2), repeat=2)]
        self.assertEqual(len(list(rectangles(rows, True))), 1)
        self.assertEqual(len(list(squares(rows, True))), 1)
        self.assertEqual(list(rectangles(rows[:-1], True)), [])
        self.assertEqual(list(squares(rows[:-1], True)), [])
        result, curve = summarize(rows, False)
        self.assertEqual(curve, [2, 2, 4])
        self.assertEqual(result["without_new"], 2)
        self.assertEqual(result["roster_only"], 1)
        self.assertEqual(len(list(collisions(rows, False))), 2)
        self.assertEqual(summarize(rows + [rows[0]], False)[1], [3, 3, 5])
        rows[-1] = sample(1, 1, (0,))
        self.assertEqual(len(list(squares(rows, False))), 1)
        self.assertEqual(list(squares(rows, True)), [])
        self.assertEqual(list(rectangles(rows, True)), [])

    def test_information_leak(self):
        a = sample(1, 1, (0, 1, 0))
        b = sample(0, 1, (0, 1, 0))
        self.assertEqual(summarize([a, b], False)[1], [1, 1, 1, 1, 2])
        b = replace(b, start=1, history=(event(3, 0), *b.history))
        self.assertEqual(summarize([a, b], False)[0]["depth"], 0)
        self.assertEqual(summarize([a, b], True)[0]["depth"], 4)
        self.assertEqual(transfer_control([a], [b])["correct"], 0)

    def test_free_choice_and_compressed_memory(self):
        b = fixture()

        def run(h, agent):
            return list(
                play("class", b, (event(0, h), event(1, 1), event(2, 1)), agent(b))
            )

        p, q = run(0, Ledger)[1:], run(1, Ledger)[1:]
        self.assertFalse(run(0, RecentOperation)[1][1])
        self.assertTrue(evaluate_pair(b, p[0][0], Ledger, True))
        self.assertEqual(
            flexible([[r for r, ok in group] for group in (p, q)])["current"], 2
        )
        self.assertEqual(flexible([[p[0][0]], [q[0][0]]])["current"], 1)

    def test_empty(self):
        self.assertEqual(summarize([], True)[1], [0])
        self.assertEqual(held_out([], [])["total"], 0)


def trajectory(grades):
    return Series("class", "solve", tuple(range(len(grades))), grades, (), ())


class Diagnostics(unittest.TestCase):
    def test_no_fake_transition(self):
        self.assertIsNone(change((1, None, 0)))
        self.assertEqual(change((None, 0, 1)), (1, 2))
        for grades in product(range(2), repeat=4):
            s = trajectory(grades)
            report = inspect(s, priority((3, 1, 2)))
            if len(set(grades)) == 1:
                self.assertEqual(len(report.inspections), 3)
                self.assertIsNone(report.contrast)
            else:
                i, j = report.contrast
                self.assertEqual(i + 1, j)
                self.assertNotEqual(grades[i], grades[j])
                self.assertEqual(len(report.repair), 1)
                self.assertEqual(len(report.explain), 1)

    def test_actions(self):
        s = trajectory((1, 0, 0))
        self.assertEqual(inspect(s, priority((1, 2))).inspections, (1,))
        self.assertEqual(inspect(s, priority((2, 1))).inspections, (2, 1))
        for bad in (-1, 0, 3, None, True):
            with self.assertRaises(ValueError):
                inspect(s, lambda menu, state, j=bad: j)
        stream = (event(0, 1), Return((), ((1, 1), (2, 0))))
        self.assertEqual(list(series("cls", fixture(), stream)), ["concurrent"])

    def test_exact_adaptive_and_fixed(self):
        rows = [trajectory((0, 0, 1, 1)), trajectory((0, 0, 0, 1))]
        scores, examples = bounds(rows, "menu")
        self.assertEqual(
            (scores["fixed"], scores["initial"], scores["adaptive"]), (5, 5, 4)
        )
        self.assertEqual(len(examples), 1)
        rows[1] = replace(rows[1], roster=(3,))
        self.assertEqual(bounds(rows, "roster")[0]["strict_groups"], 0)
        for rows in ([], [trajectory((1, 0))]):
            self.assertEqual(held_out(rows, [trajectory((0, 1))])["adaptive"], 1)


if __name__ == "__main__":
    unittest.main()
