import unittest
from collections import Counter
from itertools import product

import numpy as np

from teaching_pilot.booking import run
from teaching_pilot.calendar_kt import (
    design,
    later_first,
    marginal,
    observe,
    reservable,
    rollout,
    schedule,
)
from teaching_pilot.memory import configurations, max_cover, slots
from teaching_pilot.portfolio import Route, course, policy, transcript
from teaching_pilot.retry import recommend
from teaching_pilot.worksheet import Notebook, derive, frontier


class CourseTest(unittest.TestCase):
    def setUp(self):
        self.c = course(
            ((1,), (2,), (3, 4), (5,)),
            (),
            {(1, 2): "compare", (1, 3): "extend", (1, 4): "extend", (1, 5): "follow"},
            {i: str(i) for i in range(1, 6)},
            True,
        )
        self.hist = (((1, 0),), ((2, 1),), ((3, 0), (4, 0)), ((5, 1),))
        self.freq = Counter({(i, y): 0.5 for i in range(1, 6) for y in (0, 1)})

    def test_direction_and_commitment(self):
        def plan(*args):
            return policy("retry", *args, self.freq)

        seq = transcript(self.c, self.hist, plan)
        self.assertEqual(len(seq), 2)
        self.assertEqual([v[2] for v in seq], [0, 1])
        flip = self.hist[:2] + (((3, 1), (4, 1)),) + self.hist[3:]
        self.assertEqual(transcript(self.c, flip, plan)[0][0], seq[0][0])
        self.assertNotIn(Route(3, 4, 5), self.c.routes)
        with self.assertRaises(ValueError):
            transcript(self.c, self.hist, lambda *_: [Route(1, 2, 5)])
        x = run(self.c, self.hist, "matching", self.freq, log=True)
        y = run(self.c, flip, "matching", self.freq, log=True)
        self.assertEqual(x[0][0], y[0][0])

    def test_public_retention(self):
        a = list(slots(self.c, 1, self.freq, "degree"))
        self.assertTrue(all(len(v) <= 1 for v in a))

        def plan(*args):
            return policy("retry", *args, self.freq)

        self.assertEqual(
            transcript(self.c, self.hist, plan),
            transcript(self.c, self.hist, plan, ("degree", 10), self.freq),
        )

    def test_full_menu_information(self):
        edges = [(0, 1), (1, 2), (3, 4)]
        for known in [set(), {0}, {1, 3}, {1, 2, 3}]:
            menus = {
                frozenset(
                    (i, j) if y[i] == 0 else (j, i) for i, j in edges if y[i] != y[j]
                )
                for y in product(range(2), repeat=5)
                if all(y[i] == 1 for i in known)
            }
            self.assertEqual(configurations(edges, known), len(menus))
        self.assertEqual(max_cover([{1}, {2}, {3}, {4}, {5}], 4), 4)

    def test_preserve_rare_check(self):
        a, b = Route(1, 3, 4), Route(2, 3, 4)
        future = Route(1, 3, 5)
        self.assertEqual(
            recommend(((4,), (5,)), {4: [a, b], 5: [future]}, (4,), self.freq), [b]
        )


class WorksheetTest(unittest.TestCase):
    def setUp(self):
        self.steps = [["kept", "-", 18, 9], ["total", "+", "kept", 27]]
        self.case = {
            "steps": self.steps,
            "draft": [9, 45],
            "replies": [{}, {"1": 36}, {"0": "!18", "1": "!45"}],
            "disclosures": [1],
        }

    def test_multiple_and_arithmetic(self):
        self.assertEqual(derive(self.steps)["total"], 36)
        self.assertEqual(frontier(self.steps, [9, 45], False), {("check", "total")})
        self.assertEqual(frontier(self.steps, [9, 36], True), {("transfer", "")})
        self.assertEqual(
            len(frontier([["a", "given", 1], ["b", "given", 2]], [None, None], False)),
            2,
        )

    def test_no_retry_or_progress_signal(self):
        b = Notebook(self.case, ["first", "second", "third"], True)
        self.assertIsNone(b.submit(("check", "total"), [("kept", -1)]))
        self.assertEqual(b.show()[0], ("first", "second"))
        with self.assertRaises(RuntimeError):
            b.grade()
        b.submit(("transfer", ""), [("total", 1)])
        b.submit(("model", "kept"))
        self.assertNotIn("kept", b.record)
        self.assertEqual(b.grade(), [1, 1, 1])
        with self.assertRaises(RuntimeError):
            b.submit(("close", ""))

    def test_no_future_citation(self):
        b = Notebook(self.case, ["x", "y", "z"], True)
        b.submit(("check", "total"), [("kept", 1)])
        b.submit(("transfer", ""))
        b.submit(("model", "kept"))
        self.assertEqual(b.grade(), [0, 0, 1])


class CalendarTest(unittest.TestCase):
    def setUp(self):
        self.m = {"E": [(0.15, 0.85)] * 7, "T": [(0.2, 0.96)], "B": [0] * 7}
        self.c, self.h = design(
            [0.25, 0.4],
            [[0, 1], [2, 3]],
            [[(0, 4)], [(0, 5), (1, 6)]],
            self.m,
            [0.7, 0.7],
        )

    def test_exact_public_plan(self):
        c = self.c
        trans = self.m["T"][0]

        def reward(seq):
            p = np.array(c.start)
            total = 0
            for t, k in enumerate(seq):
                if k < 0:
                    continue
                delta = marginal(p[k], trans)
                total += delta * c.due[t, k] * 0.7
                p[k] += delta
            return total

        optimum = schedule(c, 0, np.array(c.start), [0, 0], trans)
        self.assertAlmostEqual(
            reward(optimum), max(map(reward, product((-1, 0, 1), repeat=2)))
        )

    def test_reschedule_keeps_dose_and_windows(self):
        self.assertEqual(later_first([0, 1], np.array([[1, 2], [0, 2]])), [0, 1])
        self.assertEqual(later_first([0, 1], self.c.due), [1, 0])
        self.assertEqual(list(reservable(self.c, np.array([0, 1]), 0, [0, 0])), [0, 1])
        for mode in ("matched", "matched_greedy", "reverse"):
            stats, seq = rollout(
                self.c, self.h, self.m, mode, np.ones((2, 2)), [0, 1], record=True
            )
            self.assertEqual(stats[1], 2)
            self.assertEqual(len(seq), 2)

    def test_measurement_is_not_practice(self):
        self.assertAlmostEqual(observe(self.m, 4, 0.5, 1), 0.85)
        with self.assertRaises(ValueError):
            design([0.5], [[0]], [[(0, 0)]], self.m, [0.7])
        tape = np.ones((2, 2))
        traces = [
            rollout(
                self.c,
                self.h,
                self.m,
                "adaptive",
                tape,
                [0, 1],
                True,
                exams=np.full(7, y),
            )[1]
            for y in (0.0, 1.0)
        ]
        self.assertEqual(traces[0][0], traces[1][0])
