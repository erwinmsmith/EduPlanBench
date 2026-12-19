"""Reproduce the curriculum filter and compare finite policies to exhaustive search."""

import json
import unittest
from dataclasses import replace
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from eduplan_v3.derivation.core import Graph, Request, Rule
from eduplan_v3.derivation.plan import Planner
from eduplan_v3.derivation.session import Teacher, replay
from eduplan_v3.longitudinal.core import Return
from eduplan_v3.seminar import source
from eduplan_v3.seminar.ceiling import bounds
from eduplan_v3.seminar.core import Agenda, Lesson, project
from eduplan_v3.seminar.solver import (
    compile_solver,
    estimate,
    factory,
    solve,
    verify,
)
from test_derivation import data, materials, sample


def example():
    m = sample().module
    unit = Lesson(
        m.name, m.course, m.past, m.rules, (Rule((4,), 3, "contrast 3 and 4"),)
    )
    return Agenda(unit, frozenset((3, 5)), frozenset((4, 5, 6)))


def record(*stages):
    return SimpleNamespace(
        course="course",
        owner=("x", 1),
        stream=tuple(
            Return((), tuple((i - 1, y) for i, y in stage)) for stage in stages
        ),
    )


class Curriculum(unittest.TestCase):
    def test_receipts(self):
        intervals = []
        for replica, filename in enumerate(("windows.json", "replication.json")):
            digests = json.loads(Path(source.__file__).with_name(filename).read_text())
            self.assertEqual(len(set(digests)), 128)
            self.assertTrue(all(len(bytes.fromhex(h)) == 32 for h in digests))
            intervals.extend(source.interval(i, replica) for i in range(128))
        bounds = sorted(intervals)
        self.assertGreater(bounds[0][0], 0)
        self.assertLess(bounds[-1][1], source.SIZE)
        self.assertTrue(all(a[1] < b[0] for a, b in pairwise(bounds)))
        self.assertTrue(set(source.PANELS).isdisjoint(source.REPLICA))

    def test_runs(self):
        def runs(text):
            lines = (json.dumps({"user_id": i}).encode() for i in text)
            return list(source.complete(b"broken\n" + b"\n".join(lines) + b"\nbroken"))

        self.assertEqual(
            [(k, len(v)) for k, v in runs("aabbccdd")], [("b", 2), ("c", 2)]
        )
        self.assertEqual(runs("abb"), [])
        with self.assertRaises(ValueError):
            runs("acbd")

    def test_no_filter_on_marks(self):
        r = record(((1, 0), (2, 1)), ((3, 0), (4, 0)), ((5, 0),))
        r2 = record(((1, 1), (2, 0)), ((3, 1), (4, 1)), ((5, 1),))
        a, b = (project(rec, example()) for rec in (r, r2))
        self.assertEqual(a.request, b.request)
        self.assertEqual(a.request.cases, (3, 4, 5))
        self.assertEqual(a.old, ((1, 0), (2, 1)))
        self.assertEqual(a.waves, (1, 1, 2))
        self.assertEqual(a.marks, (0, 0, 0))
        # Missing item 4 invalidates the only derivation of shared item 5.
        self.assertIsNone(
            project(record(((1, 1), (2, 1)), ((3, 1),), ((5, 1), (6, 0))), example())
        )
        # Later evidence cannot move back into history.
        self.assertIsNone(
            project(record(((1, 1),), ((2, 1), (3, 1)), ((4, 0), (5, 0))), example())
        )
        self.assertIsNone(
            project(record(((1, 1), (2, 1)), ((3, 0), (4, 1), (5, 1))), example())
        )

    def test_no_bridge_from_contrast(self):
        unit = example()
        r = record(((1, 1), (2, 1)), ((3, 1), (4, 0)), ((5, 1),))
        lesson = replace(
            unit.lesson, rules=unit.lesson.rules[:2] + (Rule((3,), 5, "apply"),)
        )
        self.assertIsNone(project(r, replace(unit, lesson=lesson)))
        g = Graph(Request(unit.lesson, (1, 2), unit.lesson.cases), ((1, 1), (2, 0)))
        self.assertEqual(g.bridge(1, 0, 1, 1)[0], "introduce")
        self.assertEqual(g.bridge(0, 1, 1, 1)[0], "contrast")
        self.assertEqual(g.bridge(8, 1, 8, 1)[0], "introduce")
        self.assertEqual(g.bridge(2, 1, 2, 2)[0], "introduce")

    def test_donor_selection_and_explicit_fallback(self):
        counts = {("g", 1): (4, 2), ("g", 2): (1, 1)}
        refs = {
            "g": [{0: 1}, {0: 0, 1: 1, 2: 1}, {0: 0, 1: 0}],
            "other": [{0: 1, 1: 1}],
        }
        self.assertEqual(estimate("g", (1, 2), counts, refs), (((2, 0), (1, 1)), False))
        self.assertEqual(estimate("g", (1, 2), counts, {}), (((4, 2), (1, 1)), True))
        self.assertEqual(estimate("g", (1, 2), counts), (((4, 2), (1, 1)), False))


class Controllers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = compile_solver(tmp.name)

    def compare(self, g, w):
        expected = Planner(g, counts=w)
        v = expected.optima()
        sol = solve(self.exe, g, w)
        for name, x in sol.values.items():
            self.assertEqual(x, v[name])
        for j, x in enumerate(sol.opening):
            self.assertEqual(
                x,
                expected.value(
                    Planner.start, j, lambda s: expected.solve(s, "adaptive")[0]
                ),
            )
        expected.release()
        return sol

    def test_exhaustive_permutations_and_openings(self):
        u = example().lesson
        req = Request(u, u.past, u.cases)
        for mode in ("thread", "all"):
            for a, b in product((0, 1), repeat=2):
                g = Graph(req, ((1, a), (2, b)), mode)
                for w in (
                    ((1, 1),) * 4,
                    ((0, 1), (1, 0), (1, 1), (1, 2)),
                    ((1, 2), (3, 2), (1, 3), (2, 1)),
                ):
                    self.compare(g, w)
        m = replace(
            u,
            rules=u.rules + (Rule((4, 6), 7, "combine"), Rule((5,), 7, "instead")),
            contrasts=u.contrasts + (Rule((7,), 4, "check"), Rule((6,), 5, "compare")),
        )
        result = self.compare(
            Graph(Request(m, m.past, m.cases), ((1, 1), (2, 1))),
            ((1, 2), (1, 1), (1, 3), (2, 1), (1, 4)),
        )

        self.assertGreater(result.values["adaptive"], result.values["defer"])
        self.assertGreater(result.values["adaptive"], result.values["myopic"])

    def test_identical_papers_do_not_need_replanning(self):
        p = bounds(sample(), ((1, 1), (2, 1)), [(0, 1, 1, 0)] * 3)
        self.assertEqual(p["adaptive"], p["fixed"])
        self.assertEqual(p["gap"], 0)

    def test_replay_zero_mass_and_tree_indexes(self):
        book, tags, guide = materials()
        w = ((0, 1), (3, 0), (1, 1), (3, 1))
        model = factory(self.exe, {("course", j + 3): c for j, c in enumerate(w)})
        for method in ("adaptive", "myopic", "defer", "fixed"):
            for t in data():
                policy = model(t.request, t.old)
                teacher = Teacher(tags, guide, model, method)
                log = replay(t, teacher, book, tags, guide)
                index = 0
                for k, row in enumerate(log):
                    self.assertEqual(
                        row.move.case,
                        t.request.cases[policy.solution.codes[method][index]],
                    )
                    index += 1 + int(method != "fixed" and row.mark) * (
                        (1 << (3 - k)) - 1
                    )
                self.assertCountEqual([step.move.case for step in log], t.request.cases)

    def test_invalid_queue(self):
        g = Graph(sample(), ())
        with self.assertRaisesRegex(ValueError, "Broken FIFO"):
            verify(g, ((1, 1),) * 4, (2, 1) + (0,) * 13, fifo=(0, 1, 2, 3))
