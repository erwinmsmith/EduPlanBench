"""Independent checks of teaching permissions, exact deferral and fixed-content bounds."""

import json
import unittest
from dataclasses import replace
from functools import lru_cache
from itertools import permutations, product
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from eduplan_v3.derivation.core import Graph, Request
from eduplan_v3.handoff import source
from eduplan_v3.handoff.core import (
    HISTORY,
    Ledger,
    Synthesis,
    Tutor,
    first_link,
    options,
    replay,
)
from eduplan_v3.handoff.solver import ceiling, compile_tools, factory, solve
from eduplan_v3.seminar.source import interval
from test_derivation import data, materials
from test_seminar import example


def scene(paired=False):
    u = example().lesson
    if paired:
        u = Synthesis(
            u.name,
            u.course,
            u.past,
            u.rules,
            u.contrasts,
            ((3, 4, "compare"), (4, 3, "compare")),
        )
    return Graph(Request(u, u.past, u.cases), ((1, 1), (2, 1)))


def brute(g, counts, loose=False, scripted=False):
    # Explicitly skip one slot at a time. Never use the production queue projection.
    @lru_cache(None)
    def value(s, left, queue, kind):
        remain = [i for i in range(g.n) if not (s.passed | s.failed) & (1 << i)]
        if not remain:
            return 0
        targets = remain
        if kind == "fifo":
            targets = left[:1] or queue[:1]
        choices = []
        for j in targets:
            actions = list(options(g, s, j))
            for src, mode, _ in [first_link(actions)] if scripted else actions:
                gain = (
                    int(src != 0)
                    * counts[j][1]
                    * prod(sum(counts[k]) for k in remain if k != j)
                )
                v = gain
                for y in (0, 1):
                    if counts[j][y]:
                        v += counts[j][y] * value(
                            s.advance(j, src, y, loose, mode == "compare"),
                            left[1:],
                            queue if left else queue[1:],
                            kind,
                        )
                choices.append((gain, v))
        if kind == "fifo" and left:
            choices.append((0, value(s, left[1:], queue + left[:1], kind)))
        return max(choices)[1] if kind == "myopic" else max(v for _, v in choices)

    result = {k: value(Ledger(), (), (), k) for k in ("adaptive", "myopic")}
    result["defer"] = max(
        value(Ledger(), order, (), "fifo") for order in permutations(range(g.n))
    )
    value.cache_clear()
    return result


def best_with_prescribed_origin(g, papers):
    """Brute force preassignments, then grant a different optimal order for every paper."""
    sources = [
        {
            HISTORY if m == 0 else i + 1
            for m, _ in g.forward[j]
            for i in range(g.n)
            if not m or m & (1 << i)
        }
        | {i + 1 for i in range(g.n) if j in g.backward[i] or j in g.contrasts[i]}
        | {0}
        for j in range(g.n)
    ]

    def best(script, marks):
        @lru_cache(None)
        def after(state):
            return max(
                (
                    int(bool(src) and marks[j]) + after(state.advance(j, src, marks[j]))
                    for j in range(g.n)
                    for src, _, _ in options(g, state, j)
                    if src in (0, script[j])
                ),
                default=0,
            )

        v = after(Ledger())
        after.cache_clear()
        return v

    return max(sum(best(script, row) for row in papers) for script in product(*sources))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.exe, cls.bound = compile_tools(d.name)

    def test_previous_samples_excluded(self):
        windows = json.loads(
            Path(source.__file__).with_name("windows.json").read_text()
        )
        self.assertEqual(len(set(windows)), 128)
        for i in range(128):
            a, b = source.interval(i)
            self.assertTrue(0 <= a < b < interval(i)[0] < interval(i, True)[0])
            if i:
                self.assertLess(interval(i - 1, True)[1], a)
            self.assertEqual(len(bytes.fromhex(windows[i])), 32)

    def test_diagnosis_changes_future(self):
        g = scene()
        # Identical correct marks in exactly the same order.
        a = Ledger().advance(0, HISTORY, 1).advance(1, 0, 1)
        b = Ledger().advance(0, 0, 1).advance(1, 0, 1)
        self.assertEqual(a.passed, b.passed)
        self.assertIn(1, [src for src, _, _ in options(g, a, 3)])
        self.assertEqual([src for src, _, _ in options(g, b, 3)], [0])
        c = a.advance(3, 1, 1)
        self.assertTrue(c.passed & 1)
        with self.assertRaises(ValueError):
            c.advance(2, 1, 1)

    def test_error_opens_diagnostic(self):
        g = scene()
        err = Ledger().advance(0, 0, 0)
        self.assertIn("contrast", [k for _, k, _ in options(g, err, 1)])
        self.assertNotIn("apply", [k for _, k, _ in options(g, err, 3)])
        passed = err.advance(1, 1, 1)
        self.assertEqual(passed.pending, 2)
        self.assertEqual([k for _, k, _ in options(g, passed, 2)], ["introduce"])

    def test_comparison_is_not_retroactive(self):
        g = scene(True)
        earlier = Ledger().advance(0, HISTORY, 1)
        separate = earlier.advance(1, HISTORY, 1)
        linked = earlier.advance(1, 1, 1, compare=True)
        self.assertEqual(separate.passed, linked.passed)
        self.assertEqual([k for _, k, _ in options(g, separate, 2)], ["introduce"])
        self.assertIn("apply", [k for _, k, _ in options(g, linked, 2)])
        self.assertFalse(earlier.advance(1, 1, 0, compare=True).comparisons)

    def test_search_vs_all_priorities(self):
        for paired, loose, scripted in [
            (False, False, False),
            (False, True, False),
            (False, False, True),
            (True, False, False),
            (True, False, True),
        ]:
            g = scene(paired)
            for w in [
                ((1, 1),) * 4,
                ((1, 3), (1, 2), (2, 1), (3, 2)),
                ((1, 0), (0, 1), (1, 1), (3, 1)),
            ]:
                result = solve(self.exe, g, w, loose=loose, scripted=scripted)
                self.assertEqual(result.values, brute(g, w, loose, scripted))

    def test_bound_respects_exhaustive_scripts(self):
        g = scene()
        papers = [(1, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 0), (1, 0, 1, 1)]
        v = ceiling(self.bound, g, papers)
        self.assertGreaterEqual(v, best_with_prescribed_origin(g, papers))
        self.assertLessEqual(v, sum(map(sum, papers)))

    def test_realized_trees_and_forgery(self):
        book, tags, guide = materials()
        model = factory(self.exe, {("course", j): (1, 1) for j in range(3, 7)}, None)
        inputs = data()
        cases = [
            replace(t, request=scene().request, history=inputs[1].history)
            for t in inputs
        ]
        for method in ("adaptive", "defer", "myopic"):
            total = 0
            for t in cases:
                tutor = Tutor(model, method, tags, guide)
                log = replay(t, tutor, book, tags, guide)
                total += sum(
                    row.result.mark
                    for row in log
                    if row.result.move.kind != "introduce"
                )
                self.assertCountEqual(
                    [row.result.move.case for row in log], t.request.cases
                )
            self.assertEqual(
                total,
                model(cases[0].request, cases[0].old).values[method],
            )

        class Forged(Tutor):
            def propose(self):
                return replace(super().propose(), follows=99)

        with self.assertRaisesRegex(ValueError, "Unavailable teaching"):
            replay(cases[0], Forged(model, "adaptive", tags, guide), book, tags, guide)
