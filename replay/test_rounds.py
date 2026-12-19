"""Small complete enumerations for full-coverage review planning."""

import unittest
from dataclasses import replace
from functools import partial
from itertools import combinations, pairwise, permutations, product
from math import prod

from eduplan_v3.rounds.audit import compare
from eduplan_v3.rounds.core import Teacher, measure, replay, simulate
from eduplan_v3.rounds.orders import (
    Defer,
    Model,
    Pairs,
    ceiling,
    contrasts,
    independent,
    myopic_bound,
)
from eduplan_v3.rounds.source import manifest
from eduplan_v3.unitreview.core import chapters
from test_unitreview import example


def best_pairs(seq):
    if len(seq) < 2:
        return 0
    return max(
        [best_pairs(seq[1:])]
        + [1 + best_pairs(seq[j + 1 :]) for j in range(1, len(seq)) if seq[0] != seq[j]]
    )


def adaptive_optimum(rows, indices, observed, metric, start):
    if not indices or not rows:
        return len(rows) * metric(start, observed)
    return max(
        sum(
            adaptive_optimum(
                [r for r in rows if r[i] == h],
                tuple(j for j in indices if i != j),
                observed + (h,),
                metric,
                start,
            )
            for h in (0, 1)
        )
        for i in indices
    )


class RoundTests(unittest.TestCase):
    def test_geometry(self):
        all_groups = manifest()
        self.assertEqual(len(all_groups), 18)
        self.assertEqual(
            len({r["answer_receipt"] for r in all_groups.values()}), len(all_groups)
        )
        self.assertEqual(list(all_groups)[-4:], ["alpha", "beta", "gamma", "delta"])

    def test_deletion_dominance(self):
        for length in range(8):
            for ys in product((0, 1), repeat=length):
                for h in (0, 1, None):
                    full = contrasts(h, ys)
                    disjoint = independent(h, ys)
                    self.assertEqual(
                        best_pairs(ys if h is None else (h, *ys)), disjoint
                    )
                    for size in range(len(ys)):
                        for subset in combinations(ys, size):
                            self.assertLessEqual(contrasts(h, subset), full)
                            self.assertLessEqual(independent(h, subset), disjoint)
                    self.assertEqual(
                        max(contrasts(h, v) for v in set(permutations(ys))),
                        ceiling(h, ys),
                    )

    def test_empirical_bounds(self):
        universe = list(product((0, 1), repeat=3))
        for n in range(1, 9):
            for support in combinations(universe, n):
                m = Model(3, support)
                for h in (0, 1):
                    f, d, roots = m.certificate(h)
                    self.assertEqual(
                        f,
                        max(
                            sum(contrasts(h, [y[i] for i in p]) for y in support)
                            for p in permutations(m.ids)
                        ),
                    )
                    self.assertEqual(
                        d, adaptive_optimum(support, m.ids, (), contrasts, h)
                    )
                    self.assertTrue(roots)
                    self.assertLessEqual(myopic_bound(m, h), d)

    def test_exact_independent_values_and_defer_play(self):
        m = Model(4, [(1, 0, 1, 1), (1, 0, 0, 1), (0, 0, 1, 1), (1, 1, 0, 1)])
        p = Pairs(m)
        defer = Defer(m)
        rows = [
            x
            for x in product((0, 1), repeat=4)
            for k in range(
                prod(m.ones[i] if y else m.total - m.ones[i] for i, y in enumerate(x))
            )
        ]
        self.assertEqual(len(rows), m.total**m.n)
        for h in (0, 1, None):
            for metric, solver, order, scale in (
                (contrasts, m.marginal, m.order, m.total ** (m.n - 2)),
                (independent, p.solve, p.fixed, 1),
            ):
                self.assertEqual(
                    order(h)[0] * scale,
                    max(
                        sum(metric(h, tuple(x[j] for j in perm)) for x in rows)
                        for perm in permutations(m.ids)
                    ),
                )
                self.assertEqual(
                    solver(h, m.ids)[0], adaptive_optimum(rows, m.ids, (), metric, h)
                )
            value, priority = defer.optimum(h)
            actual = 0
            for x in rows:
                log = simulate(x, h, defer.choose)
                use = [priority.index(j) for j, y in log]
                self.assertLessEqual(sum(a > b for a, b in pairwise(use)), 1)
                actual += contrasts(h, [y for j, y in log])
            self.assertEqual(actual, value)
            self.assertLessEqual(m.order(h)[0] * (m.total**2), actual)
            self.assertLessEqual(actual, m.marginal(h, m.ids)[0])

    def test_never_see_an_unopened_result(self):
        book, tags, r = example()
        e = dict(chapters(book, tags, r))["cumulative"]
        spec = {
            "mapping": {"g": {str(i): str(i) for i in tags}},
            "prompts": {str(i): "review " + str(i) for i in tags},
        }
        for disjoint in (False, True):
            teacher = Teacher(
                book, tags, spec, lambda y, history: len(history), disjoint=disjoint
            )
            log = replay(book, tags, spec, e, 0, teacher, disjoint=disjoint)
            self.assertEqual([j.video for j in log], ["3", "4", None])
            self.assertEqual(log[1].proposal.previous, None if disjoint else 3)
            other = replace(e, answers=(0, 1, 0))
            alt = replay(
                book,
                tags,
                spec,
                other,
                0,
                Teacher(book, tags, spec, lambda h, s: len(s), disjoint=disjoint),
                disjoint=disjoint,
            )
            self.assertEqual(log[1].proposal, alt[1].proposal)
        with self.assertRaises(ValueError):
            replay(book, tags, spec, e, 0, Teacher(book, tags, spec, lambda h, s: 0))

        class Bad(Teacher):
            def teach(self, *args):
                return replace(super().teach(*args), video=None)

        with self.assertRaises(ValueError):
            replay(book, tags, spec, e, 0, Bad(book, tags, spec, lambda h, s: len(s)))

    def test_fallback_and_reuse(self):
        m = Model(3, [])
        for method in ("fixed", "adaptive", "joint", "greedy", "rescan"):
            self.assertEqual(
                simulate((0, 1, 0), 1, partial(m.choose, method)),
                ((0, 0), (1, 1), (2, 0)),
            )
        self.assertEqual(measure(1, (0, 1))["links"], 2)
        self.assertEqual(measure(1, (0, 1))["pairs"], 1)
        self.assertEqual(measure(1, (0, 1))["distinct"], 1)
        self.assertEqual(compare([1, 0, 2])["drop_one_min"], 1)
        self.assertEqual(compare([])["gain"], 0)


class StrandTests(unittest.TestCase):
    def test_strands_match_each_projection_and_each_fixed_order(self):
        from eduplan_v3.rounds.strands import Strands, advance

        m = Model(4, [(1, 0, 0, 0), (0, 0, 1, 1), (1, 1, 1, 1)])
        strands = Strands(m, (1, 2, 1, 0))
        for s in [(None, 0, 1), (1, None, None), (0, 1, None)]:
            totals = []
            for p in permutations(m.ids):
                a = b = 0
                for ys in product((0, 1), repeat=m.n):
                    w = prod(
                        m.ones[j] if y else m.total - m.ones[j]
                        for j, y in enumerate(ys)
                    )
                    trace = [(j, ys[j]) for j in p]
                    current = s
                    x = z = 0
                    for j, y in trace:
                        current, (r, q) = advance(current, strands.keys[j], y)
                        x += r
                        z += q
                    self.assertEqual(strands.evaluate(s, trace), (x, z))
                    a += w * x
                    b += w * z
                totals.append((a, b))
            self.assertEqual(strands.fixed(s)[0], max(totals))
            self.assertGreaterEqual(strands.plan(s, m.ids, False)[0], max(totals))
            self.assertGreaterEqual(
                strands.plan(s, m.ids, False)[0], strands.plan(s, m.ids, True)[0]
            )

    def test_symmetric_tie_and_personal_totals(self):
        from collections import defaultdict

        from eduplan_v3.rounds.sensitivity import hindsight

        b, tags, r = example()
        e = dict(chapters(b, tags, r))["cumulative"]
        index = {"g": [{3: y, 4: y, 5: y} for y in [0, 1]]}
        reports = defaultdict(list)
        hindsight({e.bank: [(r.owner, e)]}, index, {}, reports)
        row = reports["hindsight"][0]
        self.assertEqual(row["tie_high"], row["fixed_ceiling"])
        self.assertGreater(row["tie_high"], row["tie_low"])
        self.assertEqual(row["tasks"], 1)
