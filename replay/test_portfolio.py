"""Offline checks for the T1 pilot. Synthetic fixtures only."""

import itertools
import unittest

from eduplan_v3.portfolio import core, edit, proof, source
from eduplan_v3.portfolio.audit import prepare
from eduplan_v3.portfolio.integrated import study
from test_bridge import base_task


def library():
    return {
        "items": [
            {
                "name": "source",
                "ccid": "s",
                "bounds": [0, 9],
                "spans": {"x": [[0, 1]], "y": [[2, 3]]},
            },
            {
                "name": "first",
                "ccid": "a",
                "bounds": [0, 4],
                "spans": {"x": [[1, 2]], "B": [[2, 3]]},
            },
            {
                "name": "second",
                "ccid": "b",
                "bounds": [0, 6],
                "spans": {"x": [[0, 1]], "y": [[1, 2]], "B": [[2, 3]]},
            },
            {
                "name": "third",
                "ccid": "c",
                "bounds": [0, 9],
                "spans": {"x": [[1, 2]], "B": [[2, 3]]},
            },
        ],
        "links": [
            ["x", 0, 1, "u", True],
            ["x", 0, 2, "u", True],
            ["y", 0, 2, "u", True],
            ["x", 0, 3, "u", False],
        ],
    }


class Build(unittest.TestCase):
    def test_course_witness(self):
        target = ("d", "B")
        x = ("d", "x")
        cues = {
            "a": {x, ("e", "z"), ("d", "Bx")},
            "b": {target, x, ("e", "z"), ("d", "Bx")},
        }
        links = source.course_links(
            [("first", ["a"], {x}), ("second", ["b"], {x})], cues, {target: "t"}
        )
        self.assertFalse(links)
        links = source.course_links(
            [("one", ["a", "b"], set()), ("two", ["a", "b"], {x})], cues, {target: "t"}
        )
        self.assertEqual(links["t"], {("x", "a", "b"): ("two", True)})

    def test_coverage_and_partial(self):
        index = (
            {"trial": library()},
            {"v": "s"},
            {"s": {("计算机科学与技术", "x"): [(1, 2)]}},
        )
        segments = [
            {"local_start_time": 0, "start_point": 1, "end_point": 1.9},
            {"local_start_time": 86400, "start_point": 1, "end_point": 2},
        ]
        data = source.build({"trial": base_task()}, index, [(4, [[("v", segments)]])])
        self.assertEqual(data["rows"], 4)
        self.assertEqual(
            data["episodes"][0]["series"], [[0, [[0, []]]], [1, [[0, [("x", 0)]]]]]
        )

    def test_token_boundaries(self):
        rec = {"start": [0, 1, 2], "end": [1, 2, 3], "text": ["堆栈", "堆", "一堆"]}
        expected = {("cs", "堆"): [(1, 2)]}
        self.assertEqual(
            source.mentions(rec, expected, lambda s: {0, len(s)}), expected
        )
        self.assertEqual(len(source.mentions(rec, expected)["cs", "堆"]), 3)

    def test_manifest(self):
        blocks = [(a, b) for values in source.ranges().values() for a, b, h in values]
        for first, second in itertools.combinations(sorted(blocks), 2):
            self.assertLess(first[1], second[0])


class Transitions(unittest.TestCase):
    def setUp(self):
        self.lib = core.Materials(library(), "assessed")

    def test_visibility(self):
        self.assertNotIn(3, self.lib.active)
        self.assertIn(3, core.Materials(library(), "tagged").active)
        env, i = prepare(base_task(), self.lib)
        delta = env.reveal(1, {0: {"x": 0}})
        self.assertEqual(env.submit(i, [("x", 0, 2)]), "progress")
        delta[0].clear()
        self.assertTrue(env.options())
        self.assertEqual(env.reveal(3, {2: {}}), {2: {}})
        self.assertEqual(env.options(), {("x", 0, 1)})
        self.assertFalse(env.draft)
        self.assertEqual(set(env.state["evidence"]), {"A"})
        with self.assertRaises(ValueError):
            env.reveal(3, {2: {}})

    def test_validation_and_delivery(self):
        env = core.Portfolio(base_task(), self.lib)
        self.assertEqual(env.prepare(1), "requires_portfolio")
        env.reveal(1, {0: {"x": 0, "y": 0}})
        self.assertEqual(env.submit(1, [("x", 0, 2)], deliver=True), "prerequisite")
        self.assertFalse(env.issued)
        env.prepare(0)
        for plan in [
            [("x", 0, 2), ("y", 0, 2)],
            [("x", 0, True)],
            [("x", 0, 1), ("x", 0, 2)],
            [("y", 0, 1)],
        ]:
            self.assertEqual(env.submit(1, plan), "invalid")
        self.assertEqual(env.submit(1, [("x", 0, 2)], deliver=True), "progress")
        self.assertEqual(env.submit(1, [("x", 0, 1)]), "invalid")
        self.assertNotIn(2, env.memo)
        env.reveal(2, {0: {"x": 0}})
        self.assertEqual(env.options(), {("x", 0, 1)})

    def test_integrated(self):
        env, i = prepare(base_task(), self.lib)
        env.reveal(0, {0: {"x": 0, "y": 0}})
        claims = [("x", 0, 2), ("y", 0, 2)]
        for clips in [[(2, 0, 2999)], [(2, 1, 3000)], [(2, 0, 9000)], [(1, 0, 3000)]]:
            self.assertEqual(env.submit_lesson(i, clips, claims), "invalid")
        self.assertEqual(
            env.submit_lesson(i, [(2, 0, 3000)], claims, whole=True), "invalid"
        )
        self.assertEqual(
            env.submit_lesson(i, [(2, 0, 6000)], claims, whole=True, deliver=True),
            "progress",
        )
        self.assertEqual(env.issued, {2})

    def test_current_inputs(self):
        rows = []
        changes = []
        episodes = [
            {"series": [[0, [[0, [["x", 0]]]]], [31, [[0, [["y", 0]]]]]]},
            {"series": [[31, [[0, [["y", 0]]]]]]},
        ]
        r = study(base_task(), library(), episodes, changes, rows, whole=False)
        self.assertEqual(r["incompatible_today"], 1)
        self.assertEqual(r["switch_dates"], 1)
        self.assertEqual(rows[1]["recall_days"], 31)
        self.assertEqual(changes[0]["changed"], ["x"])
        self.assertEqual(r["nearest_ms"], 8000)
        self.assertEqual(r["exact_ms"], 7000)


class ExactChecks(unittest.TestCase):
    def test_all_small_graphs_and_ties(self):
        edges = [("x", 1), ("x", 2), ("y", 1), ("y", 2)]
        graphs = [{e for i, e in enumerate(edges) if n & (1 << i)} for n in range(16)]

        def plans(g):
            options = [
                m
                for m in graphs
                if m <= g and len(m) == len({x for x, b in m}) == len({b for x, b in m})
            ]
            return [m for m in options if len(m) == max(map(len, options))]

        for g in graphs:
            self.assertIn(core.maximum(g), plans(g))
            for h in graphs:
                truth = any(a & h <= b for a in plans(g) for b in plans(h))
                self.assertEqual(proof.compatible([g, h]), truth)
        self.assertFalse(proof.compatible([{("x", 1)}, {("x", 1), ("x", 2), ("y", 1)}]))

    def test_multiple_clips_and_ties(self):
        cat = library()
        cat["items"][2].update(
            bounds=[0, 12],
            spans={"B": [[1, 2], [10, 11]], "x": [[0, 1]], "y": [[11, 12]]},
        )
        lib = core.Materials(cat, "assessed")
        e = edit.Editor(lib, "B")
        p = e.solve(lib.choices({0: {"x": 0, "y": 0}}))
        self.assertEqual(edit.duration(p.clips), 4000)
        self.assertEqual(p.possible, {"x": {1, 2}, "y": {2}})
        self.assertEqual(edit.duration([(1, 0, 2000), (1, 1000, 3000)]), 3000)

    def test_brute_force_window_cost(self):
        # Compare with every allowed pair of integer boundaries, independent of DP generation.
        for x, y in itertools.product(range(4), repeat=2):
            cat = library()
            cat["items"][2].update(
                bounds=[0, 4],
                spans={"B": [[1, 2]], "x": [[x, x + 1]], "y": [[y, y + 1]]},
            )
            lib = core.Materials(cat, "assessed")
            e = edit.Editor(lib, "B")
            options = lib.choices({0: {"x": 0, "y": 0}})
            best = e.solve(options)
            pool = [
                (b, i * 1000, j * 1000)
                for b in (1, 2)
                for i, j in itertools.combinations(range(5), 2)
            ]
            found = []
            for b in (1, 2):
                claims = [("x", 0, b), ("y", 0, 2)]
                for pair in itertools.combinations_with_replacement(pool, 2):
                    if edit.verify(lib, "B", options, pair, claims):
                        found.append((edit.duration(pair), b))
            self.assertEqual(edit.duration(best.clips), min(found)[0])
            self.assertEqual(
                best.possible["x"], {b for cost, b in found if cost == min(found)[0]}
            )
