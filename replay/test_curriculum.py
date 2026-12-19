"""Synthetic course witnesses, brute-force oracles and feedback isolation."""

import unittest
from dataclasses import replace
from itertools import combinations, permutations, product

from eduplan_v3.curriculum.core import Classroom, Graph, Review, common_order
from eduplan_v3.curriculum.inquiry import Inbox, mixed_cost
from eduplan_v3.curriculum.proof import conflicts, minimum_order
from eduplan_v3.curriculum.revision import forced, options
from eduplan_v3.curriculum.source import assemble, closure, descriptors, headings, join
from eduplan_v3.curriculum.strands import compatible, optimal, sections, twice


def graph(nodes, focus=None, goal=None):
    materials = {}
    for u, xs in nodes.values():
        for x in xs:
            materials.setdefault(str(u), {"cues": {}})["cues"][x] = [
                (x + "vid", [(0, 1)], [])
            ]
    spec = {
        "materials": {u: u for u in materials},
        "nodes": nodes,
        "focus": focus or list(nodes),
        "goal": goal,
    }
    return Graph(spec, materials)


def example():
    return graph(
        {"A": (0, ["x"]), "B": (1, ["x", "y"]), "C": (1, ["y", "z"]), "D": (2, ["z"])}
    )


class SourceTests(unittest.TestCase):
    def test_headings(self):
        self.assertIn("二叉树", headings("第五章 二叉树"))
        self.assertNotIn("树", headings("第五章 二叉树"))
        self.assertIn("队列", headings("4.1 栈与队列"))

    def test_ranges(self):
        self.assertEqual(set(descriptors()), {"fresh", "development", "validation"})

    def test_same_chapter_then_earlier_only(self):
        units = {
            0: {"a": {"x"}, "f": {"m"}},
            1: {"b": {"x", "y"}, "c": {"y", "z"}},
            2: {"d": {"z"}},
            3: {"e": {"z"}},
        }
        self.assertEqual(set(closure(units, 2, {"d"})), set("abcd"))
        units[3]["a"] = {"z"}
        with self.assertRaises(ValueError):
            closure(units, 3, {"e"})

    def test_course_isolation_and_ambiguous_repeats(self):
        k = ("c", 0)
        q = {"ids": [(123, "title")], "topics": {"x"}, "stem": "x"}
        units = {("c", 0): ("A", "L1"), ("c", 1): ("A", "L2"), ("b", 0): ("B", "L1")}
        media = {(u, "D"): {"x": []} for u in units}
        items = {(u, "D"): {"a": q} for u in units}
        data, _ = assemble(({("D", "x"): "T"}, media, {}, units), items)
        self.assertEqual(data["ambiguous"], 1)
        self.assertEqual({g["course"] for g in data["graphs"].values()}, {"b"})
        self.assertEqual({g["panel"] for g in data["graphs"].values()}, {"T", "course"})
        self.assertIn((k, "D"), items)

    def test_edition_requires_title_and_strictly_earlier_contact(self):
        i = ({"v": "cc"}, {"cc": {"c"}})
        aliases = {"a": [("c", "D", 0, 3, "quiz")]}
        observed = {1: ("a", "quiz"), 2: ("a", "other"), 3: ("a", "quiz")}
        g = {
            "k": {
                "nodes": {"a": [0, ["x"]]},
                "course": "c",
                "subject": "D",
                "focus": ["a"],
                "panel": "course",
            }
        }
        seq = [("v", [{"start_point": 0, "end_point": 1, "local_start_time": 0}])]

        def run(day=2, key=1):
            answers = [(f"1970-01-0{day} 00:00:00", f"Pm_{key}", 0)]
            return join([(seq, answers)], i, aliases, observed, g)["episodes"]

        self.assertFalse(run(1))
        self.assertFalse(run(key=2))
        self.assertTrue(run())
        self.assertTrue(run(1, 3))

    def test_simultaneous_conflict_and_later_success(self):
        i = ({}, {})
        aliases = {"a": [("c", "D", 0, 1, "quiz")]}
        g = {
            "k": {
                "nodes": {"a": [0, ["x"]]},
                "course": "c",
                "subject": "D",
                "focus": ["a"],
                "panel": "course",
            }
        }
        rows = [("2020-02-02 12:00:00", "Pm_1", y) for y in [1, 0]]

        def run():
            return join(
                [([], rows)], i, aliases, {1: ("a", "quiz")}, g, submission=True
            )["episodes"]

        self.assertFalse(run())
        rows.append(("2020-02-02 12:01:00", "Pm_1", 1))
        self.assertEqual(run()[0]["series"], [[60_000_000, {"a": [1, True]}]])


class PlanTests(unittest.TestCase):
    def test_operation_specific_transfer(self):
        graph0 = graph({"A": (0, ["x"]), "B": (1, ["x"]), "C": (1, ["x"])})
        g = Graph(
            {**graph0.spec, "skills": {"A": ["s"], "B": ["s"], "C": ["t"]}},
            {str(u): {"cues": {"x": [("v", [(0, 1)], [])]}} for u in [0, 1]},
        )
        r = Review(g, {"A": 1, "B": 0, "C": 0})
        self.assertEqual(r.warm, {"B"})
        self.assertEqual(r.cold, {"C"})
        self.assertEqual(r.verify(r.plan())["starts"], 1)
        with self.assertRaises(ValueError):
            r.verify(
                [replace(s, operation="t") if s.case == "B" else s for s in r.plan()]
            )

    def test_unlabelled_pairs_do_not_transfer(self):
        g = Graph(
            {
                "focus": ["b"],
                "nodes": {"a": [0, ["x"]], "b": [0, ["x"]]},
                "materials": {"0": "m"},
                "skills": {},
            },
            {"m": {"cues": {"x": [("v", [(0, 1)], [])]}}},
        )
        self.assertEqual(g.active({"a": 1, "b": 0}), {"b": 0})

    def test_no_missing_intermediate_shortcut(self):
        g = graph({"A": (0, ["x"]), "B": (1, ["x", "y"]), "C": (2, ["y"])}, ["C"])
        self.assertEqual(g.active({"A": 1, "C": 0}), {"C": 0})
        self.assertEqual(len(g.active({"A": 1, "B": 0, "C": 0})), 3)
        self.assertNotIn("C", g.links["B"])

    def test_reveal_never_corrects_and_commit_is_atomic(self):
        g = example()
        env = Classroom(g)
        x = env.reveal(1, {"B": 0})
        x["B"] = 1
        r = Review(g, {"B": 0})
        self.assertEqual(env.submit(r.plan())["starts"], 1)
        with self.assertRaises(ValueError):
            env.submit([])
        self.assertEqual(env.draft, tuple(r.plan()))
        env.reveal(2, {"A": 1})
        self.assertIsNone(env.draft)
        self.assertEqual(env.submit(Review(g, {"B": 0, "A": 1}).plan())["starts"], 0)
        with self.assertRaises(ValueError):
            env.reveal(2, {"C": 1})
        with self.assertRaises(ValueError):
            env.reveal(3, {"X": 1})

    def test_no_empty_success(self):
        g = graph({"A": (0, ["x"]), "B": (1, ["x"])}, ["B"])
        runner = Classroom(g)
        runner.reveal(0, {"A": 1})
        with self.assertRaises(ValueError):
            runner.submit([])
        runner.reveal(1, {"B": 1})
        with self.assertRaises(ValueError):
            runner.submit([])

    def test_terminal_must_address_the_goal(self):
        g = graph({"A": (0, ["x"]), "B": (1, ["x", "y"])}, ["B"], "y")
        r = Review(g, {"A": 1, "B": 0})
        a, b = r.plan()
        self.assertEqual(b.topic, "x")
        self.assertEqual(b.application, (("y", "yvid"),))
        with self.assertRaises(ValueError):
            r.verify([a, replace(b, application=())])
        with self.assertRaises(ValueError):
            r.verify([a, replace(b, video="other")])

    def test_connected_review_and_no_future_witness(self):
        g = example()
        r = Review(g, {"A": 1, "B": 0, "C": 0, "D": 0})
        plan = r.plan()
        self.assertEqual(r.dist["D"], 3)
        self.assertEqual(r.verify(plan)["grounded"], 3)
        with self.assertRaises(ValueError):
            r.verify(plan[::-1])
        with self.assertRaises(ValueError):
            r.verify(plan + plan)
        with self.assertRaises(ValueError):
            r.verify(plan[:-1])

    def test_two_cold_sources(self):
        g = graph({"A": (0, ["x"]), "B": (0, ["y"]), "C": (1, ["x", "y"])})
        r = Review(g, dict.fromkeys("ABC", 0))
        self.assertEqual(r.verify(r.plan())["starts"], 2)
        self.assertEqual(options(r, "C"), {"A", "B"})

    def test_order_conflict_allows_duplicates(self):
        g = graph({"A": (0, ["x"]), "B": (0, ["x"])})
        one = Review(g, {"A": 0, "B": 1})
        two = Review(g, {"A": 1, "B": 0})
        self.assertTrue(conflicts([one, two])["ground"])
        self.assertIsNone(minimum_order([one, two]))
        self.assertEqual(one.sweeps(g.order), [0, 1])
        self.assertEqual(two.sweeps(g.order), [1])

    def test_start_cost_and_personalization_are_distinct(self):
        g = graph({"X": (0, ["x"]), "A": (1, ["x"]), "B": (1, ["x"])})
        checks = conflicts(
            [Review(g, {"A": 1, "B": 0, "X": 0}), Review(g, {"B": 1, "A": 0, "X": 0})]
        )
        self.assertTrue(checks["ground"])
        self.assertFalse(checks["minimum"])

    def test_alternative_is_not_conflict(self):
        order, blocked = common_order([{"B": frozenset("AC")}, {"A": frozenset("B")}])
        self.assertFalse(blocked)
        self.assertEqual(order, list("CBA"))

    def test_old_lecture_needs_replacement_even_if_order_does_not(self):
        g = example()
        old = Review(g, {"B": 0, "C": 0})
        now = Review(g, {"A": 1, "B": 0, "C": 0})
        changed, lost, bound = forced(old, now)
        self.assertEqual(lost, [{"B", "C"}])
        self.assertEqual(bound, 1)
        self.assertIn("B", changed)
        self.assertIsNotNone(minimum_order([old, now]))

    def test_unrelated_new_error_is_not_edit(self):
        g = example()
        self.assertEqual(forced(Review(g, {"A": 0}), Review(g, {"A": 0, "D": 0}))[2], 0)


class OracleTests(unittest.TestCase):
    def test_all_grade_vectors_against_permutations(self):
        g = example()
        rs = [
            Review(g, dict(zip(g.order, v, strict=True)))
            for v in product((0, 1), repeat=4)
        ]
        optimal_sets = []
        for r in rs:
            schedules = {
                o
                for o in permutations(g.order)
                if r.fixed(o)["starts"] == len(r.sources)
            }
            self.assertTrue(schedules)
            for h in r.errors:
                allowed = set()
                for seq in schedules:
                    prev = r.parents[h] & set(seq[: seq.index(h)])
                    allowed.update(prev or {None})
                self.assertEqual(options(r, h), allowed)
            optimal_sets.append(schedules)
        for i, j in combinations(range(len(rs)), 2):
            self.assertEqual(
                minimum_order([rs[i], rs[j]]) is not None,
                bool(optimal_sets[i] & optimal_sets[j]),
            )

    def test_strands_against_permutations(self):
        g = example()
        order = ["C", "D", "B", "A"]
        expected = min(sections(p, g.links) for p in permutations(order))
        self.assertEqual(sections(optimal(order, g.links), g.links), expected)
        both = [
            list(a) + list(b)
            for v in product((0, 1), repeat=len(order))
            for a, b in [
                (
                    [h for h, f in zip(order, v, strict=True) if f],
                    [h for h, f in zip(order, v, strict=True) if not f],
                )
            ]
        ]
        self.assertEqual(twice(order, g.links), min(sections(o, g.links) for o in both))
        self.assertTrue(compatible([list("BC"), list("ABCD")], g.links))

    def test_inquiry_hides_grades_and_skips_resolved_topics(self):
        env = Inbox({key: ["x"] for key in "abc"}, {"a": 1}, {"b": 0, "c": 0})
        self.assertEqual(env.menu()["b"]["x"], {1})
        self.assertEqual(env.inspect("b"), 0)
        self.assertFalse(env.menu())
        with self.assertRaises(ValueError):
            env.inspect("c")

    def test_exact_adaptive_cost_against_all_orders(self):
        rows = [(1, 0, 1), (0, 0, 1), (0, 1, 0), (1, 1, 0), (0, 0, 0)]

        def cost(r, o):
            return next((j for j, i in enumerate(o, 1) if r[i] != r[o[0]]), len(o))

        orders = list(permutations(range(3)))
        fixed = min(sum(cost(r, o) for r in rows) for o in orders)
        branching = min(
            sum(cost(r, b if r[a[0]] else a) for r in rows)
            for a in orders
            for b in orders
            if a[0] == b[0]
        )
        self.assertEqual(mixed_cost(rows), (fixed, branching))
