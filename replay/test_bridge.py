"""Synthetic and exhaustive invariants. No real learner records required."""

import itertools
import unittest
from collections import defaultdict

from eduplan_v3.bridge import core, sequence, source
from eduplan_v3.bridge.audit import audit_one
from eduplan_v3.bridge.certificate import Partners, local_possible


def base_task():
    return {
        "id": "trial",
        "goal": "B",
        "group": "test",
        "public": {"subject": "cs"},
        "catalog": [
            {"lesson": "A", "requires": []},
            {"lesson": "B", "requires": ["A"]},
        ],
        "private": {
            "required": ["A", "B"],
            "limit": [0, 0],
            "block": [0, 0],
            "recall_at": 1,
        },
    }


class Transitions(unittest.TestCase):
    def test_reveal_and_reopen(self):
        env = core.Workshop(base_task(), ["first", "second", "third"])
        self.assertEqual(env.prepare(1), "needs_workshop")
        env.reveal(0, {0: core.Evidence(1, 1)})
        self.assertEqual(env.submit(1, [0, 1], {0: (0, 1)}), "prerequisite")
        self.assertEqual(env.prepare(0), "progress")
        self.assertEqual(env.submit(1, [0, 1], {0: (0, 1)}), "progress")
        env.reveal(1, {0: core.Evidence(1, 0)})
        self.assertEqual(env.state["progress"], 1)
        env.reveal(2, {0: core.Evidence(2, 0)})
        self.assertEqual(env.state["evidence"], {"A": 1})
        self.assertEqual(env.submit(1, [0, 1], {0: (0, 1)}), "needs_revision")
        self.assertEqual(env.submit(1, [0, 2], {0: (0, 1)}), "progress")
        env.reveal(3, {0: core.Evidence(4, 4)})
        self.assertEqual(env.submit(1, [], {}), "no_supported_pair")
        self.assertEqual(env.state["progress"], 0.5)

    def test_robust_input(self):
        env = core.Workshop(base_task(), ["a", "b"])
        self.assertRaises(ValueError, core.Evidence, 1, 2)
        self.assertRaises(ValueError, env.reveal, 0, {0: core.Evidence(4, 4)})
        env.reveal(0, {0: core.Evidence(1, 1)})
        self.assertRaises(ValueError, env.reveal, 0, {})
        self.assertRaises(ValueError, env.inspect, [True, 1], {})
        self.assertFalse(env.inspect([0, 1], {0: (0, 1), 1: (0, 1)})["valid"])
        self.assertFalse(env.inspect([0, 1], {0: (1, 0)})["valid"])
        self.assertRaises(ValueError, core.Workshop, base_task(), ["x", "x"])

    def test_same_recent_view_different_feasibility(self):
        today = {0: core.Evidence(2, 2)}
        a = core.merge({0: core.Evidence(1, 1)}, today)
        b = core.merge({0: core.Evidence(2, 0)}, today)
        self.assertFalse(core.needs(a, 2))
        self.assertEqual(core.needs(b, 2), {0: (2, 1)})
        self.assertEqual(
            core.merge(a, today, latest=True), core.merge(b, today, latest=True)
        )

    def test_partial_line_is_not_a_cue(self):
        task = {"x": base_task()}
        index = (
            {"v": "a"},
            {("x", ("a", "b")): {"order": ["a", "b"]}},
            {("a", "x"): [(1, 2)]},
        )
        clips = [
            {"start_point": 1, "end_point": 1.5, "local_start_time": 1588000000},
            {"start_point": 1, "end_point": 2, "local_start_time": 1588100000},
        ]
        data = source.build(task, index, [(1, [[("v", clips)]])])
        events = data["workshops"][0]["series"]
        self.assertEqual(events[0][1], [[0, 1, 0]])
        self.assertEqual(events[1][1], [[0, 1, 1]])

    def test_disjoint_sampling(self):
        ranges = sorted((a, b) for split in source.RANGES.values() for a, b, h in split)
        self.assertTrue(all(b < c for (a, b), (c, d) in itertools.pairwise(ranges)))
        self.assertEqual(
            {sum(b - a + 1 for a, b, h in r) for r in source.RANGES.values()},
            {64 * 1024**2},
        )

    def test_merge_goals_no_future_roster(self):
        info = {
            "library": [["x", ["a", "b"]], ["x", ["b", "c"]]],
            "workshops": [
                {"tid": "x", "order": ["a", "b"], "series": [[0, [[0, 1, 1]]]]},
                {"tid": "x", "order": ["b", "c"], "series": [[1, [[0, 2, 0]]]]},
            ],
        }
        _, links, days = next(sequence.events(info))
        self.assertEqual(days[0][1], [{"a"}, {"a"}])
        self.assertEqual(links["b"], {"a", "c"})


class Planning(unittest.TestCase):
    def test_opposite_directions(self):
        needs = [(1, 2), (2, 1)]
        self.assertIsNone(core.shortest(2, needs, single=True))
        self.assertEqual(core.shortest(2, needs), (0, 1, 0))
        self.assertEqual(len(core.shortest(2, needs, template=(0, 1, 0, 1))), 3)
        self.assertIsNone(core.shortest(2, needs, template=(0, 1)))

    def test_randomness_free_optimality(self):
        pairs = [(1, 2), (2, 1), (4, 1), (1, 6), (3, 4), (6, 1)]
        for demands in itertools.combinations(pairs, 3):
            for single in (False, True):
                bound = 3 if single else 6

                def accepted(p, single=single, demands=demands):
                    return (not single or len(set(p)) == len(p)) and all(
                        any(
                            a & (1 << p[i]) and b & (1 << p[j])
                            for i in range(len(p))
                            for j in range(i + 1, len(p))
                        )
                        for a, b in demands
                    )

                brute = next(
                    (
                        k
                        for k in range(bound + 1)
                        if any(
                            accepted(p) for p in itertools.product(range(3), repeat=k)
                        )
                    ),
                    None,
                )
                order = core.shortest(3, demands, single=single)
                self.assertEqual(brute, len(order) if order is not None else None)

    def test_individual_commitment_changes_later_opportunity(self):
        data = sequence.individual(
            {"a": {"b", "c"}, "c": {"a"}, "b": {"a"}},
            [(0, ({"a"}, {"a"})), (1, ({"b"}, set()))],
        )
        self.assertEqual(data["ceiling"], 2)
        self.assertEqual(data["on_path_sensitive"], 1)
        self.assertEqual(sequence.options({"a": {"b"}}, {"a"}, {"a"}, {"b"}), set())

    def test_partner_change(self):
        x, y, z = (1, 6), (1, 2), (1, 4)
        audit = Partners(3)
        audit.observe(0, {0: x, 1: y})
        audit.observe(5, {0: x, 2: z})
        stats, _ = audit.results()
        self.assertEqual(stats["across_dates"], 1)
        self.assertFalse(local_possible(3, [(x, y), (x, z)]))
        self.assertTrue(local_possible(3, [(x, y), (x, y)]))

    def test_audit_tracks_exact_conflict(self):
        w = {
            "tid": "trial",
            "unit": "k",
            "order": ["a", "b"],
            "series": [[0, [[9, 1, 1]]], [1, [[6, 2, 2]]]],
        }
        counts, stats, _, conflicts, _ = audit_one(base_task(), w, defaultdict(set))
        self.assertEqual(counts["single_impossible"], 1)
        self.assertEqual(counts["prior_order_unusable"], 1)
        self.assertEqual(stats["persistent"]["valid"], 2)
        self.assertEqual(stats["syllabus_skip"]["valid"], 1)
        self.assertTrue(conflicts)


if __name__ == "__main__":
    unittest.main()
