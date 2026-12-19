import unittest
from collections import Counter
from fractions import Fraction
from itertools import permutations

from construct_audit.dialogue import distribution, pairing
from construct_audit.discrimination import METHODS, compare, contrast, holm
from construct_audit.kt_control import regroup
from construct_audit.milestones import first_calendar, rollout
from construct_audit.opportunity import first_failure_prefix
from construct_audit.signals import boundary
from construct_audit.windows import support


class AuditTest(unittest.TestCase):
    def test_invalid_actions_stay_in_place(self):
        self.assertEqual(regroup([4, -1, 2, 4, 0, -1]), [0, -1, 2, 4, 4, -1])

    def test_prefix_includes_first_irreversible_action(self):
        row = {"order": "2 4 1", "met": "101"}
        self.assertEqual(first_failure_prefix(row), ["2", "4"])
        self.assertEqual(first_failure_prefix(dict(row, met="111")), ["2", "4", "1"])

    def test_fixed_priorities(self):
        brute = Counter()
        for d in range(1, 5):
            for order in permutations(range(4)):
                todo = list(order)
                n = d
                for i in range(4):
                    n += 1 + todo.index(i)
                    todo.remove(i)
                brute[n] += 1
        self.assertEqual(
            distribution(4, 4), {n: Fraction(v, 96) for n, v in brute.items()}
        )
        self.assertEqual(pairing("", "", "A", "B"), 0.5)
        self.assertEqual(pairing("2", "3", "2", "3"), 1)

    def test_no_gap_inside_a_batch(self):
        seq = [(1, 1, 0, 1), (1, 2, 1, 0), (1, 3, 0, 1), (2, 4, 0, 0), (2, 5, 1, 0)]
        self.assertEqual(boundary(seq, 1), 3)
        self.assertEqual(support(seq)["decision_gaps"], 1)
        self.assertEqual(support(seq)["three_visits"], 0)

    def test_milestone_ignores_future_marks_and_ties(self):
        seq = [
            (1, 1, 0, 1),
            (1, 2, 1, 0),
            (2, 3, 0, 1),
            (2, 4, 0, 0),
            (3, 5, 1, 0),
            (3, 6, 0, 1),
        ]
        idx = {(k, q): q for _, q, k, _ in seq}
        practice = {0, 1}
        plan = first_calendar(seq, idx, practice)
        self.assertEqual(plan[0], (0, 1))
        self.assertEqual(plan[2], (3, 6, 5))
        self.assertIsNone(first_calendar(seq[:-1], idx, practice))
        flipped = seq[:2] + [(w, q, k, 1 - y) for w, q, k, y in seq[2:]]
        self.assertEqual(first_calendar(flipped, idx, practice), plan)

    def test_order_is_visible_only_at_intermediate_probe(self):
        model = {"E": [(0.2, 0.8)] * 4, "T": [(0.25, 1)], "B": [0] * 4}
        paths = dict(rollout(model, [0.5, 0.4], [[0, 1], [2, 3]]))
        self.assertEqual(len(paths), 8)
        ab, ba = paths[0, 1, 1], paths[1, 0, 0]
        self.assertGreater(ab[0], ba[0])
        for i in (1, 2):
            self.assertAlmostEqual(ab[i], ba[i])
        self.assertGreater(paths[0, 0, 1][1], paths[0, 1, 0][1])

    def test_equal_means_are_distinct_from_paired_ties(self):
        a, b = [1, 0], [0, 1]
        stat = contrast([0, 1], [0, 1], a, b)
        self.assertEqual((stat["ties"], stat["p"]), (0, 1))
        stat = contrast([0, 1], [0, 1], a, a)
        self.assertEqual((stat["ties"], stat["p"]), (2, 1))
        pairs = [{"p": x} for x in [0.02, 0.4, 0.018]]
        holm(pairs)
        self.assertEqual([round(x["p_holm"], 3) for x in pairs], [0.054, 0.4, 0.054])
        rows = [
            {"method": m, "task": i, "student": i, "order": (i,), "hit": 0}
            for m in METHODS
            for i in (1, 2)
        ]
        _, tests, summary = compare("test", rows, ["hit"], "hit", 2)
        self.assertEqual(len(tests), 36)
        self.assertEqual(summary[0]["all_zero"], 2)
        self.assertEqual(summary[0]["distinct_pairs"], 0)
        with self.assertRaises(AssertionError):
            compare("test", rows[:-1], ["hit"], "hit", 2)
