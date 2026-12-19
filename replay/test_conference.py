"""Small enumerations and integrity checks for the active review pilot."""

import unittest
from itertools import combinations, permutations, product

from eduplan_v3.conference.archive import (
    certificate,
    collisions,
    crossed,
    first_costs,
    memory,
    teach,
)
from eduplan_v3.conference.core import Teacher, generate, play, restrict, valid
from eduplan_v3.conference.exposure import between, estimate, transitions
from eduplan_v3.conference.orders import Policies, run
from eduplan_v3.conference.source import manifest
from eduplan_v3.longitudinal.core import Return
from test_transfer import fixture


def batch(slot, pairs):
    return Return(
        ((slot, tuple((n, y) for n, (_, y) in enumerate(pairs))),), tuple(pairs)
    )


def make(ys, earlier=(0, 1), extra=1):
    stream = (
        batch(1, list(enumerate(earlier))),
        Return(((2, ((0, extra),)),), ()),
        batch(3, list(enumerate(ys, 2))),
    )
    return next(generate("c", fixture(), stream))


def brute(ys, need, left):
    if not ys or not left or not need:
        return 0
    return len(ys) + min(
        sum(brute([r for r in ys if r[i] == v], need - {v}, left - {i}) for v in (0, 1))
        for i in left
    )


class Search(unittest.TestCase):
    def test_all_binary_menus(self):
        domain = tuple(product((0, 1), repeat=3))
        for n in range(1, len(domain) + 1):
            for rows in combinations(domain, n):
                for need in ({0}, {1}, {0, 1}):
                    f, z, d, _order, _tree = certificate(rows, need)
                    fixed = min(
                        sum(len(run(r, need, p)) for r in rows)
                        for p in permutations(range(3))
                    )
                    self.assertEqual(f, fixed)
                    self.assertEqual(d, brute(rows, need, set(range(3))))
                    self.assertEqual(d, min(first_costs(rows, need)))
                    self.assertTrue(d <= z <= f)

    def test_skip_can_erase_the_gap(self):
        rows = ((0, 0, 1), (0, 1, 0), (0, 1, 1))
        self.assertEqual(certificate(rows, {0, 1})[:3], (7, 6, 6))
        self.assertEqual(
            certificate((*rows, (0, 0, 0), (1, 1, 1)), {0, 1})[:3], (13, 13, 12)
        )

    def test_identical_columns_and_multiplicity(self):
        rows = ((0, 1, 0, 1), (1, 1, 1, 1), (0, 1, 0, 1))
        self.assertEqual(certificate(rows, {0, 1})[:3], (8, 8, 8))

    def test_unknown_menu(self):
        e = make((1, 1, 1))
        p = Policies([])
        for kind in ("fixed", "adaptive", "chronological", "rescan"):
            b = fixture()
            res = play(b, e, Teacher(b, p.choose(kind)))
            self.assertEqual(len(res.opened), 3)
            self.assertTrue(res.passed)


class CaseStudy(unittest.TestCase):
    def test_private_disclosure(self):
        t = []

        def decide(menu, need, opened):
            t.append(opened)
            return menu.cases[len(opened)]

        b = fixture()
        res = play(b, make((1, 0, 1)), Teacher(b, decide))
        self.assertTrue(res.passed)
        self.assertEqual(t, [(), ((2, 1),)])
        self.assertEqual(res.opened, ((2, 1), (3, 0)))
        with self.assertRaises(ValueError):
            play(b, make((1, 1, 1)), Teacher(b, lambda *args: 2))

    def test_conference_keeps_own_work(self):
        b = fixture()
        e = make((0, 0, 0))
        other = make((1, 0, 1))
        agent = Teacher(b, Policies([]).choose("chronological"))
        record = teach(b, e, other, agent)
        self.assertEqual(record.comparison.opened[0], (2, 1))
        self.assertEqual(record.revisions[0].activity, "compare_then_correct")
        self.assertEqual(record.revisions[0].own_grade, 0)
        self.assertEqual(record.revisions[0].video, "v")
        self.assertEqual(record.own_links[0].steps[0].activity, "repair")
        self.assertEqual(e.answers, (0, 0, 0))
        with self.assertRaises(ValueError):
            teach(b, e, make((1, 1)), agent)

    def test_joint_witness(self):
        b = fixture()
        rows = [
            make(r) for r in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 0, 0), (1, 1, 1))
        ]
        targets = [make((1, 1, 1)), make((1, 1, 1), (1, 0))]
        count, examples = crossed({"c": b}, targets, rows, Policies(rows))
        self.assertEqual(count["sealed_pairs"], 1)
        self.assertEqual(count["peek_cases"], 2)
        self.assertEqual(count["skip"] - count["adaptive"], 2)
        self.assertEqual(len(examples), 2)
        self.assertEqual(memory(targets, 1), 1)
        self.assertEqual(memory(targets, 2), 2)
        self.assertFalse(
            list(collisions([targets[0], make((1, 1, 1), (1, 0), 0)], False))
        )

    def test_controls_and_concurrence(self):
        e = make((1, 0, 1))
        self.assertIsNone(restrict(fixture(), e, "chapter"))
        self.assertIsNotNone(restrict(fixture(), e, "operation"))
        self.assertIsNotNone(restrict(fixture(), make((1, 0)), "chapter"))
        self.assertEqual(
            list(generate("c", fixture(), (batch(1, [(0, 1), (1, 0)]),))), []
        )
        self.assertFalse(
            list(
                generate(
                    "c",
                    fixture(duplicates=True),
                    (batch(0, [(1, 0)]), batch(1, [(3, 1)])),
                )
            )
        )

    def test_no_unverified_absence(self):
        e = make((0, 0, 0))
        b = fixture()
        a = play(b, e, Teacher(b, Policies([]).choose("fixed")))
        self.assertFalse(valid(b, e, a.opened[:1], a.links))
        self.assertFalse(valid(b, e, a.opened, a.links[1:]))
        self.assertFalse(valid(b, e, a.opened[::-1] + a.opened[:1], a.links))
        self.assertFalse(valid(b, e, ((2, 1), (3, 0), (4, 0)), a.links))


class Exposure(unittest.TestCase):
    def test_provenance(self):
        self.assertEqual(list(manifest())[-2:], ["spring", "autumn"])

    def test_cue_boundaries(self):
        for lo, hi, ok in ((0, 1, False), (1, 2, True), (1, 3, False), (1, 1, False)):
            self.assertEqual(
                between([(0, "x", "v", lo, hi)], fixture(), 0, {"x"}, 0, 3), ok
            )
        self.assertFalse(
            between([(0, "x", "unknown", 1, 2)], fixture(), 0, {"x"}, 0, 3)
        )

    def test_stratification(self):
        result = estimate([("x", True, 1), ("x", False, 0), ("other", False, 1)])
        self.assertEqual(result["overlap"], 2)
        self.assertEqual(result["difference"], 1)
        self.assertEqual(result["exposure_lower"], 0)
        self.assertEqual(result["exposure_upper"], 1)
        self.assertNotIn("difference", estimate([("x", True, 1), ("y", False, 0)]))

    def test_first_return_and_same_wave_mean(self):
        stream = (batch(0, [(0, 0)]), batch(1, [(1, 0), (2, 1)]), batch(2, [(3, 1)]))
        work = [{"slot": j, "start": j * 3, "end": j * 3 + 1} for j in range(3)]
        rows = list(transitions("c", fixture(), work, stream, [(0, "x", "v", 1.5, 2)]))
        self.assertEqual(rows[0], ("topic", ("c", 0, (1, 2)), True, 0.5))
        self.assertEqual(len(rows), 8)


if __name__ == "__main__":
    unittest.main()
