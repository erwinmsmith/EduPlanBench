"""Synthetic invariants for evidence-backed repairs and end-of-course practice."""

import unittest
from dataclasses import replace

import numpy as np

from teaching_pilot.capstone import Outcomes, construct, rebuild, split_items
from teaching_pilot.capstone_check import score, target_checks
from teaching_pilot.capstone_study import learner, separate
from teaching_pilot.claim_lesson import (
    Repair,
    assignment,
    audit,
    choices,
    first_change,
    hindsight,
    limited_review,
    plan,
    sentences,
    tasks,
)
from teaching_pilot.claim_reader import attributes
from teaching_pilot.course_kt import Unit, Visit, joint, update_axis
from teaching_pilot.shared_course import fixed_bound, simulate


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.c = {
            "steps": [
                ["sold", "/", 18, 2],
                ["kept", "-", 18, "sold"],
                ["total", "+", "kept", 27],
            ],
            "draft": [9, "!18", "!45"],
        }

    def test_same_digits_can_name_different_quantities(self):
        a = "She sold 9 cards."
        b = "She kept 9 cards."
        self.assertEqual(
            attributes(self.c, a, 1, "digits"), attributes(self.c, b, 1, "digits")
        )
        self.assertNotEqual(
            attributes(self.c, a, 1, "words"), attributes(self.c, b, 1, "words")
        )
        self.assertEqual(
            sentences("Thanks! It costs 12.50. A total of 20?"),
            ["It costs 12.50.", "A total of 20?"],
        )

    def test_repair_order_and_retraction(self):
        orders = list(plan(self.c, [["1m", "2a"], ["1c"], ["1m"], ["1v"], ["1c"]]))
        self.assertEqual(tasks(orders[0]), ((1, "model"),))
        self.assertEqual(tasks(orders[1]), ((2, "recompute"),))
        self.assertEqual(orders[2], (Repair(1, "model", (2, 0), (1, 0)),))
        self.assertEqual(tasks(orders[3]), ((1, "justify"),))
        self.assertEqual(orders[-1], orders[1])

    def test_supplied_answer_requires_transfer(self):
        rows = [["1c"], ["1c"], ["2c"]]
        supplied = list(plan(self.c, rows, help_log=[{1}, set(), set()]))
        retained = list(plan(self.c, rows, help_log=[set(), {1}, set()]))
        self.assertEqual(tasks(supplied[-1]), ((1, "transfer"),))
        self.assertEqual(retained[-1], ())

    def test_alternative_sources_and_continuity(self):
        history = [["1c"], ["1c"], ["-", "1m"], ["1m"], ["1c"], ["1m"]]
        sets = list(choices(self.c, history))
        self.assertEqual(len(sets[3]), 4)
        self.assertIn((Repair(1, "model", (2, 1), (0, 0)),), sets[3])
        self.assertNotIn((Repair(1, "model", (2, 1), (0, 0)),), sets[5])
        self.assertTrue(
            all(x in y for x, y in zip(plan(self.c, history), sets, strict=True))
        )

    def test_grounding_and_privacy(self):
        d = [("hidden question", "No. I counted 18 before selling. Then 45 in total.")]
        a = assignment(self.c, d, [Repair(1, "model", (0, 0), None)])[0]
        self.assertEqual(a["revisit"], "I counted 18 before selling.")
        self.assertNotIn("hidden", str(a))
        self.assertIn("instruction", a)
        with self.assertRaises(ValueError):
            assignment(self.c, d, [Repair(1, "model", (1, 0), None)])

    def test_past_view_does_not_change_earlier_outputs(self):
        rows = [["1c"], ["2a"], ["1m"]]
        compressed = [["1w"], ["2a"], ["1c"]]
        partial = list(plan(self.c, rows, past=compressed))
        self.assertEqual(partial[0], next(plan(self.c, rows)))
        self.assertEqual(tasks(partial[1]), ((1, "elicit"),))
        self.assertEqual(partial[:2], list(plan(self.c, rows[:2], past=compressed[:2])))
        self.assertEqual(
            tasks(list(plan(self.c, rows, latest=True))[1]), ((1, "model"),)
        )

    def test_single_change_upper_bound(self):
        rows = [["1m"], ["1m"], ["1c"], ["1c"], ["1w"]]
        issued = list(plan(self.c, rows))
        valid = list(choices(self.c, rows))
        fixed, once = limited_review(issued, valid)
        self.assertEqual((fixed, once), (2, 4))
        self.assertEqual(hindsight(valid), (2, 4))
        for actions_only in (True, False):
            sim = first_change(issued, actions_only=actions_only)
            self.assertLessEqual(
                sum(a in b for a, b in zip(sim, valid, strict=True)), once
            )
        with self.assertRaises(ValueError):
            limited_review([], [])

    def test_empty_and_repeated_turns_are_scored(self):
        detail, _, _ = audit(self.c, [[], [("18 left", "1m")], [], [("18 left", "1m")]])
        self.assertEqual(detail["turns"], 4)
        self.assertEqual(detail["uses_past"], 1)
        self.assertEqual(detail["agenda_changes"], 0)


def source(skills=(0, 1), y=1):
    prior = joint([0.21, 0.75])
    e = np.array([0.13, 0.37, 0.55, 0.94])
    return Unit(
        prior,
        (
            Visit(0, (), (0, 1), ((0, (0.3, 0.8), 0),)),
            Visit(1, (((0, 1), e, e, y),), (), ()),
            Visit(2, (), (), ((0, (0.1, 0.9), 1),)),
            Visit(3, (), (), ((1, (0.2, 0.85), 0),)),
        ),
        ((), ()),
        (0.15, 0.97),
        skills=skills,
    )


def build(*units, used=(), schedule="matched"):
    pool = {0: [0, 1, 2, 3], 1: [4, 5, 6], 2: [7], 3: [8, 9]}
    bank = {(0, 1): [20], (2, 3): []}
    pairs = {20: (0, 1)}
    model = {"E": [(0.08 + 0.02 * i, 0.74 + 0.02 * i) for i in range(10)]}
    return rebuild(
        units,
        set(used),
        pool,
        bank,
        pairs,
        {20: 0.5},
        0.6,
        [0.0, 0.2, 0.3, 0.6, 1.0],
        model,
        {i: i for i in range(10)},
        schedule,
    )


class TransferTests(unittest.TestCase):
    def test_exam_lock_and_disjointness(self):
        h, r = split_items([12, 3, 7, 5], {3})
        self.assertEqual(h, split_items([7, 3, 12, 5], {3})[0])
        self.assertNotIn(h, r)
        self.assertEqual(set(r) | {h}, {12, 7, 5})
        self.assertEqual(split_items([3], {3}), (None, ()))

    def test_only_terminal_targets_are_scored(self):
        units, aux, counts = build(source())
        c = construct(units)
        self.assertEqual(len(c.goals), 1)
        self.assertEqual(counts["dated_count"], 1)
        self.assertEqual(counts["integrated_count"], 1)
        self.assertEqual(len(c.tests[1]), 1)
        self.assertGreater(c.goals[0].date, max(c.days))
        np.testing.assert_allclose(
            c.goals[0].sealed, aux[0]["solo"][0][1] * aux[0]["solo"][1][1]
        )
        self.assertEqual(sum(c.slots.values()), 3)
        self.assertEqual(len(units[0].tools[0]), 3)

    def test_preserve_slots_from_unscored_components(self):
        units, _, counts = build(source(), source((2, 3)), used=[7])
        self.assertEqual(counts["combinations"], 2)
        self.assertEqual(counts["supported"], 1)
        self.assertEqual(counts["reassigned"], 1)
        self.assertEqual(counts["slots"], 4)
        c = construct(units)
        _, path = simulate(c, 8, 123, "rolling")
        self.assertTrue(np.all(path < 2))

    def test_integrated_check_can_be_missing(self):
        units, audit, counts = build(source(), used=[20], schedule="course")
        self.assertEqual(counts["integrated_count"], 0)
        self.assertEqual(counts["supported"], 1)
        info, values = learner(units, audit, 12, 42, {0: 0.55, 1: 0.55})
        self.assertNotIn("integrated", values)
        self.assertGreater(info["start"], 0.0)

    def test_same_actions_with_extra_scoring(self):
        units, audit, _ = build(source())
        c = construct(units)
        out = Outcomes(c, audit)
        extra, record = out.recorder(1)
        v, path = simulate(c, 1, 62, "fixed", record=record)
        _, plain = simulate(c, 1, 62, "fixed")
        np.testing.assert_array_equal(path, plain)
        p = units[0].prior.copy()
        before = p.copy()
        for k in path[:, 0]:
            p = update_axis(p, k, units[0].move)
        self.assertAlmostEqual(v[0], np.sum((p - before) * c.goals[0].sealed))
        self.assertAlmostEqual(extra[0, out.names.index("mastery")], p[-1] - before[-1])
        self.assertLessEqual(v[0], fixed_bound(c) + 1.0e-10)

    def test_separate_planner_has_identical_hidden_score(self):
        units, audit, _ = build(source())
        c = construct(units)
        split = separate(c, audit)
        for key in c.gains:
            np.testing.assert_array_equal(c.gains[key][1], split.gains[key][1])
            self.assertFalse(np.allclose(c.gains[key][0], split.gains[key][0]))

    def test_post_entry_records_cannot_leak_into_control(self):
        a, _, _ = build(source(y=0))
        b, _, _ = build(source(y=1))
        for mode in ("rolling", "without_pairs", "recent"):
            for x, y in zip(
                simulate(construct(a), 32, 29, mode),
                simulate(construct(b), 32, 29, mode),
                strict=True,
            ):
                np.testing.assert_array_equal(x, y)

    def test_actual_targets_are_both_later_and_ties_are_averaged(self):
        u = source()
        checks = dict(target_checks(u))
        self.assertEqual(set(checks), {"first", "last"})
        self.assertEqual(checks["first"][-1], 0)
        self.assertFalse(list(target_checks(replace(u, visits=u.visits[:3]))))
        p = np.stack([u.prior] * 3)
        x = np.array([0.1, 0.8, 0.1, 0.8])
        y = np.array([0.2, 0.2, 0.9, 0.9])
        both = score(p, [(x, 0), (x, 1)], [(y, 1)])
        self.assertEqual(both[-1], 0.5)
        self.assertAlmostEqual(both[0], both[3])
        self.assertAlmostEqual(
            both[0], np.mean([score(p, [(x, a)], [(y, 1)])[0] for a in (0, 1)])
        )

    def test_future_evidence_does_not_change_prior_prediction(self):
        u = source()
        new = replace(u.visits[-1], observed=((1, (0.2, 0.85), 1),))
        other = replace(u, visits=(*u.visits[:-1], new))
        p0 = dict(target_checks(u))["first"]
        p1 = dict(target_checks(other))["first"]
        np.testing.assert_allclose(np.sqrt(p0[:-1]) + np.sqrt(p1[:-1]), 1.0)


if __name__ == "__main__":
    unittest.main()
