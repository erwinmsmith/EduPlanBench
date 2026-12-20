"""Checks on synthetic teaching materials and calendars, independent of local data."""

import json
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np

from teaching_pilot.course_kt import Unit, Visit, joint, mask, update_axis
from teaching_pilot.example_plan import allowed, examples, reserve
from teaching_pilot.material_roles import catalogue, features, moves, retrieve
from teaching_pilot.note_reader import parse, requests
from teaching_pilot.observed_links import observed
from teaching_pilot.packet_plan import (
    Packet,
    earliest_errors,
    levels,
    predicted_level,
    release,
)
from teaching_pilot.shared_course import Syllabus, fixed_bound, simulate
from teaching_pilot.single_review import review


class Examples(unittest.TestCase):
    def setUp(self):
        self.case = {
            "steps": [["a", "+", 2, 3], ["b", "*", 2, "a"], ["c", "-", "b", "a"]]
        }
        self.pending = [("check", -1)] * 3

    def test_levels_and_earliest_page(self):
        current = levels(self.case, self.pending)
        self.assertEqual(current, (1, 2, 3))
        self.assertEqual(release(current, {0, 2}), 3)
        self.assertEqual(release(current, set()), 0)
        self.assertEqual(
            levels(self.case, [("reuse", -1), *self.pending[1:]]), (0, 1, 2)
        )
        self.assertEqual(
            levels(self.case, [self.pending[0], ("reuse", -1), self.pending[2]]),
            (1, 1, 2),
        )
        packet = Packet(current, (3, 0, 1))
        self.assertEqual(packet.page(["final", "ask", "first"], 1), ("first",))
        with self.assertRaises(ValueError):
            packet.page([], 4)

    def test_integrate_latest_step(self):
        self.assertEqual(predicted_level((0, 1, 2), (1.0, 0.9, 0.1)), 1)
        self.assertEqual(predicted_level((1, 1), (0.4, 0.4)), 1)
        self.assertEqual(predicted_level((0, 0), (0.2, 0.4)), 0)
        self.assertEqual(earliest_errors({1: [0, 0, 1, 1, 1], 2: [1, 2]}), 3)

    def test_check_before_disclosure(self):
        stages = (1, 2, 3)
        keys = [{0, 1}, {0}, set()]
        self.assertEqual(allowed(stages, keys, 0), {1})
        pred = [[1, 1, 0], [1, 0, 0], [0, 0, 0]]
        self.assertEqual(reserve(stages, pred, 0), {1})
        self.assertEqual(reserve(stages, pred, 2), set())
        row = examples(
            self.case, self.pending, self.pending, stages, stages, keys, pred
        )
        self.assertEqual(row["exact"], 1)
        self.assertEqual(row["hits"], 1)
        pred[0][1] = 0
        row = examples(
            self.case, self.pending, self.pending, stages, stages, keys, pred
        )
        self.assertEqual(row["exact"], 0.5)
        self.assertEqual(row["early"], 0.5)

    def test_roles_are_sealed(self):
        raw = "Teacher: (focus)What is 3?|EOM|Teacher: (telling)Use 3.|EOM|A: Ok|EOM|Teacher: (generic)Bye"
        self.assertEqual(moves(raw), [("What is 3? Use 3.", ("focus", "telling"))])
        self.assertEqual(
            features("Is 3 right?", "numbers"), features("Yes, 3!", "numbers")
        )
        self.assertNotEqual(
            features("Is 3 right?", "text"), features("Yes, 3!", "text")
        )

    def test_retrieve_ties_and_empty(self):
        gold = [(1, ("focus",)), (2, ("focus",)), (0, ("generic",))]
        self.assertEqual(catalogue(gold)["focus"], (1, {0}))
        pred = [(1, ("focus",)), (1, ("focus",)), (0, ("generic",))]
        score = retrieve(gold, pred)
        self.assertEqual(score["hits"], 1.5)
        self.assertEqual(score["correct_empty"], 2)
        self.assertEqual(score["unsafe"], 0.5)
        self.assertEqual(retrieve(gold[::-1], pred[::-1]), score)

    def test_flash_has_no_reply_or_history(self):
        s = SimpleNamespace(question="total?", turns=[("What is 5?", "private reply")])
        records = list(requests([(8, 3, s, self.case, None, None)]))
        self.assertEqual(len(records), 2)
        for key, _, payload in records:
            self.assertNotIn("private reply", payload)
            user = json.loads(json.loads(payload)["messages"][1]["content"])
            self.assertEqual(
                user["teacher_note"], ["5"] if key[-1] == "digits" else "What is 5?"
            )
        self.assertEqual(parse('{"answer":[0],"method":[1]}', 2), ({0}, {1}))
        for bad in (
            "{}",
            '{"answer":[2],"method":[]}',
            '{"answer":[true],"method":[]}',
            '{"answer":[],"method":[0,0]}',
        ):
            self.assertIsNone(parse(bad, 2))


def exam(axes=(0, 1), n=2, y=0):
    public = np.full(2**n, 0.15)
    sealed = np.full(2**n, 0.10)
    for i, k in enumerate(axes):
        public += (0.23 + 0.06 * i) * mask(n, k)
        sealed += (0.38 - 0.09 * i) * mask(n, k)
    if len(axes) == 2:
        sealed += 0.09 * mask(n, axes[0]) * mask(n, axes[1])
    return axes, public, sealed, y


def lesson(start=0, end=3, items=(2, 2), axes=(0, 1)):
    visits = (
        Visit(start, (), (0, 1), ()),
        Visit(start + 1, (exam(),), (0, 1), ()),
        Visit(end, (exam(axes),), (), ()),
    )
    return Unit(
        joint([0.13, 0.72]),
        visits,
        tuple(((0.12, 0.90),) * i for i in items),
        (0.23, 0.96),
    )


def evaluate(c, seq, prior):
    state = [p.copy() for p in prior]
    score = 0.0
    pos = 0
    for day in c.timeline:
        for g in c.tests.get(day, ()):
            score += (state[g.unit] - prior[g.unit]) @ g.sealed
        for _ in range(c.slots[day]):
            i, k = c.skills[seq[pos]]
            state[i] = update_axis(state[i], k, c.units[i].move)
            pos += 1
    return score


class SharedCourse(unittest.TestCase):
    def test_upper_bounds_every_open_loop_and_integrated_value(self):
        c = Syllabus([lesson(), lesson(1, 4, axes=(1,))])
        prior = [u.prior for u in c.units]
        choices = [
            np.flatnonzero(c.live[t])
            for t, day in enumerate(c.days)
            for _ in range(c.slots[day])
        ]
        seq = [
            v
            for v in product(*choices)
            if (np.bincount(v, minlength=4) <= c.inventory).all()
        ]
        optimum = max(evaluate(c, v, prior) for v in seq)
        self.assertGreaterEqual(fixed_bound(c) + 1e-12, optimum)
        gain, path = simulate(c, 1, 7, "fixed")
        self.assertAlmostEqual(gain[0], evaluate(c, path[:, 0], prior))
        self.assertLessEqual(gain[0], optimum + 1e-12)

    def test_review_is_a_conditional_suffix_difference(self):
        a = lesson()
        b = lesson(1, 5, axes=(0,))
        c = Syllabus([a, b])
        priors = [joint([0.90, 0.1]), joint([0.07, 0.82])]
        other = Syllabus(
            [replace(u, prior=p) for u, p in zip(c.units, priors, strict=True)]
        )
        _, default = simulate(c, 1, 18, "fixed")
        _, changed = simulate(other, 1, 18, "fixed")
        p = [v[None, :] for v in priors]
        delta = review(c, 0, p, p, c.inventory[None, :], default[:, 0])
        self.assertFalse(np.array_equal(default, changed))
        self.assertAlmostEqual(
            delta[0],
            evaluate(c, changed[:, 0], priors) - evaluate(c, default[:, 0], priors),
        )

    def test_preserve_unique_late_inventory(self):
        first = replace(
            lesson(items=(1, 0)),
            visits=(Visit(0, (), (0,), ()), Visit(1, (exam(),), (), ())),
        )
        second = replace(
            lesson(items=(0, 1)),
            visits=(Visit(2, (), (1,), ()), Visit(3, (exam(),), (), ())),
        )
        c = Syllabus([first, second])
        np.testing.assert_array_equal(
            c.eligible(0, c.inventory[None, :]), [[True, False, False, False]]
        )
        np.testing.assert_array_equal(simulate(c, 1, 2, "fixed")[1][:, 0], [0, 3])

    def test_restricted_suffix(self):
        u = lesson(items=(1, 1))
        c = Syllabus(
            [
                replace(
                    u,
                    visits=(
                        u.visits[0],
                        replace(u.visits[1], choices=(0,)),
                        u.visits[2],
                    ),
                )
            ]
        )
        self.assertEqual(c.local_choices(0, (0, 0)), (1,))
        for mode in ("rolling", "without_pairs", "fixed"):
            _, actions = simulate(c, 9, 72, mode, shared=False)
            np.testing.assert_array_equal(actions[0], np.ones(9))
            np.testing.assert_array_equal(actions[1], np.zeros(9))

    def test_recorded_answers_are_inaccessible(self):
        u = lesson()
        changed = replace(
            u,
            visits=tuple(
                replace(v, tests=tuple((*q[:-1], 1) for q in v.tests)) for v in u.visits
            ),
        )
        for mode in (
            "rolling",
            "without_pairs",
            "without_practice",
            "returned",
            "recent",
        ):
            a = simulate(Syllabus([u]), 14, 7, mode)
            b = simulate(Syllabus([changed]), 14, 7, mode)
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_ties_cannot_inform_current_choice(self):
        u = lesson()
        c = Syllabus([u, u])
        rolling, path = simulate(c, 64, 2, "rolling")
        _, prior = simulate(c, 64, 2, "without_pairs")
        np.testing.assert_array_equal(path, prior)
        self.assertTrue(np.isfinite(rolling).all())
        self.assertEqual(len(np.unique(path[:2], axis=1)[0]), 1)

    def test_exit_alignment_and_inactive_component(self):
        a = lesson()
        a = replace(a, visits=(*a.visits, Visit(4, (exam(y=None),), (), ())))
        b = replace(lesson(), visits=(Visit(9, (exam(),), (), ()),))
        self.assertEqual(len(Syllabus([a, b]).units), 1)
        c = Syllabus([a, b], include_inactive=True)
        self.assertEqual(c.timeline[-1], 10)
        self.assertEqual(sum(c.slots.values()), 2)
        self.assertEqual(len(c.goals), 4)
        zero = replace(a, move=(0.0, 1.0))
        for mode in ("rolling", "fixed", "without_pairs"):
            np.testing.assert_array_equal(
                simulate(Syllabus([zero]), 3, 1, mode)[0], np.zeros(3)
            )

    def test_observed_links_require_practice_of_the_shared_skill(self):
        source = Visit(0, (exam((0, 1), 3),), (), ())
        practice = Visit(1, (), (), ((0, (0.12, 0.82), 1),))
        post = Visit(2, (exam((0, 2), 3), exam((0, 1), 3)), (), ())
        u = Unit(
            joint([0.1, 0.2, 0.3]), (source, practice, post), ((), (), ()), (0.1, 0.9)
        )
        self.assertEqual(
            {k: len(v) for k, v in observed(u).items()},
            {"union": 2, "same": 1, "transfer": 1, "transfer_only": 1},
        )
        later = replace(practice, observed=((1, (0.12, 0.82), 1),))
        self.assertNotIn("transfer", observed(replace(u, visits=(source, later, post))))
        tied = replace(post, observed=practice.observed)
        self.assertFalse(observed(replace(u, visits=(source, tied))))
        with self.assertRaises(ValueError):
            observed(
                replace(
                    u,
                    visits=(
                        source,
                        practice,
                        replace(post, tests=(exam((0, 2), 3, None),)),
                    ),
                )
            )


if __name__ == "__main__":
    unittest.main()
