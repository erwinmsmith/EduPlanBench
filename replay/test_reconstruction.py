"""Invariants on synthetic worksheets, resources and unobserved exit tests."""

import json
import unittest
from dataclasses import replace

import numpy as np

from teaching_pilot.course_kt import Course, Unit, Visit, joint, transfer
from teaching_pilot.course_study import simulate
from teaching_pilot.dispatch import (
    Dispatch,
    ceilings,
    grade,
    initial,
    inspect_steps,
    reference,
)
from teaching_pilot.dispatch_reader import features
from teaching_pilot.dispatch_worker import VIEWS, parse, request
from teaching_pilot.exit_checks import (
    alternate_exit,
    options,
    original_dates,
    real_exits,
    recorded_exit,
)
from teaching_pilot.exit_study import learner
from teaching_pilot.followup_text import digits
from teaching_pilot.handoff import Session
from teaching_pilot.joint_kt import table
from teaching_pilot.lesson_edit import export_case
from teaching_pilot.marked import advance, select, sheets, start
from teaching_pilot.release_order import calendar, decode, forget, handed, render


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.c = {
            "steps": [["count", "+", 2, 3], ["total", "*", "count", 2]],
            "draft": [5, "!20"],
        }
        self.s = Session(
            "PRIVATE",
            "Tickets",
            "I get 5 and 20.",
            "10",
            (
                ("How many?", "I added 2 and 3 to get 5."),
                ("Explain", "I should subtract."),
                ("Check", "FUTURE"),
            ),
            "GRADE",
        )
        self.row = {"probes": ["Combine two groups.", "What do the tickets cost?"]}
        self.env = Dispatch(self.s, self.c, self.row)

    def test_retraction_reopens_initially_correct_parent(self):
        events = [(set(), ()), (set(), ((0, "model"),)), ({0}, ((0, "clear"),))]
        gold = list(reference(self.c, events, [{0}, set(), {0}]))
        self.assertEqual(
            [inspect_steps(self.c, g)[0] for g in gold],
            [((1, "model"),), ((0, "contrast"),), ((0, "transfer"),)],
        )
        self.env.submit(initial(self.c))
        update = self.env.submit((("contrast", 0), ("model", -1)))
        self.assertEqual(update["withdraw"], ((1, "model"),))
        self.assertEqual(update["issue"], ((0, "contrast"),))
        self.assertNotIn("FUTURE", str(update))
        with self.assertRaises(RuntimeError):
            self.env.handoff(1)
        last = self.env.submit((("transfer", 2), ("reuse", 2)))
        self.assertEqual(last["active"], ((0, "Combine two groups."),))
        self.assertEqual(self.env.handoff(1)[0][-1], self.s.turns[0][1])
        self.assertEqual(self.env.handoff(2)[0][-1], self.s.turns[2][0])
        result = grade(self.env, gold)
        self.assertEqual((result["complete_grounded"], result["transition"]), (1, 2))

    def test_mistakes_cannot_be_rewritten_and_dates_never_look_forward(self):
        x = (("reuse", 2), ("model", -1))
        self.env.submit(x)
        self.env.submit(None)
        self.env.submit(initial(self.c))
        gold = list(reference(self.c, [(set(), ())] * 3, [set()] * 3))
        self.assertIsNone(self.env.handoff(0)[0][-1])
        r = grade(self.env, gold)
        self.assertEqual(
            (r["correct"], r["grounded"], r["final"], r["complete"]), (2, 1, 1, 0)
        )
        with self.assertRaises(RuntimeError):
            self.env.submit(x)

    def test_prefix_and_openings(self):
        obj = export_case(self.s, self.c, self.row)
        for mode in VIEWS:
            raw = request(obj, mode, 1, initial(self.c))
            self.assertNotIn("FUTURE", raw)
            self.assertNotIn("GRADE", raw)
            self.assertNotIn("PRIVATE", raw)
            payload = json.loads(json.loads(raw)["messages"][1]["content"])
            self.assertEqual("previous_notes" in payload, mode in ("ledger", "linked"))
            if mode in ("ledger", "latest"):
                self.assertEqual(len(payload["records"]), 1)
        self.assertIsNone(parse('{"steps":[["reuse",true]]}', 1))
        self.assertIsNone(parse('{"steps":[["check",-1]]}', 2))

    def test_restricted_features(self):
        def read(s, mode):
            return list(features([(0, 0, s, self.c, None, None)], mode))[-2:]

        altered = replace(
            self.s, turns=(("How many?", "2 equals 3 minus 5"), *self.s.turns[1:])
        )
        for mode in ("numbers", "latest", "hybrid"):
            self.assertEqual(read(self.s, mode), read(altered, mode))
        self.assertNotEqual(read(self.s, "full"), read(altered, "full"))

    def test_hindsight(self):
        a, b, c = ((0, "model"),), ((0, "transfer"),), ((1, "check"),)
        stats = ceilings([a, a, b, c, a])
        self.assertEqual(
            (stats["static"], stats["once"], stats["fixed_by_step"], stats["returns"]),
            (2, 2, 3, 1),
        )
        self.assertEqual(ceilings([a, (), ()])["fixed_kind"], 2)

    def test_proof_filter(self):
        d = start("model")
        d = advance(d, 0, "clear", 0.0, 1.0)
        d = advance(d, 1, "clear", 1.0, 0.0)
        self.assertEqual(select(d, "clear"), ("reuse", 0))
        d = advance(d, 2, "model", 0.0, 0.0)
        self.assertEqual(select(d, "model"), ("contrast", 0))
        d = advance(d, 3, "clear", 0.0, 1.0)
        self.assertEqual(select(d, "clear"), ("transfer", 1))
        self.assertAlmostEqual(sum(advance(d, 4, "clear", 0.12, 0.7).values()), 1.0)

    def test_long_range_release_history(self):
        versions = {
            (True, False): 1,
            (False, False): 0,
            (True, True): 1,
            (False, True): 0,
        }
        first = {1: 0, 2: 4}
        self.assertEqual(
            [forget(versions, first, 5, w) for w in range(6)], [2, 2, 2, 2, 2, 0]
        )

    def test_release_contrasts_hold_numbers_and_exchange_fixed(self):
        case = {**self.c, "draft": ["!6", "!20"]}
        spec = {"sessions": [{"replies": [{"0": 5}, {"1": 10}]}]}
        marks = list(sheets(case, spec, 0))
        first = calendar(case, marks, 1)
        self.assertEqual(first, {0: 0})
        self.assertEqual(calendar(case, marks, 0), {})
        a, b = (render(case, first, (x,)) for x in (True, False))
        self.assertEqual(a[0], b[0][::-1])
        self.assertEqual(digits(a[0][0]), digits(b[0][0]))
        events = [(set(), ((0, "clear"),)), (set(), ((1, "clear"),))]
        readings = {(t, k): (0.0, float(t == k)) for t in range(2) for k in range(2)}
        for cards, early, expect in ((a, {0}, ((0, "transfer"),)), (b, set(), ())):
            gold = handed(case, events, [{0}, {1}], first, early)
            self.assertEqual(inspect_steps(case, gold)[0], expect)
            self.assertEqual(decode(case, marks, first, cards, readings), expect)
        self.assertEqual(
            decode(case, marks, first, None, readings, access="uncertain"),
            decode(case, marks, first, a, readings, access="uncertain"),
        )


class ExitTest(unittest.TestCase):
    def setUp(self):
        self.e = np.array([0.1, 0.5, 0.3, 0.9])
        self.exam = (((0, 1), self.e, self.e, 1),)
        self.solo = (0.2, 0.8)
        self.x = (0, self.solo, 1)
        self.y = (1, self.solo, 0)
        dates = (
            Visit(0, self.exam, (), ()),
            Visit(1, (), (), (self.x,)),
            Visit(2, (), (), (self.x, self.x, self.y)),
        )
        self.u = Unit(
            joint([0.25, 0.55]),
            dates,
            ((self.solo,) * 3,) * 2,
            (0.3, 0.95),
            skills=(10, 20),
        )
        self.means = {10: self.solo, 20: self.solo}

    def alternate(self, used=(4,)):
        return alternate_exit(
            self.u,
            set(used),
            {(10, 20): [4, 5]},
            {4: (10, 20), 5: (20, 10)},
            {4: 0.2, 5: 0.7},
            0.3,
            [0.0, 0.3, 0.8, 1.0, 0.1],
        )

    def test_tied_batch_reserved_as_a_whole(self):
        u = recorded_exit(self.u, self.means)
        self.assertEqual(u.slots, 1)
        self.assertEqual(u.visits[1].choices, (0, 1))
        self.assertEqual(len(u.visits[-1].tests), 3)
        self.assertEqual(u.visits[-1].observed, ())
        self.assertEqual(options(Course(u)), ({1}, {1}))
        with self.assertRaises(ValueError):
            recorded_exit(u, self.means)
        err = real_exits(u)["solo"]
        np.testing.assert_allclose(err[0], err[1])
        self.assertEqual(len(err), 3)

    def test_only_pending_partner_and_strict_feedback(self):
        u = replace(
            self.u,
            visits=(
                replace(self.u.visits[0], choices=(0, 1)),
                self.u.visits[1],
                replace(self.u.visits[2], observed=(self.x,)),
            ),
        )
        z = recorded_exit(u, self.means)
        self.assertEqual(z.visits[1].choices, (0,))
        self.assertEqual(options(Course(z)), ({1}, set()))

    def test_only_unseen_forms_in_actual_orientation(self):
        u = self.alternate()
        self.assertEqual(self.alternate((4, 5)).slots, 0)
        self.assertEqual(u.slots, 2)
        self.assertEqual(u.visits[-1].choices, ())
        axes, public, sealed, y = u.visits[-1].tests[0]
        np.testing.assert_allclose(
            sealed, table(np.array([0.0, 0.3, 0.8, 1.0, 0.1]), 0.7, 0.3)[[0, 2, 1, 3]]
        )
        np.testing.assert_allclose(public, sealed)
        self.assertEqual(axes, (0, 1))
        self.assertIsNone(y)
        with self.assertRaises(ValueError):
            real_exits(u)

    def test_no_dose_comparison_preserves_denominator(self):
        u = self.alternate()
        z = original_dates(self.u, u)
        self.assertEqual(z.slots, 0)
        row, values = learner([self.u], [z], 8, 1, 1000, scheduled=[u])
        self.assertEqual(row["scored"], u.questions)
        np.testing.assert_equal(values["rolling"], np.zeros(8))

    def test_dead_end_is_not_a_choice(self):
        z = replace(
            self.u,
            tools=((self.solo,),) * 2,
            visits=(
                self.u.visits[0],
                replace(self.u.visits[1], choices=(0, 1)),
                replace(self.u.visits[2], choices=(0,)),
            ),
        )
        self.assertEqual(options(Course(z)), ({1, 2}, set()))
        with self.assertRaises(ValueError):
            options(Course(replace(z, tools=((), ()))))

    def test_pair_mask_retains_solo_feedback(self):
        # The first observation is informative about the first skill only.
        solo = (((0,), self.e, self.e, 1),)
        u = replace(
            self.u,
            visits=(
                Visit(0, solo, (), ()),
                Visit(1, (), (0, 1), ()),
                Visit(2, self.exam, (), ()),
            ),
        )
        course = Course(u)
        np.testing.assert_allclose(transfer(course), transfer(course, hide_pairs=True))
        values, _ = simulate(course, 64, 22, compare_pairs=True)
        np.testing.assert_allclose(values["rolling"], values["skip_pairs"])
        z = Course(self.alternate())
        np.testing.assert_allclose(
            transfer(z, observe_tests=False), transfer(z, hide_pairs=True)
        )
        values, _ = simulate(z, 64, 22, compare_pairs=True)
        np.testing.assert_allclose(values["past_only"], values["skip_pairs"])

    def test_only_real_retakes_with_intervening_solo(self):
        visits = self.u.visits
        v = Visit(2, self.exam, (), (self.x,))
        self.assertEqual(
            real_exits(replace(self.u, visits=(visits[0], v)))["joint"], []
        )
        self.assertEqual(
            len(real_exits(replace(self.u, visits=(*visits[:2], v)))["joint"]), 1
        )

    def test_hidden_log_cannot_drive_the_controller(self):
        u = recorded_exit(self.u, self.means)
        alt = replace(
            u,
            visits=tuple(
                replace(v, tests=tuple((ks, e, b, 1 - y) for ks, e, b, y in v.tests))
                for v in u.visits
            ),
        )
        x = simulate(Course(u), 64, 22, compare_pairs=True)[0]
        y = simulate(Course(alt), 64, 22, compare_pairs=True)[0]
        for mode in x:
            np.testing.assert_array_equal(x[mode], y[mode])


if __name__ == "__main__":
    unittest.main()
