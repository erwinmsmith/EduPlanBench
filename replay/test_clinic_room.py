"""Small constructed examples of attributable work and individual handback."""

import json
import unittest

from teaching_pilot.board_plan import compile_plan
from teaching_pilot.calculations import compile_lesson
from teaching_pilot.clinic_curriculum import reconnect
from teaching_pilot.clinic_evidence import grouping, regroup, roles
from teaching_pilot.clinic_plan import RULES, decision
from teaching_pilot.clinic_room import Clinic
from teaching_pilot.clinic_study import result
from teaching_pilot.solution_board import Move, closure
from teaching_pilot.solution_session import score
from teaching_pilot.workshop_math import expression
from test_board import plan
from test_solution_board import END, PROBLEM, START, SUB, take


def room(*seq, formulas=("12+3", "s1-5")):
    return Clinic(compile_plan(plan(*formulas)), PROBLEM, seq)


class Classroom(unittest.TestCase):
    def test_missing_input_can_be_taught_without_inventing_a_student_result(self):
        b = room([END], [START])
        step = take(b, "derive", 0, 0)
        self.assertIn("12 + 3", b.teach(step))
        self.assertTrue(b.preview(step)["return_now"])
        b.advance(step)
        row = result(b, 0)
        self.assertEqual((row["student"], row["bridge"], row["independent"]), (1, 1, 0))
        self.assertEqual(result(b, 1)["complete"], 0)
        with self.assertRaises(ValueError):
            b.contributions(Move("derive", 0, 1, step.examples))

    def test_reconstructing_an_input_to_an_error_alone_cannot_close_it(self):
        b = room([("How many remain?", "15 - 5 = 11.")])
        b.advance(take(b, "derive", 0, 0))
        self.assertFalse(score(b)["complete"])
        b.advance(take(b, "explain", 0, 1))
        self.assertEqual(result(b, 0)["endpoint"], "error")
        self.assertFalse(result(b, 0)["student"])

    def test_retroactive_board_completion_requires_handback(self):
        b = room([END], [START, SUB])
        b.advance(take(b, "present", 0, 1))
        b.advance(take(b, "ask", 1, 0))
        self.assertIn(1, closure(b.public))
        self.assertFalse(score(b)["complete"])
        self.assertTrue(b.view("", b.menu(), 1)["group"][0]["waiting_for_return"])
        b.advance(take(b, "return", 0, 1))
        self.assertEqual(b.delivered[0][0], 3)
        self.assertTrue(result(b, 0)["mixed"])
        self.assertFalse(result(b, 1)["complete"])

    def test_followup_is_a_real_pending_application(self):
        b = room([SUB, END], [START, END])
        move = take(b, "present", 0, 0)
        self.assertEqual(move.follow, 1)
        self.assertIn("____", b.teach(move))
        self.assertEqual(b.advance(move), (0,))
        self.assertEqual(b.visits, [2, 1])
        self.assertEqual(result(b, 0)["elicited"], 1)
        self.assertTrue(result(b, 0)["independent"])

    def test_course_fork_is_decided_before_the_reply(self):
        b = room([SUB, END], formulas=("12+3", "s1-5", "s1+7", "s2+s3"))
        forks = [m for m in b.menu() if m.method == "present"]
        self.assertEqual({m.follow for m in forks}, {1, 2})
        b.advance(next(m for m in forks if m.follow == 2))
        self.assertIn((0, 2), b.pending)
        self.assertNotIn(1, closure(b.public))

    def test_forward_demonstration_requires_a_proven_student_input(self):
        b = room([SUB, ("Apply.", "10 * 2 = 20.")], formulas=("12+3", "s1-5", "s2*2"))
        step = take(b, "extend", 0, 1)
        self.assertEqual(step.follow, 2)
        self.assertNotIn("= 20", b.teach(step))
        b.advance(step)
        self.assertTrue(result(b, 0)["elicited"])
        self.assertEqual(result(b, 0)["bridge"], 1)
        self.assertFalse(any(m.method == "extend" and m.target == 2 for m in b.menu()))
        self.assertFalse(any(m.method == "extend" for m in room([SUB]).menu()))

    def test_open_work_progresses_while_someone_else_gets_help(self):
        b = room([START, START, END], [START, SUB])
        self.assertEqual(b.advance(take(b, "ask", 0, 1)), (0,))
        self.assertEqual(b.working, {0})
        self.assertEqual(b.advance(take(b, "ask", 1, 0)), (0, 1))
        self.assertTrue(result(b, 0)["complete"])
        self.assertFalse(result(b, 1)["complete"])

    def test_retraction_invalidates_delivered_proof(self):
        b = room([SUB, END, ("Check.", "10 was incorrect.")])
        b.advance(take(b, "present", 0, 0))
        self.assertTrue(result(b, 0)["complete"])
        b.advance(take(b, "listen", 0, None))
        self.assertFalse(b.delivered)
        self.assertFalse(result(b, 0)["complete"])

    def test_an_older_intermediate_can_be_cited_in_the_final_conference(self):
        b = room([SUB, START, END])
        b.advance(take(b, "listen", 0, None))
        b.advance(take(b, "listen", 0, None))
        full = take(b, "present", 0, 1)
        short = take(b, "present", 0, 1, recent="personal")
        self.assertEqual(len(full.examples), 2)
        self.assertEqual(len(short.examples), 1)
        self.assertTrue(b.preview(full)["return_now"])
        self.assertNotIn("return_now", b.preview(short))
        b.advance(full)
        self.assertTrue(result(b, 0)["earlier"])

    def test_no_unopened_answers_in_any_choice(self):
        b = room([START, ("Check.", "secret response")], [SUB])
        c = room([START, ("Check.", "15-5=10.")], [SUB])
        self.assertEqual(b.view("", b.menu(), 2), c.view("", c.menu(), 2))
        text = json.dumps(b.view("", b.menu(), 2))
        self.assertNotIn("secret", text)
        self.assertNotIn("12 + 3", text)
        for mode in RULES:
            self.assertEqual(
                decision(b, b.menu(), mode, 2), decision(c, c.menu(), mode, 2)
            )


class Working(unittest.TestCase):
    def test_regroup_one_subtotal_and_keep_every_other_term(self):
        ref = expression("50-3-21-7")
        self.assertIsNone(regroup(ref, expression("42-23")))
        self.assertIsNone(regroup(ref, expression("50+31")))
        self.assertEqual(regroup(ref, expression("50-31"))[1], 31)
        b = room([("Explain.", "50-31=19.")], formulas=("50-3-21-7",))
        self.assertFalse(score(b)["complete"])
        m = take(b, "explain", 0, 0)
        self.assertIn("= 31", b.teach(m))
        b.advance(m)
        row = result(b, 0)
        self.assertEqual(
            (row["complete"], row["grouped"], row["independent"]), (1, 1, 0)
        )

    def test_local_regrouping_keeps_shared_inputs(self):
        b = room([START], formulas=("80/20", "s1*2", "43-s1-s2"))
        k, needs, (_, value) = grouping(b.plan, expression("43-12"))
        self.assertEqual((k, needs, value), (2, (0, 1), 12))

    def test_alternative_path_and_unrelated_amount(self):
        b = room([("Explain.", "3+12-5=10.")], [("Explain.", "20-10=10.")])
        self.assertEqual(roles(b.plan, expression("12-(5-3)")), (1, ()))
        self.assertIsNone(roles(b.plan, expression("20-10")))
        b.advance(take(b, "present", 0, 1))
        self.assertTrue(result(b, 0)["independent"])
        self.assertFalse(result(b, 1)["complete"])
        self.assertFalse(any(m.pupil == 1 for m in b.menu()))

    def test_disclosure_requires_teacher_and_remains_guided(self):
        b = room([SUB], [("The answer is 10.", "15-5=10.")])
        self.assertFalse(any(m.method == "present" and m.pupil == 1 for m in b.menu()))
        b.advance(take(b, "explain", 1, 1))
        row = result(b, 1)
        self.assertEqual((row["complete"], row["guided"], row["student"]), (1, 1, 0))
        self.assertFalse(result(b, 0)["complete"])

    def test_echo_alone_cannot_be_the_final_calculation(self):
        b = room(
            [("The answer is 10.", "Yes, 10.")],
            [("Explain.", "The bus is 10 miles away.")],
        )
        self.assertFalse(b.menu())
        self.assertFalse(score(b)["complete"])

    def test_cannot_diagnose_without_a_live_submission(self):
        b = room([END, ("Think again.", "10 was incorrect.")])
        old = take(b, "derive", 0, 0)
        b.advance(take(b, "listen", 0, None))
        with self.assertRaises(ValueError):
            b.contributions(old)

    def test_withdrawn_group_is_no_longer_a_source(self):
        b = room(
            [("Explain.", "50-31=19."), START, ("Check.", "19 was incorrect.")],
            formulas=("50-3-21-7",),
        )
        b.advance(take(b, "explain", 0, 0))
        self.assertTrue(result(b, 0)["complete"])
        b.advance(take(b, "listen", 0, None))
        self.assertFalse(result(b, 0)["complete"])


class Textbook(unittest.TestCase):
    def test_relative_speed_is_not_a_free_given_of_the_same_magnitude(self):
        ref = compile_lesson(
            "Speed 18, speed 9, start 90, margin 18.",
            "Available distance 90 - 18 = 72.\nClosing speed 18 - 9 = 9.\nTime 72 / 9 = 8.\n8",
        )
        p = reconnect(ref)
        self.assertEqual(ref.parents[-1], (0,))
        self.assertEqual(p.parents[-1], (0, 1))
        self.assertEqual(roles(p, expression("72/9")), (2, (0, 1)))
        self.assertEqual(roles(p, expression("(90-18)/(18-9)")), (2, ()))
        self.assertEqual(p.run(), ref.run())
        self.assertEqual(reconnect(p), p)

    def test_two_equal_subtotals_require_both_sources(self):
        ref = compile_lesson(
            "Two classes",
            "First 7 + 3 = 10.\nSecond 6 + 4 = 10.\nTotal 10 + 10 = 20.\n20",
        )
        self.assertEqual(reconnect(ref).parents[-1], (0, 1))

    def test_multiple_possible_uses_are_not_assigned_by_proximity(self):
        ref = compile_lesson(
            "5 dollars originally.",
            "Next 3 + 2 = 5.\nAfter 5 + 4 = 9.\nTotal 9 + 5 = 14.\n14",
        )
        self.assertEqual(reconnect(ref), ref)
        ref = compile_lesson("5 dollars.", "First 2 + 3 = 5.\nDifference 5 - 5 = 0.\n0")
        self.assertEqual(reconnect(ref), ref)

    def test_rate_changes_representation_only_with_a_percent_context(self):
        ref = compile_lesson(
            "Initial 70%.", "The percentage 100 - 70 = 30.\nTotal 6 / 0.3 = 20.\n20"
        )
        p = reconnect(ref)
        self.assertEqual(p.parents[-1], (0,))
        self.assertEqual(p.run(), ref.run())
        unrelated = compile_lesson(
            "Subtract 70.", "Difference 100 - 70 = 30.\nTotal 6 / 0.3 = 20.\n20"
        )
        self.assertEqual(reconnect(unrelated), unrelated)
