"""Synthetic same-question classes. No data or API access."""

import unittest

from teaching_pilot.active_questions import FollowUp, Topic, evidence
from teaching_pilot.branch_tutor import read_turns
from teaching_pilot.calculations import compile_lesson
from teaching_pilot.repair_stream import Transcript
from teaching_pilot.tutorial_class import Coach, Explain, TutorialClass
from teaching_pilot.tutorial_plan import Calendar, Instructor
from teaching_pilot.tutorial_study import STRATEGIES, play, practice
from test_active_questions import ERROR, FIRST, LAST, WAIT, A, D, Q, text

WRONG = FollowUp(0, "16", "correct")
APPLY = FollowUp(0, "15", "apply")


def lesson(*sessions, draft=D, extra=False):
    q, a = Q, A
    if extra:
        q += " How many remain in 2 such stores?"
        a = a.rsplit("\n", 1)[0] + "\nBoth stores have 10 * 2 = 20 pens.\n20"
    c = compile_lesson(q, a)
    cases = []
    for i, rows in enumerate(sessions):
        raw = text(rows)
        rec = Transcript(q, "unit", draft, a, read_turns(raw), True, i)
        cases.append(evidence(rec, raw, c))
    return Topic("unit", q, a, draft, c, True, tuple(cases), 0, len(cases))


class Tutorials(unittest.TestCase):
    def test_same_offer_private_vs_public(self):
        topic = lesson([FIRST, WAIT], [FIRST, WAIT, WAIT, WAIT])

        def run(recipient):
            r = TutorialClass(topic)
            r.receive()
            r.teach(Coach((0,), 1, 0, APPLY))
            r.receive()
            r.teach(Explain(1, recipient))
            view = r.receive()
            self.assertEqual(set(view["cases"]), {1})
            r.teach(Coach((1,), 1, 0, APPLY))
            r.receive()
            r.teach(Explain(1, 1))
            return r

        private = run(0)
        public = run(None)
        self.assertEqual(private.score()["final"], 2)
        self.assertEqual(public.score()["final"], 1)
        self.assertEqual(public.log[2]["attempts"][1], "already shown or assigned")

    def test_group_uses_one_template_and_separate_records(self):
        r = TutorialClass(lesson([ERROR, WAIT], [FIRST, WAIT]))
        r.receive()
        # The second case did not submit 16. A known worked input allows a
        # generic application but no imported claim or comparison.
        result = r.teach(Coach((0, 1), 1, 0, WRONG))
        self.assertEqual(result["attempts"], {0: "assigned", 1: "general"})
        r.receive()
        feedback = r.teach(Explain(1))
        self.assertEqual(feedback["closed"], (0, 1))
        self.assertEqual(r.score()["shared"], 1)
        self.assertEqual(r.score()["personal_final"], 1)
        self.assertEqual(practice(r, 0)[-1]["comparison"]["value"], "11")
        self.assertNotIn("comparison", practice(r, 1)[-1])

    def test_no_backdating_or_feedback_after_departure(self):
        r = TutorialClass(lesson([FIRST], [WAIT, WAIT]))
        r.receive()
        r.teach(Coach((0,), 1, 0, APPLY))
        r.receive()
        with self.assertRaises(ValueError):
            r.teach(Explain(1, 0))
        self.assertFalse(r.teach(Explain(1))["closed"])
        self.assertEqual(r.score()["expired"], 1)
        self.assertFalse(practice(r, 0))

    def test_same_round_derive_then_advance_and_shared_input(self):
        r = TutorialClass(lesson([FIRST, LAST, WAIT], extra=True))
        v = r.receive()
        self.assertNotIn("15 - 5 = 10.", str(v["cases"]))
        r.teach(Coach((0,), 1, 0, APPLY))
        v = r.receive()
        self.assertEqual(v["cases"][0]["returned"], (1,))
        r.teach(Coach((0,), 2, 1))
        r.receive()
        r.teach(Explain(2, 0))
        self.assertEqual(r.score()["recorded"], 1)
        self.assertEqual(r.score()["continued_final"], 1)
        self.assertEqual(r.score()["personal_final"], 1)
        book = r.workbook(0)
        self.assertEqual(list(book.questions()), [0])
        with self.assertRaises(ValueError):
            book.answer(2, "10*2", 20)
        self.assertFalse(book.answer(0, "12+3", 16))
        self.assertTrue(book.answer(0, "12+3", 15))
        self.assertEqual(book.questions()[1]["your_results"], {0: "15"})
        self.assertTrue(book.answer(1, "15-5", 10))
        self.assertEqual(book.questions()[2]["your_results"], {1: "10"})
        self.assertEqual(len(practice(r, 0)), 3)

    def test_prompted_solution_cannot_check_itself(self):
        r = TutorialClass(lesson([FIRST, ("(telling) The remainder is 10.", LAST[1])]))
        r.receive()
        r.teach(Coach((0,), 1, 0, APPLY))
        v = r.receive()
        self.assertEqual(v["cases"][0]["waiting"], (1,))
        r.teach(None)
        self.assertEqual(r.score()["recorded"], 0)
        self.assertEqual(r.score()["final"], 0)

    def test_pending_input_is_unavailable(self):
        r = TutorialClass(lesson([FIRST, WAIT, WAIT], extra=True))
        r.receive()
        r.teach(Coach((0,), 1, 0, APPLY))
        r.receive()
        receipt = r.teach(Coach((0,), 2, 1))
        self.assertEqual(receipt["attempts"][0], "input awaits feedback")
        r.receive()
        r.teach(Explain(1, 0))
        self.assertEqual(r.score()["final"], 0)

    def test_feedback_can_link_a_new_error_but_common_draft_is_separate(self):
        for action, personal in ((Explain(1), 0), (Explain(1, None, WRONG), 1)):
            r = TutorialClass(lesson([WAIT, ERROR], draft=FIRST[1]))
            r.receive()
            r.teach(Coach((0,), 1, 0, APPLY))
            r.receive()
            r.teach(action)
            self.assertEqual(r.score()["personal_final"], personal)
            self.assertEqual(r.score()["on_return"], personal)
            self.assertEqual(r.score()["revised_final"], personal)
            self.assertEqual(r.score()["final"], 1)

    def test_changed_reasoning_can_change_the_returned_correction(self):
        r = TutorialClass(lesson([FIRST, ERROR]))
        r.receive()
        r.teach(Coach((0,), 1, 0, APPLY))
        r.receive()
        r.teach(Explain(1, 0, WRONG))
        self.assertEqual(r.score()["revised_while_open"], 1)
        self.assertEqual(r.score()["contrast"], 1)
        self.assertEqual(practice(r, 0)[-1]["diagnosis_round"], 2)

    def test_prior_method_and_cohort_choice(self):
        r = TutorialClass(lesson([WAIT, WAIT, WAIT], [WAIT, WAIT, WAIT]))
        r.receive()
        r.teach(Explain(0, 0))
        r.receive()
        response = r.teach(Coach((0, 1), 1, 0))
        self.assertEqual(response["attempts"], {0: "assigned", 1: "missing source"})
        r.receive()
        r.teach(Explain(1))
        self.assertEqual(r.score()["served"], 1)
        self.assertEqual(r.score()["personal_final"], 0)

    def test_no_repeated_turn_or_hidden_claim(self):
        r = TutorialClass(lesson([ERROR, WAIT], [WAIT, WAIT]))
        with self.assertRaises(RuntimeError):
            r.teach(None)
        v = r.receive()
        self.assertNotIn("probing", str(v))
        with self.assertRaises(RuntimeError):
            r.receive()
        with self.assertRaises(ValueError):
            r.teach(Coach((0, 0), 1, 0, WRONG))
        with self.assertRaises(ValueError):
            r.teach(Coach((0,), 1, 1, WRONG))
        self.assertFalse(r.assigned)
        r.teach(Coach((1,), 1, 0, WRONG))
        self.assertFalse(r.assigned)
        with self.assertRaises(RuntimeError):
            r.score()

    def test_scheduling_and_task_equivalence(self):
        topic = lesson([FIRST, WAIT], [FIRST, WAIT])
        self.assertEqual(play(topic, "history").score()["personal_final"], 2)
        self.assertEqual(play(topic, "private").score()["personal_final"], 1)
        for policy in STRATEGIES:
            room = play(topic, policy)
            self.assertEqual(len(room.log), 2)
            self.assertEqual(
                sum(len(practice(room, i)) > 0 for i in range(2)),
                room.score()["served"],
            )

    def test_fixed_slot_can_still_reach_a_group_after_new_evidence(self):
        topic = lesson([WAIT, FIRST], [WAIT, FIRST], draft=FIRST[1])
        room = play(topic, "script")
        self.assertEqual(room.actions[1], Explain(1, None, APPLY))
        self.assertEqual(room.log[1]["closed"], (0, 1))
        self.assertEqual(room.score()["personal_final"], 2)
        self.assertEqual(room.score()["revised_final"], 0)

    def test_first_action_independent_of_future_work(self):
        for policy in STRATEGIES:

            def move(later, policy=policy):
                room = TutorialClass(lesson([FIRST, later, WAIT], [ERROR, WAIT, later]))
                actor = Instructor(room.lesson, policy)
                return actor.choose(room.receive())

            self.assertEqual(move(WAIT), move(LAST))

    def test_forecast_will_not_pay_for_incomplete_work(self):
        r = TutorialClass(lesson([FIRST]))
        view = r.receive()
        teacher = Instructor(r.lesson, "history")
        self.assertIsNone(teacher.choose(view))
        self.assertEqual(
            Calendar(r.lesson, view, teacher.records).plan()[0], (0, 0, 0, 0)
        )
