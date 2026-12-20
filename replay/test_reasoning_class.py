"""Invented classrooms for the sequence of evidence and assignment of credit."""

import unittest
from dataclasses import replace

from teaching_pilot.calculations import compile_lesson
from teaching_pilot.reasoning_class import Clinic, Workshop, contrasts, support
from teaching_pilot.reasoning_plan import (
    Reader,
    schedule,
    signals,
    split,
    structure,
    train_on,
)
from teaching_pilot.reasoning_study import coverage, verify
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_tutorial_class import lesson


def action(k, t, i=0, j=0, move="audit"):
    return Workshop(k, ((i, (t, j, move)),))


def run(topic, actions):
    room = Clinic(topic)
    for a in actions:
        room.receive()
        room.teach(a)
    return room


class Clinics(unittest.TestCase):
    def test_direction_is_a_teaching_decision(self):
        course = lesson([LAST, FIRST], [FIRST, LAST])
        backward = run(course, [action(1, 1), action(0, 2)])
        self.assertEqual(backward.score()["backward"], 1)
        self.assertEqual(coverage(backward)["opposed"], 1)
        self.assertFalse(backward.check_role(0, 0, 1, 1))
        self.assertTrue(backward.check_role(0, 0, 1, 2))
        book = backward.workbook(0)
        self.assertNotIn(1, book.questions())
        self.assertFalse(book.answer(0, 15, setup=""))
        self.assertTrue(book.answer(0, 15, setup="3 + 12"))
        self.assertEqual(tuple(book.questions()[1]["from_steps"]), (0,))
        forward = run(course, [action(0, 1, 1), action(1, 2, 1)])
        self.assertEqual(forward.score()["links"], 1)
        self.assertEqual(forward.score()["backward"], 0)

    def test_reuse_requires_later_evidence(self):
        rows = [FIRST, LAST, ("(focus) Both stores?", "10 * 2 = 20.")]
        course = lesson(rows, extra=True)
        joined = run(course, [action(0, 1), action(1, 2), action(2, 3)])
        self.assertEqual(joined.score()["continued"], 1)
        self.assertEqual(joined.score()["complete"], 1)
        self.assertEqual(len(verify(joined)[0][0]), 3)
        late = run(course, [None, action(0, 1), action(1, 2)])
        self.assertFalse(late.connected)
        self.assertFalse(
            run(course, [None, action(1, 2), action(2, 3)]).score()["complete"]
        )

    def test_no_future_quote_or_departed_case(self):
        room = Clinic(lesson([FIRST], [LAST, WAIT]))
        room.receive()
        with self.assertRaises(RuntimeError):
            coverage(room)
        with self.assertRaises(ValueError):
            room.teach(action(0, 2))
        with self.assertRaises(ValueError):
            room.teach(Workshop(0, ((0, (1, 0, "audit")), (0, (1, 0, "interpret")))))
        self.assertFalse(room.pages)
        room.teach(action(0, 1))
        room.receive()
        with self.assertRaises(ValueError):
            room.teach(action(1, 1))
        room.teach(action(1, 1, 1))
        self.assertEqual(room.score()["links"], 0)

    def test_sentence_and_task_must_supply_material(self):
        course = lesson([("Tell me.", "I agree. 12 + 3 = 15."), LAST])
        self.assertFalse(run(course, [action(0, 1), action(1, 2)]).connected)
        self.assertFalse(
            run(course, [action(0, 1, j=1, move="reconstruct"), action(1, 2)]).connected
        )
        room = run(course, [action(0, 1, j=1), action(1, 2)])
        self.assertEqual(room.review(0, 0, 1)["opening"]["response"], "12 + 3 = 15.")
        self.assertEqual(room.score()["links"], 1)

    def test_wrong_input_is_executable(self):
        room = run(lesson([ERROR, LAST]), [action(0, 1), action(1, 2)])
        branch = room.alternate(0, 0, 1)
        self.assertTrue(branch.answer("16 - 5", 11))
        self.assertEqual(room.score()["alternate"], 1)
        self.assertEqual(len(verify(room)[1]), 1)

    def test_first_draft_precedes_every_individual_response(self):
        course = lesson([LAST], draft="12 + 3 = 16.")
        room = Clinic(course, draft=True)
        first = room.receive()
        self.assertEqual(first["time"], 0)
        self.assertEqual(first["batch"][0], (course.question, course.draft))
        with self.assertRaises(ValueError):
            room.teach(action(1, 1))
        room.teach(action(0, 0))
        view = room.receive()
        bids = {(0, 1): {(1, 0, "audit"): 1.0}}
        follow = schedule(room.lesson, view, (bids, {}))
        self.assertEqual(follow, action(1, 1))
        room.teach(follow)
        self.assertEqual(room.score()["early_plan"], 1)
        self.assertEqual(room.review(0, 0, 1)["opening"]["response"], course.draft)
        self.assertEqual(room.score()["alternate"], 1)
        self.assertEqual(coverage(room)["possible"], 1)
        self.assertEqual(run(course, [action(1, 1)]).score()["links"], 0)

    def test_recent_keeps_draft_without_keeping_intermediate_work(self):
        class Scores:
            def predict_proba(self, rows):
                return [(1.0, 0.0, 0.0) for _ in rows]

        room = Clinic(lesson([FIRST, LAST], draft="12 + 3 = 16."), draft=True)
        reader = Reader(room.lesson, (Scores(), None), current=True, keep_draft=True)
        reader.memory[0, 0] = {(0, 0, "audit"): 1.0, (1, 0, "audit"): 1.0}
        for _ in range(2):
            room.receive()
            room.teach(None)
        view = room.receive()
        reader.update(view)
        self.assertEqual({s[0] for s in reader.memory[0, 0]}, {0, 2})

    def test_revisit_freely_uses_a_previously_introduced_step(self):
        course = lesson([FIRST, LAST, FIRST], [WAIT, LAST, FIRST])
        room = Clinic(course)
        room.receive()
        room.teach(action(0, 1))
        room.receive()
        room.teach(action(1, 2, 1))
        view = room.receive()
        offers = ({(1, 0): {(3, 0, "audit"): 1.0}}, {})
        self.assertIsNone(schedule(room.lesson, view, offers, (0, 1), 1))
        self.assertEqual(
            schedule(room.lesson, view, offers, (0, 1), 1, True), action(0, 3, 1)
        )

    def test_scope_is_not_just_an_amount_or_noun(self):
        problem = "A fee before tax comes from 4 jobs at 3 each. What is the fee after tax of 2?"
        c = compile_lesson(
            problem, "Fee before tax is 4 * 3 = 12.\nFee after tax is 12 - 2 = 10.\n10"
        )
        for j, word in enumerate(("before", "after")):
            line = f"The fee {word} tax is 12."
            self.assertEqual(
                support(c, (), line, line, problem), {j: frozenset({"interpret"})}
            )
        self.assertIn(("per visit", "per year"), contrasts("6 per year", "6 per visit"))
        self.assertFalse(contrasts("per year", "each year"))

        def observe(word):
            return signals(c, 0, "fee", f"12 {word} tax", 1, 3, "numbers", problem)

        self.assertEqual(observe("before"), observe("after"))

    def test_unseen_expressions_and_no_bank_training(self):
        a = lesson([FIRST, LAST])
        b = replace(
            a,
            bank=False,
            lesson=compile_lesson("7 and 6 then 4", "7 + 6 = 13\n13 - 4 = 9\n9"),
        )
        c = replace(lesson([FIRST, LAST], extra=True), bank=False)
        self.assertEqual(structure(a.lesson), structure(b.lesson))
        self.assertEqual(split([a, b, c]), ([c], [a]))
        with self.assertRaises(ValueError):
            train_on([a], "numbers")

    def test_forecast_respects_evidence_and_fixed_priority(self):
        course = lesson([LAST, FIRST])
        room = Clinic(course)
        v = room.receive()
        bids = {(0, 1): {(1, 0, "audit"): 1.0}, (0, 0): {(1, 0, "audit"): 1.0}}
        future = {(0, 0, 2): 1.0, (0, 1, 2): 0.0}
        self.assertEqual(schedule(room.lesson, v, (bids, future)), action(1, 1))
        self.assertIsNone(schedule(room.lesson, v, (bids, future), (0, 1)))
        other = Clinic(lesson([LAST, WAIT]))
        self.assertEqual(v, other.receive())

    def test_a_repeated_quote_cannot_create_another_link(self):
        room = run(
            lesson([FIRST, LAST, LAST]), [action(0, 1), action(1, 2), action(1, 3)]
        )
        self.assertEqual(room.score()["links"], 1)
        self.assertEqual(room.connected[0, 0, 1], 2)
