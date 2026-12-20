"""Small executable cases of delayed work and competing KT recommendations."""

import json
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from teaching_pilot.calculations import compile_lesson
from teaching_pilot.course_practice import Term, candidates, follow_up, teach_term
from teaching_pilot.course_practice_study import evaluate
from teaching_pilot.lesson_return import ReturnRoom
from teaching_pilot.linked_practice import Card
from teaching_pilot.practice_class import Exercise, Module, kernels
from teaching_pilot.quantity_return import exchanges
from teaching_pilot.repair_stream import Transcript
from teaching_pilot.return_study import stream_tasks, study
from teaching_pilot.solution_conference import Conference, Discussion, run

Q = "A shop has 12 pens, receives 3 and sells 5. How many remain?"
A = "The shipment gives 12 + 3 = 15 pens.\nThe remainder is 15 - 5 = 10 pens.\n10"
P = compile_lesson(Q, A)


def case(*turns):
    return Transcript(Q, "case", "I need help.", A, tuple(turns), False, 0)


class Returns(unittest.TestCase):
    def test_question_and_delayed_regression(self):
        r = case(
            ("What is 12 + 3?", "9."),
            ("Try that again.", "12 + 3 = 15."),
            ("Use the result.", "9 - 5 = 4."),
        )
        _, (claim,), (correct,), (later,) = list(exchanges(r, P))
        self.assertIsNone(claim.calc.tree)
        self.assertEqual(claim.kind, "inspect")
        self.assertEqual(correct.kind, "reuse")
        self.assertEqual(later.carried, ((0, claim.at),))
        self.assertEqual(later.kind, "carry")

    def test_hints_and_negation(self):
        r = case(
            ("Is your shipment 15?", "12 + 3 = 15."),
            ("What is the shipment?", "It is not 9."),
            ("How many in the shipment?", "15 pens."),
        )
        _, (hint,), denied, (value,) = list(exchanges(r, P))
        self.assertEqual(hint.kind, "guided")
        self.assertFalse(denied)
        self.assertEqual(value.kind, "justify")

    def test_learner_continues_and_retracts(self):
        r = case(
            ("What is 12 + 3?", "9."),
            ("Again", "12 + 3 = 15."),
            ("Use your result", "15 - 5 = 10."),
            ("Are you sure?", "12 - 3 = 9."),
        )
        room = ReturnRoom(r, P)
        room.receive()
        room.teach(Card(0, "inspect", (1, 0, 0)))
        self.assertFalse(room.worksheet().answer(0, 15))
        self.assertEqual(room.receive()["answered"], (0,))
        room.teach(Card(1, "apply", parent=0))
        self.assertEqual(tuple(room.continuation().questions()), (1,))
        self.assertEqual(room.receive()["answered"], (0, 1))
        room.teach(None)
        self.assertFalse(room.continuation().questions())
        self.assertEqual(room.receive()["answered"], ())
        room.teach(Card(0, "rebuild", (4, 0, 0)))
        self.assertEqual(tuple(room.continuation().questions()), (0,))
        self.assertEqual(room.score()["submitted_path"], 1)
        self.assertEqual(room.score()["reopened"], 1)
        self.assertEqual(room.score()["submitted_fix"], 1)

    def test_explicit_retraction_without_an_alternative(self):
        r = case(
            ("What is 12 + 3?", "9."),
            ("Check", "12 + 3 = 15."),
            ("Sure?", "No, 12 + 3 = 15 is incorrect."),
        )
        room = ReturnRoom(r, P)
        room.receive()
        room.teach(Card(0, "inspect", (1, 0, 0)))
        self.assertEqual(room.receive()["answered"], (0,))
        room.teach(Card(1, "apply", parent=0))
        self.assertEqual(room.receive()["answered"], ())
        room.teach(None)
        self.assertTrue(room.score()["retracted"])
        self.assertTrue(room.score()["reopened"])
        self.assertEqual(set(room.continuation().questions()), {0})

    def test_fractional_input_in_a_rebuild(self):
        r = case(("First", "12 - 3 = 9."), ("Next", "15 + 5 = 20."))
        room = ReturnRoom(r, P)
        room.receive()
        room.teach(Card(0, "rebuild", (1, 0, 0)))
        room.receive()
        room.teach(Card(1, "rebuild", (2, 0, 0)))
        book = room.worksheet(inputs={(0, 0): Fraction(1, 3)})
        self.assertTrue(book.answer(0, Fraction(10, 3), setup="(1/3)+3"))
        self.assertTrue(book.answer(1, Fraction(-5, 3), setup="(10/3)-5"))

    def test_pack_and_visibility(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            f = td / "input.jsonl"
            f.write_text(
                json.dumps(
                    {
                        "question": Q,
                        "ground_truth": A,
                        "student_incorrect_solution": "?",
                        "conversation": "Teacher: What is 12 + 3?|EOM|Student: 9.|EOM|Teacher: Later question|EOM|Student: 9 - 5 = 4.",
                    }
                )
                + "\n"
            )
            study(f, td, build_only=True)
            ((h, r),) = stream_tasks(td)
            self.assertNotIn("Later question", str(h))
            self.assertNotIn("Later question", str(r.receive()))
            r.teach(None)
            self.assertEqual(r.receive()["question_before_reply"], "Later question")


class ConferenceTest(unittest.TestCase):
    def test_different_solution_paths(self):
        a = case(("Why?", "12 + 3 = 15."), ("", "Okay."))
        b = case(("What is 12 + 3?", "9."), ("", "9 - 5 = 4."))
        room = run([a, b], "history")
        self.assertEqual(room.score()["recheck"], 1)
        self.assertEqual(room.score()["carried"], 1)
        book = room.workbook(1)
        self.assertTrue(book.answer(0, 15, setup="12+3"))
        self.assertTrue(book.answer(1, 10, setup="15-5"))
        self.assertTrue(book.revisit(0).answer(1, 4, setup="9-5"))
        self.assertFalse(room.workbook(0).questions())
        self.assertFalse(run([a, b], "current").board)

    def test_closed_case(self):
        a = case(("", "Hold on."), ("", "12 + 3 = 15."))
        b = case(("", "15 - 5 = 10."))
        r = Conference([a, b])
        r.receive()
        r.teach(None)
        r.receive()
        r.teach(Discussion(0, 1, 0, 1))
        self.assertEqual(r.score()["invalid"], 1)
        self.assertFalse(r.available)
        with self.assertRaises(ValueError):
            Conference([a, replace(b, draft="Another version.")])

    def test_merged_workbook(self):
        q = "There are 12 and 3. Remove 5 and double what remains."
        a = "12+3=15\n15-5=10\n10*2=20\n20"
        first = replace(case(("", "12+3=15."), ("", "15-5=10.")), problem=q, answer=a)
        second = replace(case(("", "15-5=10."), ("", "10*2=20.")), problem=q, answer=a)
        room = run([first, second], "history")
        self.assertEqual(room.score()["linked"], 1)
        book = room.workbook(1)
        for k, (value, eq) in enumerate(((15, "3+12"), (10, "15-5"), (20, "10*2"))):
            self.assertEqual(set(book.questions()), {k})
            self.assertTrue(book.answer(k, value, setup=eq))


def part(key):
    prior = np.array([0.4, 0.2, 0.3, 0.1])
    test = np.array([[0.15, 0.45, 0.5, 0.92]])
    solo = (
        Exercise(key, (0,), np.array([0.2, 0.9])),
        Exercise(key + 1, (0,), np.array([0.35, 0.8])),
    )
    joint = (Exercise(key + 2, (0, 1), test[0]),)
    return Module(
        (key, key + 1),
        prior,
        (2, 4),
        (solo, joint),
        (key + 3,),
        test,
        test,
        ((key, key + 1),),
    )


def demo_kernel():
    return kernels(
        {
            "solo": [{"post": [0, 0.8]}, {"post": [0.2, 1]}],
            "pair0": [{"post": [0.2, 0.8, 0.2, 0.9]}, {"post": [0.4, 1, 0.6, 1]}],
            "pair1": [{"post": [0.1, 0.3, 0.9, 0.95]}, {"post": [0.3, 0.4, 0.9, 1]}],
        }
    )


class CalendarTests(unittest.TestCase):
    def test_single_time_and_sealed_grades(self):
        t = Term([part(1), part(10)], demo_kernel())
        self.assertEqual(t.dates, [2, 4])
        room = t.classroom(1)
        self.assertNotIn(4, room.observe()["catalog"])
        room.assign(1)
        self.assertNotIn(1, room.observe()["catalog"])
        self.assertIn(2, room.observe()["catalog"])
        with self.assertRaises(ValueError):
            room.assign(1)
        room.assign(12)
        self.assertIsNone(room.observe())
        self.assertEqual(room.finish()["goals"], 2)
        self.assertEqual(evaluate(Term([], demo_kernel()), 3, 4)["respond"], None)

    def test_law_of_total_probability_for_next_decision(self):
        t = Term([part(1), part(10)], demo_kernel())
        p = [m.prior[None, :] for m in t.parts]
        stock = np.zeros((1, 4), dtype=int)
        now = candidates(t, p, stock)
        conditional = follow_up(t, p, stock, now, condition=True)
        scheduled = follow_up(t, p, stock, now, condition=False)
        for j, i in enumerate(t.owners):
            move = t.option(j, 0).update
            rate = np.sum(move.prob * p[i])
            next_stock = stock.copy()
            next_stock[0, j] += 1
            branch = []
            for y in (0, 1):
                after = list(p)
                after[i] = move.advance(p[i], [y])
                branch.append(candidates(t, after, next_stock).max())
            expected = now[0, j] + (1 - rate) * branch[0] + rate * branch[1]
            self.assertAlmostEqual(conditional[0, j], expected)
            self.assertLessEqual(scheduled[0, j], expected + 1e-12)

    def test_no_grade_in_choice(self):
        left = part(1)
        right = replace(left, grade=1 - left.grade)
        for mode in ("respond", "plan", "adaptive", "scheduled", "solo_first"):
            a, b = [
                teach_term(Term([m], demo_kernel()), 10, 3, mode) for m in (left, right)
            ]
            np.testing.assert_array_equal(a["path"], b["path"])
            np.testing.assert_allclose(a["gain"], -b["gain"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
