"""Executable examples of the two new teaching interactions."""

import unittest

import numpy as np

from teaching_pilot.guided_work import Action, ExerciseBook, Workshop, transfer_tasks
from teaching_pilot.practice_class import (
    Classroom,
    Exercise,
    Module,
    Move,
    kernels,
    teach,
)


def workshop(labels):
    case = {
        "steps": [["packs", "*", 2, 4], ["total", "+", "packs", 3]],
        "draft": ["!6", "!9"],
    }
    records = [
        ("", "I add 2 and 4 to get 6."),
        ("", "I used 6 + 3 to get 9."),
        ("", "2 times 4 equals 8."),
    ]
    return Workshop(
        case,
        records[: len(labels)],
        labels,
        [set() for _ in labels],
        ["Find the number in two packs.", "Combine the packs and three singles."],
    )


class WorkbookTests(unittest.TestCase):
    def test_new_instance_propagates_through_actual_blanks(self):
        w = workshop([["0m"], ["1m"]])
        for k in (0, 1):
            w.receive()
            w.submit(Action("rebuild", k, (k, 0)))
        pages = w.handout()
        self.assertEqual(len(transfer_tasks(pages)[0]), 2)
        book = ExerciseBook(pages, literals={("packs", 1): 5})
        self.assertEqual(list(book.questions()), ["packs"])
        self.assertFalse(book.answer("packs", 10, operation="+"))
        self.assertTrue(book.answer("packs", 10, operation="*"))
        self.assertEqual(book.questions()["total"]["operands"], (10, 3))
        self.assertTrue(book.answer("total", 13, operation="+"))
        self.assertFalse(book.questions())

    def test_reopen_given_for_transfer_only(self):
        w = workshop([["0m"], ["1m"], ["0c"]])
        w.receive()
        w.submit(Action("work", 0))
        w.receive()
        w.submit(Action("rebuild", 1, (1, 0)))
        self.assertEqual(list(ExerciseBook(w.handout()).questions()), ["total"])
        w.receive()
        w.submit(Action("rebuild", 0, (0, 0)))
        self.assertEqual(list(ExerciseBook(w.handout()).questions()), ["packs"])
        self.assertIn(0, w.exposed)
        self.assertIn(("fade", 0), w.events)

    def test_question_requires_teacher_to_locate_evidence(self):
        w = workshop([["0m"], ["1m"], ["0c"]])
        w.receive()
        w.submit(Action("ask", 0))
        w.receive()
        w.submit(None)
        view = w.receive()
        self.assertEqual(view["ready"], (0,))
        self.assertEqual(w.attach({0: 0})[0], (1,))
        with self.assertRaises(RuntimeError):
            w.attach({0: 0})
        self.assertEqual(w.pages[0].kind, "elicited")

    def test_unsubstantiated_quote_uses_only_committed_fallback(self):
        w = workshop([["0m"]])
        w.receive()
        w.submit(Action("cite", 0, (1, 0)), otherwise=Action("work", 0))
        self.assertEqual(w.pages[0].kind, "worked")
        with self.assertRaises(RuntimeError):
            w.submit(Action("work", 1))

    def test_amount_without_reason_requires_the_relationship(self):
        w = workshop([["0v"]])
        w.receive()
        w.submit(Action("relate", 0, (0, 0)))
        book = ExerciseBook(w.handout())
        self.assertFalse(book.answer("packs", 8))
        self.assertTrue(book.answer("packs", 8, operation="*", operands=[2, 4]))

    def test_arithmetic_preserves_student_setup(self):
        w = workshop([["0a"]])
        w.receive()
        w.submit(Action("calculate", 0, (0, 0)))
        book = ExerciseBook(w.handout())
        self.assertEqual(book.questions()["packs"]["blanks"], ("result",))
        self.assertTrue(book.answer("packs", 8))


def kernel():
    # Synthetic transition tables for algebraic tests only.
    return kernels(
        {
            "solo": [{"post": [0, 1]}] * 2,
            "pair0": [{"post": [0, 1, 0, 1]}, {"post": [0, 1, 1, 1]}],
            "pair1": [{"post": [0, 0, 1, 1]}, {"post": [0, 1, 1, 1]}],
        }
    )


class PracticeTests(unittest.TestCase):
    def setUp(self):
        self.ex = Exercise(4, (0, 1), np.array([0.15, 0.5, 0.5, 0.85]))
        self.profile = np.array([[0.1, 0.5, 0.5, 0.9]])
        self.module = Module(
            (5, 9),
            np.array([0.0, 1.0, 0.0, 0.0]),
            (1,),
            ((self.ex,),),
            (9,),
            self.profile,
            self.profile,
            ((5, 9),),
        )

    def test_success_updates_both_from_same_prior(self):
        p = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        move = Move(self.ex, 2, kernel())
        np.testing.assert_allclose(move.advance(p, [1, 1]), [[0, 0, 0, 1]] * 2)
        np.testing.assert_allclose(move.advance(p, [0, 0]), p)
        np.testing.assert_allclose(move.advance(p), 0.5 * (p + move.advance(p, [1, 1])))

    def test_uninvolved_skill_is_untouched(self):
        move = Move(Exercise(4, (2, 0), self.ex.correct), 3, kernel())
        p = np.eye(8)[[3]]
        self.assertEqual(np.argmax(move.advance(p, [1])), 7)

    def test_closed_loop_and_sealed_grading(self):
        c = Classroom(self.module, kernel(), 42)
        self.assertEqual(c.observe()["goals"], ((5, 9),))
        with self.assertRaises(ValueError):
            c.assign(9)
        with self.assertRaises(RuntimeError):
            c.finish()
        c.assign(4)
        self.assertIsNone(c.observe())
        self.assertAlmostEqual(c.finish()["gain"], 0.2)
        with self.assertRaises(ValueError):
            c.assign(4)
        gain, joint, _, _ = teach(self.module, kernel(), 12, 42, "adaptive")
        np.testing.assert_allclose(gain, 0.2)
        np.testing.assert_allclose(joint, 1)
