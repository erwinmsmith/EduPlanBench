"""Synthetic arithmetic, classroom and native-file examples. No corpus required."""

import csv
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from teaching_pilot.automatic_study import coverage, play, study, tasks
from teaching_pilot.calculations import (
    compile_lesson,
    equations,
    evaluate,
    expression,
    render,
)
from teaching_pilot.linked_practice import Card, LessonRoom
from teaching_pilot.repair_stream import Transcript, stream
from teaching_pilot.revision_pair import Pair

Q = "A class has 12 pens, receives 3 and gives away 5. How many remain?"
A = "12 + 3 = 15 pens.\n15 - 5 = 10 pens.\n10"
DRAFT = "12 - 3 = 9."
LESSON = compile_lesson(Q, A)


def example(*submissions, draft=DRAFT):
    return Transcript(
        Q, "demo", draft, A, tuple(("", s) for s in submissions), False, 0
    )


class Arithmetic(unittest.TestCase):
    def test_exact(self):
        (eq,) = equations("Cost: $1,200 x 12.5% = $150.")
        self.assertTrue(eq.accurate)
        self.assertEqual(evaluate(expression(render(eq.tree))), 150)
        self.assertEqual(evaluate(expression(".1+.2")), Fraction(3, 10))
        (eq,) = equations("2 packs × 4 pens = 7 pens")
        self.assertFalse(eq.accurate)
        for x in ("x + 5 = 9", "3 * x + 2 = 5", "2 / 0 = 4", "2 + 2 = 4 / 2"):
            self.assertEqual(list(equations(x)), [])

    def test_link_only_unambiguous(self):
        self.assertEqual(LESSON.run(), (15, 10))
        self.assertEqual(LESSON.parents, ((), (0,)))
        for q, a in [
            (Q + " Another 15 pens are elsewhere.", A),
            (Q, "8 + 7 = 15\n" + A),
            (Q, A[:-2] + "11"),
            (Q, "12+3=15\n15+15=30\n30"),
        ]:
            self.assertFalse(compile_lesson(q, a).linked)

    def test_error_transfer(self):
        r = example("9 - 5 = 4.", "12 + 3 = 16.", "12 + 3 = 15.", "15 - 5 = 10.")
        a, b, c, d, e = [row[0] for row in stream(r, LESSON)]
        self.assertEqual(
            [x.kind for x in (a, b, c, d, e)],
            ["rebuild", "carry", "recompute", "reuse", "reuse"],
        )
        self.assertEqual(b.carried, ((0, (0, 0)),))
        self.assertFalse(e.carried)
        self.assertTrue(coverage(r, LESSON)["cross_turn"])
        self.assertFalse(
            coverage(example("9 - 5 = 4.", draft=""), LESSON)["cross_turn"]
        )


class Classroom(unittest.TestCase):
    def test_answer_and_revisit(self):
        room = play(example("9 - 5 = 4."), LESSON, "history")
        self.assertEqual(room.dialogue[0][2]["kind"], "substitute")
        self.assertTrue(room.score()["changed_final"])
        w = room.worksheet()
        self.assertEqual(set(w.questions()), {0})
        self.assertIsNone(w.questions()[0]["expression"])
        with self.assertRaises(ValueError):
            w.answer(1, 10)
        with self.assertRaises(ValueError):
            w.revisit(0)
        self.assertFalse(w.answer(0, 15, setup="12 - 3"))
        self.assertTrue(w.answer(0, 15, setup="3+12"))
        self.assertEqual(w.questions()[1]["inputs"], ("15", "5"))
        self.assertTrue(w.answer(1, 10))
        trace = w.revisit(0)
        self.assertEqual(trace.questions()[1]["inputs"], ("9", "5"))
        self.assertTrue(trace.answer(1, 4))
        self.assertEqual(w.answers[1], 10)
        self.assertFalse(w.questions())
        variant = room.worksheet(inputs={(0, 0): 3, (0, 1): 14})
        self.assertTrue(variant.answer(0, 17, setup="3+14"))
        self.assertTrue(variant.answer(1, 12))

    def test_teacher_visibility_and_suspension(self):
        r = example("I tried.", "What next?", "12 + 3 = 14.", "I am stuck.")
        room = LessonRoom(r, LESSON)
        self.assertNotIn("14", str(room.receive()))
        with self.assertRaises(RuntimeError):
            room.receive()
        room.teach(Card(0, "rebuild", (0, 0)))
        room.receive()
        room.teach(Card(1, "apply", parent=0))
        self.assertTrue(room.worksheet().questions())
        self.assertEqual(room.receive()["submission"], "12 + 3 = 14.")
        self.assertFalse(room.worksheet().questions())
        room.teach(Card(0, "recompute", (3, 0)))
        self.assertTrue(room.worksheet().questions())
        room.receive()
        room.teach(Card(0, "show"))
        self.assertFalse(room.score()["chain"])
        self.assertFalse(room.worksheet().questions())

    def test_no_preemptive_pair(self):
        r = example("Hold on.", "9 - 5 = 4.")
        room = LessonRoom(r, LESSON)
        pair = Pair(Card(0, "rebuild", (0, 0)), Card(1, "carry", (2, 0)))
        room.receive()
        self.assertIsInstance(room.teach(pair), str)
        self.assertFalse(room.pages)
        room.receive()
        self.assertEqual(room.teach(pair)["direction"], "forward")
        self.assertEqual(room.score()["invalid"], 1)
        self.assertFalse(room.score()["later_pair"])

    def test_revision(self):
        r = example("12 + 3 = 14.", "12 + 3 = 15.", draft="Let me try.")
        room = play(r, LESSON, "history")
        self.assertEqual(room.dialogue[-1][2]["kind"], "calculation")
        self.assertTrue(room.score()["later_pair"])
        self.assertFalse(room.score()["changed_final"])

    def test_private_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = {
                "question": Q,
                "ground_truth": A,
                "student_incorrect_solution": DRAFT,
                "conversation": "Teacher: Please continue.|EOM|Student: 9 - 5 = 4.",
            }
            src = root / "source.jsonl"
            src.write_text(
                json.dumps(rec) + "\n" + json.dumps({**rec, "conversation": ""}) + "\n"
            )
            study(src, None, root, export=True)
            with (root / "T2_automatic.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["status"] for r in rows], ["anchored", "no_dialogue"])
            self.assertEqual(rows[1]["history_chain"], "")
            ((header, room),) = tasks(root)
            self.assertNotIn("9 - 5", str(header))
            self.assertEqual(header["steps"][1]["parents"], [1])
            self.assertEqual(room.receive()["submission"], "9 - 5 = 4.")
            room.teach(None)
            self.assertIsNone(room.receive())
            study(src, None, root / "batch", build_only=True)
            with (root / "batch" / "T2_automatic.csv").open() as f:
                self.assertNotIn("history_chain", next(csv.DictReader(f)))
            self.assertEqual(next(tasks(root / "batch"))[0], header)


if __name__ == "__main__":
    unittest.main()
