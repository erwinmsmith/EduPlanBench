"""Synthetic teaching cases. No private data or network needed."""

import json
import tempfile
import unittest
from pathlib import Path

from construct_audit.signals import sha
from teaching_pilot.active_questions import (
    Ask,
    FollowUp,
    Prepare,
    Publish,
    Seminar,
    Topic,
    evidence,
    topics,
)
from teaching_pilot.branch_tutor import read_turns
from teaching_pilot.calculations import compile_lesson
from teaching_pilot.question_policy import continuation, samples, signals
from teaching_pilot.question_study import material
from teaching_pilot.repair_stream import Transcript

Q = "A store has 12 pens, receives 3 and sells 5. How many remain?"
A = "The shipment gives 12 + 3 = 15 pens.\nThe remainder is 15 - 5 = 10 pens.\n10"
D = "I need help."
LESSON = compile_lesson(Q, A)
FIRST = ("(probing) What is 12 + 3?", "12 + 3 = 15.")
LAST = ("(focus) What is 15 - 5?", "15 - 5 = 10.")
WAIT = ("(generic) Shall we keep going?", "Yes.")
ERROR = ("(probing) What is 12 + 3?", "12 + 3 = 16.")


def text(rows):
    return "|EOM|".join(f"Teacher: {q}|EOM|Student: {r}" for q, r in rows)


def topic(*sessions):
    cases = []
    for i, turns in enumerate(sessions):
        dialogue = text(turns)
        rec = Transcript(Q, "u", D, A, read_turns(dialogue), True, i)
        cases.append(evidence(rec, dialogue, LESSON))
    return Topic("u", Q, A, D, LESSON, True, tuple(cases), 0, len(cases))


class Questions(unittest.TestCase):
    def test_commit_before_answer(self):
        s = Seminar(topic([FIRST, LAST]))
        self.assertEqual(
            s.observe()["offers"], {0: {"prompt": "What is 12 + 3?", "left": 2}}
        )
        with self.assertRaises(ValueError):
            s.present(Publish(0, 1, 0))
        with self.assertRaises(ValueError):
            s.present(Prepare(0, 1, Publish(0, 1, 0)))
        self.assertEqual(s.time, 0)
        feedback = s.present(Ask(0, 0))
        self.assertEqual(feedback["exchanges"][0][1], FIRST[1])
        self.assertNotIn("probing", str(feedback))
        s.present(Ask(0, 1))
        self.assertEqual(s.score()["ready"], 2)
        self.assertEqual(s.score()["chained"], 1)
        self.assertEqual(s.score()["same_turn"], 1)
        with self.assertRaises(RuntimeError):
            s.present(None)

    def test_telling_and_leaks(self):
        for q in (
            "(telling) What is 12 + 3?",
            "(focus) Is 15 the result?",
            "(telling) This is easy.|EOM|Teacher: (probing) What is 12 + 3?",
        ):
            s = Seminar(topic([(q, FIRST[1])]))
            s.present(Ask(0, 0))
            self.assertEqual(s.score()["ready"], 0)
            self.assertEqual(s.score()["worked"], 1)

    def test_no_simultaneous_or_retroactive_credit(self):
        prompt = (
            " (probing) Can you show the calculations?",
            "12 + 3 = 15. 15 - 5 = 10.",
        )
        s = Seminar(topic([prompt, LAST]))
        s.present(Ask(0, 1, FollowUp(0, "15", "apply")))
        s.present(Ask(0, 1, FollowUp(0, "15", "apply")))
        self.assertEqual(s.score()["worked"], 2)
        self.assertEqual(s.score()["personal"], 0)
        self.assertEqual(s.score()["chained"], 0)
        self.assertEqual(s.score()["ready"], 1)

    def test_deferred_example_and_foreign_claim(self):
        s = Seminar(topic([FIRST, WAIT], [WAIT, LAST]))
        s.present(None)
        s.present(Ask(1, 1, FollowUp(0, "15", "apply")))
        self.assertEqual(s.score()["personal"], 0)
        self.assertEqual(s.score()["ready"], 1)
        s = Seminar(topic([FIRST, WAIT], [FIRST, WAIT]))
        s.present(None)
        with self.assertRaises(ValueError):
            s.present(Prepare(1, 2, Publish(0, 1, 0)))
        s.present(Prepare(1, 1, Publish(0, 1, 0)))
        self.assertEqual(s.score()["archived_from_other_case"], 1)
        self.assertEqual(s.score()["live_ready"], 0)
        self.assertEqual(s.worksheet()[0].begin().hint(), "What is 12 + 3?")

    def test_commit_to_own_prior_reasoning(self):
        s = Seminar(topic([ERROR, WAIT, LAST]))
        s.present(None)
        s.present(None)
        s.present(Ask(0, 1, FollowUp(0, "16", "correct")))
        score = s.score()
        self.assertEqual(
            (score["personal"], score["intervening"], score["consequence"]), (1, 1, 1)
        )
        lesson = s.worksheet()[1]
        page = lesson.begin()
        self.assertEqual(page.step, 0)
        self.assertNotIn("your_input", page.question())
        with self.assertRaises(ValueError):
            page.revisit()
        self.assertFalse(page.answer("", 15))
        self.assertFalse(page.answer("17-2", 15))
        self.assertFalse(page.answer("12+3", 16))
        self.assertTrue(page.answer("3+12", 15))
        self.assertEqual(page.question()["your_input"], "15")
        self.assertEqual(page.hint(), "What is 15 - 5?")
        self.assertTrue(page.answer("15-5", 10))
        self.assertEqual(page.status, "solved_with_hint")
        self.assertIsNone(page.question())
        replay = page.revisit()
        self.assertEqual(replay.question()["inputs"], ("16", "5"))
        self.assertFalse(replay.answer("15-5", 10))
        self.assertTrue(replay.answer("16-5", 11))
        self.assertIsNone(replay.question())
        self.assertEqual(page.status, "solved_with_hint")
        self.assertEqual(material(lesson)[-1]["comparison"]["value"], "11")

    def test_revisions_and_unobserved_comparisons(self):
        for value, expected in (("16", 1), ("17", 0), (None, 0)):
            s = Seminar(topic([ERROR, FIRST, LAST]))
            s.present(None)
            s.present(None)
            s.present(Ask(0, 1, FollowUp(0, "15", "apply", value)))
            self.assertEqual(s.score()["consequence"], expected)
            page = s.worksheet()[1].begin()
            self.assertEqual(page.question()["earlier_work"], "15")
            self.assertIn("15", page.explain())
            self.assertIn("10", page.explain())
            self.assertEqual(page.status, "explained")
            with self.assertRaises(ValueError):
                page.answer("15-5", 10)
        s = Seminar(topic([ERROR, FIRST, LAST]))
        s.present(None)
        s.present(None)
        s.present(Ask(0, 1, FollowUp(0, "16", "correct")))
        self.assertEqual(s.score()["personal"], 0)

    def test_old_input_in_the_recorded_prompt_is_not_the_new_given(self):
        s = Seminar(
            topic([ERROR, ("(focus) You said 16. What is the remainder?", LAST[1])])
        )
        s.present(None)
        s.present(Ask(0, 1, FollowUp(0, "16", "correct")))
        page = s.worksheet()[1].begin()
        self.assertTrue(page.answer("12+3", 15))
        self.assertIn("previous attempt", page.question()["hint_context"])
        self.assertEqual(page.question()["inputs"], ("15", "5"))
        self.assertIn("16", page.hint())
        self.assertFalse(page.answer("16-5", 11))

    def test_withdrawn_claim_cannot_be_used_as_the_present_diagnosis(self):
        s = Seminar(
            topic([ERROR, ("(generic) Shall we continue?", "16 was wrong."), LAST])
        )
        s.present(None)
        s.present(None)
        s.present(Ask(0, 1, FollowUp(0, "16", "correct")))
        self.assertEqual(s.score()["personal"], 0)
        self.assertEqual(s.score()["consequence"], 0)
        self.assertEqual(s.score()["ready"], 1)

    def test_wrong_move_retains_general_exercise(self):
        s = Seminar(topic([ERROR, LAST]))
        s.present(None)
        s.present(Ask(0, 1, FollowUp(0, "16", "apply")))
        self.assertEqual(s.score()["personal"], 0)
        self.assertEqual(s.score()["ready"], 1)
        self.assertEqual(s.worksheet()[1].begin().step, 1)

    def test_future_example_completes_earlier_question(self):
        s = Seminar(topic([ERROR, WAIT], [FIRST, WAIT]))
        s.present(Ask(0, 0))
        self.assertEqual(s.observe()["open"], (0,))
        self.assertEqual(s.worksheet(), {})
        s.present(Publish(1, 1, 0))
        self.assertEqual(s.score()["retrieved"], 1)
        self.assertEqual(s.score()["ready"], 1)

    def test_question_split_and_native_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, bank = Path(tmp) / "m", Path(tmp) / "b"
            row = {
                "question": Q,
                "ground_truth": A,
                "student_incorrect_solution": D,
                "conversation": text([FIRST, LAST]),
            }
            source.write_text((json.dumps(row) + "\n") * 2)
            item = {
                "unit": sha(Q.casefold()),
                "public": {"question": Q, "student_work": D},
            }
            bank.write_text(json.dumps(item))
            (held,) = topics(source, bank)
            self.assertTrue(held.bank)
            self.assertEqual(len(held.cases), 2)
            with self.assertRaises(ValueError):
                list(samples([held], "history"))
            item["public"]["student_work"] = "Changed"
            bank.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                topics(source, bank)

    def test_visibility_and_planning(self):
        x = signals(LESSON, 0, "shipment 12 3?", [], 1, "numbers")
        self.assertEqual(x, signals(LESSON, 0, "remainder 12 3!", [], 1, "numbers"))
        self.assertEqual(
            signals(LESSON, 0, "?", [ERROR, WAIT], 1, "current"),
            signals(LESSON, 0, "?", [WAIT], 1, "current"),
        )
        offers = ((1, (0,), 1.0, False), (0, (), 1.0, False))
        self.assertEqual(continuation(offers, frozenset(), 1), (0.0, 1.0))
        self.assertEqual(continuation(offers, frozenset(), 2), (1.0, 2.0))
        self.assertEqual(continuation(offers, frozenset(), 0), (0.0, 0.0))
