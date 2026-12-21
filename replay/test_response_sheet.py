"""Synthetic tutoring sessions. No network, original transcripts or API receipts."""

import unittest
from copy import deepcopy
from dataclasses import replace

from teaching_pilot.board_plan import compile_plan
from teaching_pilot.response_actor import Pupil, teach
from teaching_pilot.response_sheet import equivalent, match_role
from teaching_pilot.response_study import mark, summarize
from teaching_pilot.workshop_math import expression
from teaching_pilot.workshop_public import classroom
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_board import plan
from test_tutorial_class import lesson

ANSWER = ("Both stores?", "10 * 2 = 20.")
SPOKEN = ("What is 12 + 3?", "I have 15 pens.")


def example(turns):
    t = lesson(turns, extra=True)
    p = compile_plan(plan("12+3", "s1-5", "s2*2"))
    return t, p, Pupil(classroom(t, None), p, 0)


def select(pupil, k, *, linked=False, revise=False):
    return next(
        page
        for page in pupil.book.menu()
        if page.target == k
        and bool(page.inputs) == linked
        and bool(page.revises) == revise
    )


class Fake:
    def __init__(self, choices):
        self.calls = []
        self.choices = iter(choices)

    def query(self, role, messages):
        assert role == "response_sheet"
        self.calls.append(deepcopy(messages[0]))
        return [("fake", {"pick": next(self.choices)})]


class Sheets(unittest.TestCase):
    def test_only_the_assigned_spoken_return_supplies_a_worked_input(self):
        t, p, a = example([SPOKEN, WAIT, LAST])
        _, _, b = example([SPOKEN, WAIT, LAST])
        a.visit(select(a, 0))
        b.visit(None)
        self.assertEqual(a.history[0]["dialogue"], b.history[0]["dialogue"])
        self.assertTrue(select(a, 1, linked=True).inputs)
        self.assertFalse(any(x.inputs for x in b.book.menu()))
        self.assertFalse(any(x.inputs for x in a.book.menu(handoff=False)))
        a.visit(None)
        self.assertFalse(any(x.inputs for x in a.book.menu(recent=True)))
        a.visit(select(a, 1, linked=True))
        notes = mark(t, 0, p, a.actions)
        self.assertEqual(notes[0]["response"]["basis"], "question")
        self.assertEqual(notes[2]["prior_pages"], [1])
        self.assertEqual(notes[2]["status"], "complete")

    def test_independent_work_and_direct_method_stay_legal(self):
        for linked in (False, True):
            t, p, a = example([FIRST, LAST])
            a.visit(None)
            a.visit(select(a, 1, linked=linked))
            row = mark(t, 0, p, a.actions)
            self.assertEqual(row[1]["status"], "complete")
            self.assertEqual(row[1]["prior_pages"], [])
        self.assertTrue(equivalent(expression("3*(3/1)"), expression("3*3")))
        self.assertFalse(equivalent(expression("11+4"), expression("12+3")))

    def test_new_work_shortens_the_same_question_twice(self):
        t, p, a = example([FIRST, LAST, ANSWER])
        a.visit(select(a, 2))
        r = select(a, 2, linked=True, revise=True)
        self.assertEqual(r.revises, 1)
        self.assertFalse(any(x.target == 2 for x in a.book.menu(revise=False)))
        a.visit(r)
        r2 = select(a, 2, linked=True, revise=True)
        self.assertEqual(r2.revises, 1)
        self.assertIn("[2]", r2.prompt(p))
        self.assertNotIn("20", r2.prompt(p))
        a.visit(r2)
        scores = mark(t, 0, p, a.actions)
        self.assertEqual(
            [s["status"] for s in scores], ["complete", "reduced", "reduced"]
        )
        self.assertTrue(scores[0]["final"])
        self.assertEqual(scores[0]["updated"], [2, 3])
        self.assertEqual(scores[0]["response"]["turn"], 3)
        self.assertEqual(list(a.book.answers), [2])

    def test_real_earlier_response_enables_a_revision(self):
        t, p, a = example([WAIT, FIRST, LAST, ANSWER])
        a.visit(select(a, 2))
        self.assertFalse(any(x.revises for x in a.book.menu()))
        a.visit(select(a, 0))
        a.visit(select(a, 1, linked=True))
        a.visit(select(a, 2, linked=True, revise=True))
        scores = mark(t, 0, p, a.actions)
        self.assertEqual(scores[0]["followup_sources"], [3])
        self.assertEqual(scores[2]["prior_pages"], [2])
        self.assertEqual(scores[3]["status"], "reduced")

    def test_repair_is_not_assumed_successful(self):
        t, p, a = example([ERROR, WAIT, FIRST])
        a.visit(select(a, 0))
        retry = select(a, 0)
        self.assertEqual(retry.correction.value, 16)
        a.visit(retry)
        self.assertEqual(mark(t, 0, p, a.actions)[1]["status"], "unanswered")
        a.visit(None)
        notes = mark(t, 0, p, a.actions)
        self.assertEqual(notes[0]["status"], "revise")
        self.assertEqual(notes[1]["status"], "complete")
        self.assertEqual(notes[1]["response"]["turn"], 3)

    def test_withdrawn_input_reopens_the_question(self):
        t, p, a = example([FIRST, ("Sure?", "Not 15."), WAIT])
        a.visit(select(a, 0))
        a.visit(select(a, 1, linked=True))
        self.assertEqual(
            [s["status"] for s in mark(t, 0, p, a.actions)], ["withdrawn", "withdrawn"]
        )
        self.assertFalse(a.book.answers or a.book.pending)
        self.assertTrue(select(a, 1))
        self.assertFalse(any(x.inputs for x in a.book.menu()))

    def test_prior_question_cannot_be_invented(self):
        t, p, a = example([FIRST, LAST])
        a.visit(select(a, 1))
        r = select(a, 1, linked=True, revise=True)
        with self.assertRaises(ValueError):
            mark(t, 0, p, [r])
        with self.assertRaises(ValueError):
            a.book.post(replace(r, revises=2))
        with self.assertRaises(ValueError):
            mark(t, 0, p, [*a.actions, replace(r, formula=expression("12-2"))])

    def test_responding_with_a_downstream_method_differs_from_an_echo(self):
        t, p, a = example([("What did you sell?", "15 - 5 = 10.")])
        a.visit(select(a, 0))
        self.assertEqual(mark(t, 0, p, a.actions)[0]["response"]["basis"], "operand")
        t, p, a = example([("Notice 12 + 3 = 15. What do you get?", FIRST[1])])
        a.visit(select(a, 0))
        self.assertEqual(mark(t, 0, p, a.actions)[0]["status"], "shown")

    def test_ambiguous_role_and_coincidental_result(self):
        t, _, _ = example([FIRST])
        for eq in ["13+2", "1+14"]:
            self.assertIsNone(match_role(compile_plan(plan(eq)), 0, t.lesson))
        t, p, a = example([("Continue?", "There are 15 campers.")])
        a.visit(select(a, 0))
        self.assertEqual(mark(t, 0, p, a.actions)[0]["status"], "unanswered")

    def test_background_work_stops_for_a_question_or_unrelated_calculation(self):
        for reply in ["Can you help?", "6 * 9 = 54."]:
            _, _, a = example(
                [("Please think.", "Let me check."), ("Ready?", reply), FIRST]
            )
            _, _, b = example([FIRST, LAST, ANSWER])
            api = Fake([0, 3])
            log = teach([a, b], 2, "flash", api)
            self.assertEqual([len(e["returns"]) for e in log], [1, 2])
            self.assertFalse(a.working)
            self.assertEqual(a.book.turn, 2)
            self.assertEqual(b.book.turn, 1)
            self.assertNotIn("12 + 3", str(api.calls))
            self.assertNotIn("assessment", str(api.calls))
            self.assertNotIn("grade", str(api.calls))
            self.assertNotIn("answer", api.calls[0]["queue"][0])

    def test_future_answers_do_not_change_the_prompt_or_choice(self):
        calls = []
        for answer in ("12+3=15.", "I need help."):
            _, _, a = example([("Check the sum.", answer), WAIT])
            api = Fake([0])
            teach([a], 1, "flash", api)
            calls.append(api.calls)
        self.assertEqual(calls[0], calls[1])

    def test_counts_keep_revisions_and_subsequent_returns_separate(self):
        t, p, a = example([FIRST, LAST, ANSWER])
        api = Fake([2, 0, 0])
        log = teach([a], 3, "flash", api)
        for e, note in zip(log, mark(t, 0, p, a.actions), strict=True):
            e["assessment"] = note
        stats = summarize(log)
        self.assertEqual(
            stats["complete"], sum(x["assessment"]["status"] == "complete" for x in log)
        )
        self.assertLessEqual(stats["complete"], stats["issued"])
