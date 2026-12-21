"""Authored classrooms for the personal correction study."""

import json
import unittest
from dataclasses import replace

from teaching_pilot.calculations import compile_lesson
from teaching_pilot.casebook_room import Casebook
from teaching_pilot.casebook_text import (
    changed_quote,
    claims,
    inconsistent_ratio,
    rate_conflict,
    result_span,
    spoken,
)
from teaching_pilot.casebook_trace import provenance
from teaching_pilot.clinic_study import result
from test_solution_board import END, START, SUB, take

QUESTION = "The library had 12 novels, bought 3 and lent 5. How many novels remain on the shelf?"
REFERENCE = compile_lesson(QUESTION, "Stock 12+3=15.\nRemaining copies 15-5=10.\n10")
HYPOTHESIS = (
    "Talk me through your attempt.",
    "I think there are 8 novels left on the shelf.",
)
DRAFT = "I had 8 novels on the shelf.\n8"


def room(*records):
    return Casebook(REFERENCE, QUESTION, records, DRAFT)


def listen(b):
    b.advance(take(b, "listen", 0, None))


class PersonalCorrections(unittest.TestCase):
    def test_draft_is_not_a_personal_position(self):
        b = room([START, SUB])
        listen(b)
        self.assertFalse(any(x.basis == "proposal" for x in b.prompts.values()))
        self.assertFalse(any(m.method == "reconcile" for m in b.menu()))

    def test_unexplained_wrong_answer_opens_only_inquiry(self):
        b = room([HYPOTHESIS, START, SUB])
        self.assertEqual({m.method for m in b.menu()}, {"ask", "listen"})
        self.assertFalse(result(b, 0)["complete"])
        view = b.view(DRAFT, b.menu(), 3)
        self.assertNotIn(SUB[1], json.dumps(view))
        self.assertTrue(any(r.get("check_proposal") == 1 for r in view["choices"]))
        self.assertFalse(any(r.get("return_now") for r in view["choices"]))

    def test_later_work_makes_an_earlier_position_actionable(self):
        b = room([HYPOTHESIS, START, SUB])
        listen(b)
        listen(b)
        m = take(b, "reconcile", 0, 1)
        self.assertEqual([x.visit for x in m.examples], [1, 3])
        self.assertNotIn(m, b.menu(recent="personal"))
        self.assertIn("10", b.teach(m))
        before = provenance(b, m)
        self.assertFalse(before["immediate_return_latest"])
        self.assertFalse(before["bookmarked"])
        self.assertFalse(before["same_move_latest"])
        self.assertEqual(before["current_visit"], 3)
        b.advance(m)
        r = result(b, 0)
        self.assertEqual(r["endpoint"], "reconstruction")
        self.assertEqual((r["complete"], r["student"], r["assisted"]), (1, 0, 1))

    def test_a_specific_assignment_preserves_the_claim_even_without_private_history(
        self,
    ):
        b = room([HYPOTHESIS, START, SUB])
        b.advance(take(b, "ask", 0, 0))
        b.advance(take(b, "wait", -1, None))
        m = take(b, "reconcile", 0, 1, recent="personal")
        self.assertTrue(provenance(b, m)["bookmarked"])
        self.assertTrue(provenance(b, m)["immediate_return_latest"])
        b.advance(m)
        self.assertEqual(result(b, 0)["endpoint"], "reconstruction")

    def test_do_not_substitute_a_classmates_identical_calculation(self):
        b = room([HYPOTHESIS, SUB], [SUB])
        self.assertFalse(any(m.method == "reconcile" for m in b.menu()))
        b.advance(take(b, "present", 1, 0))
        listen(b)
        m = take(b, "reconcile", 0, 1)
        with self.assertRaises(ValueError):
            b.contributions(replace(m, examples=(m.examples[0], b.public[0])))
        b.advance(m)
        self.assertEqual([x.pupil for x in b.personal(0)], [0, 0])
        self.assertFalse(result(b, 1)["complete"])

    def test_same_visit_does_not_supply_later_diagnosis(self):
        both = (HYPOTHESIS[0], HYPOTHESIS[1] + " " + SUB[1])
        b = room([both])
        self.assertFalse(any(m.method == "reconcile" for m in b.menu()))

    def test_revision_replaces_the_old_position_and_assignment(self):
        b = room([HYPOTHESIS, END, SUB])
        b.advance(take(b, "ask", 0, 0))
        self.assertFalse(b.bookmarks)
        self.assertFalse(any(x.basis == "proposal" for x in b.prompts.values()))
        b.advance(None, [0])
        self.assertFalse(any(m.method == "reconcile" for m in b.menu()))

    def test_removed_input_invalidates_a_delivered_packet(self):
        b = room([HYPOTHESIS, SUB])
        listen(b)
        b.advance(take(b, "reconcile", 0, 1))
        b.erase(0, 0)
        b.advance(None, [])
        self.assertFalse(result(b, 0)["complete"])
        self.assertFalse(b.sources)
        self.assertFalse(any("via" in x.position for x in b.public))

    def test_explicit_spoken_operation_and_operands_are_required(self):
        [(i, _, expr, v)] = spoken("I divided 28 by 7 to get 4 touchdowns.")
        self.assertEqual((i, expr, v), (0, ("/", 28, 7), 4))
        for text in (
            "I divided 28 by 7 to get 5.",
            "4 touchdowns.",
            "Did I divide 28 by 7 to get 4?",
            "I divided 28 by 0 to get 4.",
        ):
            self.assertFalse(list(spoken(text)))
        self.assertTrue(rate_conflict("Cups per meal", "60 cups per day"))
        self.assertFalse(rate_conflict("Cups per day", "60 cups per day"))

    def test_do_not_turn_an_echo_or_bare_number_into_a_proposal(self):
        for prompt, reply in [
            ("Is 8 your answer?", HYPOTHESIS[1]),
            (HYPOTHESIS[0], "8."),
            (HYPOTHESIS[0], "I had 8 stamps."),
        ]:
            self.assertFalse(list(claims(QUESTION, REFERENCE, DRAFT, prompt, reply)))

    def test_a_different_wrong_conclusion_retires_the_old_assignment(self):
        changed = ("What do you mean?", "My answer is 9 novels on the shelf.")
        b = room([HYPOTHESIS, changed, SUB])
        b.advance(take(b, "ask", 0, 0))
        self.assertFalse(b.bookmarks)
        b.advance(None, [0])
        self.assertFalse(any(m.method == "reconcile" for m in b.menu()))

    def test_frequency_is_a_unit_and_passive_division_has_the_correct_visit(self):
        self.assertEqual(result_span("They eat 4 times a day."), 4)
        self.assertIsNone(result_span("I multiplied 4 times 2."))
        problem = "A car starts at 60 mph and halves its speed. What is its speed?"
        plan = compile_lesson(problem, "Speed (1/2)*60=30.\n30")
        turn = ("Tell me how.", "60 mph divided by 2 is 30 mph.")
        b = Casebook(plan, problem, [[START, turn]], "Speed 90.\n90")
        listen(b)
        (note,) = b.notes.values()
        self.assertEqual((note.visit, note.basis), (2, "math"))
        self.assertIs(type(note.visit), int)

    def test_repeated_template_changes_the_total_without_changing_the_subject(self):
        original = (
            "For the picnic, I spent $8 on juice and $7 on tea, for a total of $15."
        )
        revised = (
            "For the picnic, I spent $6 on juice and $7 on tea, for a total of $13."
        )
        self.assertTrue(changed_quote(original, "Let me check. " + revised))
        self.assertFalse(changed_quote(original, revised.replace("picnic", "party")))
        self.assertFalse(changed_quote(original, original))
        self.assertTrue(
            changed_quote(original[:-1] + " (rounded to dollars).", revised)
        )
        self.assertFalse(changed_quote(original, revised[:-1] + "?"))

    def test_ratio_warning_preserves_direction(self):
        text = "There are three times as many hats as coats. The number of hats is 12. How many hats and coats are there?"
        wrong = compile_lesson(text, "Coats 12*3=36.\nTotal 12+36=48.\n48")
        right = compile_lesson(text, "Coats 12/3=4.\nTotal 12+4=16.\n16")
        self.assertTrue(inconsistent_ratio(text, wrong))
        self.assertFalse(inconsistent_ratio(text, right))
        self.assertFalse(inconsistent_ratio(text.replace("hats is", "coats is"), wrong))
