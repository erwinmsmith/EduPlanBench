"""Fabricated examples only. No external records, secrets or model required."""

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from teaching_pilot.calculations import evaluate
from teaching_pilot.workshop_actor import (
    Receipts,
    choice,
    inspect_card,
    parse,
    replay,
    request,
)
from teaching_pilot.workshop_actor import (
    lesson as conduct,
)
from teaching_pilot.workshop_binding import adapt, bind_card, pattern
from teaching_pilot.workshop_followup import publish, score
from teaching_pilot.workshop_math import (
    expression,
    grounded,
    method,
    subtotal,
    transform,
)
from teaching_pilot.workshop_public import classroom, visible
from teaching_pilot.workshop_records import check, portable, timeline, worksheet
from teaching_pilot.workshop_study import attainable, decisions
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_tutorial_class import lesson

CARD = {
    "id": 0,
    "ask": "What remains in stock?",
    "move": "use",
    "check": "3+12",
    "next": "x-5",
    "value": "10",
}


def entry(t=1, i=0, **updates):
    return {"turn": t, "case": i, "card": {**CARD, **updates}}


class Teacher:
    def __init__(self):
        self.calls = []

    def query(self, role, batch):
        result = []
        for info in batch:
            self.calls.append((role, deepcopy(info)))
            result.append(
                (
                    request(role, info)[0],
                    CARD.copy() if role == "write" else {"pick": 0},
                )
            )
        return result


class Methods(unittest.TestCase):
    def test_program_equality_includes_order_and_direction(self):
        for a, b in (("x / .5", "2*x"), ("x-1-4", "x-(4+1)"), ("20/(x*2)", "10/x")):
            self.assertEqual(transform(expression(a)), transform(expression(b)))
        for a, b in (("x+5", "20-x"), ("x/2", "2/x"), ("x*2", "x+15")):
            self.assertNotEqual(transform(expression(a)), transform(expression(b)))
        self.assertNotEqual(method(expression("1-2")), method(expression("2-1")))

    def test_no_constant_shortcuts_or_injected_syntax(self):
        for s in (
            "x",
            "10",
            "15-5",
            "x*0+10",
            "0/x",
            "x+x",
            "x-x+10",
            "x/0",
            "x.__class__",
            "x*1e200",
            "x-5=10",
            "x**2",
            "2(x)",
            "x(1)",
            "x + (",
        ):
            with self.assertRaises((ValueError, ZeroDivisionError), msg=s):
                transform(expression(s))

    def test_no_unearned_constants(self):
        t = lesson([FIRST])
        self.assertFalse(
            grounded(expression("x+10-15"), expression("x-5"), t.lesson, 1)
        )
        self.assertTrue(grounded(expression("x/.5"), expression("2*x"), t.lesson, 1))

    def test_subtotals_must_be_witnessed_by_actual_operands(self):
        self.assertIsNone(subtotal(expression("20+20"), expression("60-15-25")))
        self.assertIsNone(subtotal(expression("15+25"), expression("15+25")))
        self.assertIsNone(subtotal(expression("25-15"), expression("60-15-25")))
        tree = subtotal(expression("15+25"), expression("60-15-25"))
        self.assertEqual(evaluate(tree, {0: 11}), 49)

    def test_rebinding_is_typed(self):
        a = {"next": "(20-x)/3"}
        new = expression(adapt(a, ["15", "2"]))
        self.assertEqual(evaluate(new, {0: 5}), 5)
        for params in (
            ["15"],
            ["1", "2", "3"],
            ["x", "3"],
            ["5+2", "2"],
            [-1, 3],
            [0, 3],
        ):
            with self.assertRaises(ValueError):
                adapt(a, params)
        self.assertTrue(portable(CARD, {**CARD, "next": "x-7", "value": "8"}))
        self.assertFalse(portable(CARD, {**CARD, "next": "25-x"}))

    def test_public_calculator_no_answer_key(self):
        work = visible(FIRST[1])
        self.assertEqual(inspect_card(CARD, work), "ready")
        self.assertNotEqual(inspect_card({**CARD, "next": "15-5"}, work), "ready")
        self.assertNotEqual(inspect_card({**CARD, "move": "rebuild"}, work), "ready")
        self.assertNotEqual(inspect_card({**CARD, "value": "9"}, work), "ready")
        self.assertEqual(
            inspect_card({**CARD, "next": "x+1", "value": "16"}, work), "ready"
        )
        t = lesson([FIRST])
        self.assertIsNone(check(t, timeline(t)[1], entry(next="x+1", value="16"))[0])


class Classwork(unittest.TestCase):
    def test_public_content_and_future_noninterference(self):
        a = lesson([FIRST, LAST])
        b = lesson([FIRST, ERROR])
        seen = []
        for topic in (a, b):
            worker = Teacher()
            conduct(classroom(topic, None), None, [], worker)
            seen.append(worker.calls)
        self.assertEqual(seen[0][:2], seen[1][:2])
        self.assertNotEqual(seen[0], seen[1])
        self.assertNotIn(a.solution, json.dumps(seen[0]))
        public = classroom(a, None)
        self.assertEqual(
            public, classroom(replace(a, solution="unpublished", lesson=b.lesson), None)
        )
        self.assertNotIn("roles", json.dumps(public))
        self.assertNotIn("probing", json.dumps(public))

    def test_no_borrowing_or_backdating(self):
        topic = lesson([FIRST, WAIT], [WAIT, WAIT])
        frames = timeline(topic)
        self.assertIsNotNone(check(topic, frames[2], entry())[0])
        self.assertIsNone(check(topic, frames[2], entry(i=1))[0])
        self.assertIsNone(check(topic, frames[1], entry(t=2))[0])
        self.assertIsNone(check(topic, frames[1], entry(t=0))[0])
        self.assertIsNone(check(topic, frames[1], entry(id=1))[0])

    def test_correct_input_and_inverse(self):
        topic = lesson([("What remains?", LAST[1])])
        self.assertIsNotNone(
            check(
                topic, timeline(topic)[1], entry(check="15-5", next="x+5", value="15")
            )[0]
        )

    def test_wrong_work_requires_accurate_repair(self):
        topic = lesson([ERROR, FIRST, WAIT])
        frames = timeline(topic)
        self.assertEqual(check(topic, frames[1], entry())[1], "diagnosis")
        corrected = entry(move="recalculate")
        self.assertIsNotNone(check(topic, frames[1], corrected)[0])
        self.assertIsNone(check(topic, frames[2], corrected)[0])
        self.assertIsNotNone(check(topic, frames[3], entry(t=2))[0])

    def test_no_disclosure_restatement_or_stale_citation(self):
        topic = lesson([FIRST, LAST])
        frames = timeline(topic)
        self.assertEqual(
            check(topic, frames[1], entry(ask="You have 10 pens. Right?"))[1],
            "disclosed_amount",
        )
        self.assertIsNone(check(topic, frames.get(2, []), entry())[0])
        self.assertFalse(timeline(lesson([FIRST], draft=LAST[1])).get(1))
        topic = lesson([FIRST, ("Check the amount.", "It is not 15.")])
        self.assertIsNone(check(topic, timeline(topic).get(2, []), entry())[0])

    def test_alternative_paths_and_role_errors(self):
        t = lesson([("What remains?", LAST[1])], extra=True)
        frames = timeline(t)
        self.assertEqual({o.target for o in frames[1]}, {0, 2})
        for next_step, value in [("x+5", "15"), ("x*2", "20")]:
            self.assertIsNotNone(
                check(t, frames[1], entry(check="15-5", next=next_step, value=value))[0]
            )
        self.assertIsNone(
            check(t, frames[1], entry(check="15-5", next="30-x", value="20"))[0]
        )

    def test_fixed_order_ceiling_can_tie_or_lose(self):
        turns = [{(0, 2)}, {(1, 1)}, {(0, 0)}]
        self.assertEqual(
            [attainable(turns, r) for r in ("free", "ordered", "revisit", "prepared")],
            [3, 1, 1, 2],
        )
        self.assertEqual(attainable([*turns[:2], {(1, 2)}], "prepared"), 3)
        self.assertEqual(attainable([turns[0], turns[0]], "free"), 1)

    def test_duplicate_actions_and_signed_history(self):
        t = lesson([FIRST, FIRST])
        record = conduct(classroom(t, None), None, [], Teacher())
        record["events"][1]["picked"] = 1
        library = []
        totals, why, _ = decisions(t, timeline(t), record, library)
        self.assertEqual(totals["accepted"], 1)
        self.assertEqual(why["duplicate"], 1)
        self.assertEqual(len(library), 2)
        self.assertIsNone(library[1][-1])

    def test_selected_program_cannot_be_overridden(self):
        item = {"work": {"id": 0}}
        answer = {
            "pick": 0,
            "check": "3+12",
            "value": "10",
            "move": "use",
            "parameters": [5],
        }
        self.assertIsNone(bind_card(item, {0: CARD}, {**answer, "next": "15-5"}))
        self.assertIsNone(bind_card(item, {1: CARD}, answer))
        self.assertEqual(bind_card(item, {0: CARD}, answer)["next"], "(x - 5)")

    def test_only_approved_earlier_work_reaches_the_new_library(self):
        first = lesson([FIRST])
        other = replace(lesson([FIRST], extra=True), unit="different")
        classes = [first, other]
        views = [classroom(first, other.question), classroom(other, None)]
        records = replay(views, Teacher())
        packs, private = publish(classes, views, records)
        self.assertFalse(packs[0]["examples"])
        self.assertEqual(len(packs[1]["examples"]), 1)
        self.assertNotIn("ask", packs[1]["examples"][0])
        ans = {
            "pick": 0,
            "check": "3+12",
            "value": "10",
            "move": "use",
            "parameters": [5],
        }
        commands = {
            "prepared": 0,
            "slots": [{"advance": {"answer": ans}, "reselect": {"answer": ans}}],
        }
        totals, _ = score(other, packs[1], private[1], commands)
        self.assertEqual(totals["shared"], 1)
        records[0]["events"][0]["writes"][0]["response"]["next"] = "x+5"
        self.assertFalse(publish(classes, views, records)[0][1]["examples"])

    def test_malformed_or_unverifiable_answers_fail_closed(self):
        self.assertEqual(parse('{"pick":0,"pick":1}'), {})
        self.assertEqual(parse('{"v":NaN}'), {})
        self.assertIsNone(choice({"pick": False}, [0]))
        self.assertIsNone(choice({"pick": 0, "extra": 1}, [0]))
        with TemporaryDirectory() as folder:
            f = Path(folder) / "r"
            with self.assertRaises(RuntimeError):
                Receipts(f).query("write", [{"problem": "changed"}])
            f.write_text(json.dumps({"model": "another", "key": "bad"}))
            with self.assertRaises(ValueError):
                Receipts(f)

    def test_rebinding_never_discloses_old_prose_or_values(self):
        ex = pattern(
            {
                "id": 3,
                "problem": "unused",
                "check": "7*7",
                "next": "(12-x)/9",
                "value": "5",
            }
        )
        self.assertEqual(
            ex, {"id": 3, "program": "((A - x) / B)", "parameter_order": ["A", "B"]}
        )

    def test_learner_form_excludes_unverified_prose_and_answer_key(self):
        t = lesson([FIRST])
        card = {**CARD, "ask": "unverified language"}
        form = worksheet(t, timeline(t)[1][0], card)
        self.assertNotIn("unverified", str(form))
        self.assertNotIn("value", form)
        self.assertNotIn(CARD["value"], str(form))
        self.assertEqual(form["application"], "x-5")
