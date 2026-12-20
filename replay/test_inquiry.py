"""Small invented cases for prospective diagnosis and use of subsequent work."""

import unittest
from collections import Counter
from fractions import Fraction

from teaching_pilot.calculations import Slot, compile_lesson, evaluate
from teaching_pilot.inquiry import Inquiry
from teaching_pilot.inquiry_plan import fit_followup, question_parts
from teaching_pilot.inquiry_study import materials, opportunities
from teaching_pilot.inquiry_work import exercise, isolate, role_pair
from teaching_pilot.reasoning_class import Workshop
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_tutorial_class import lesson


def turn(room, k, t, move="interpret", i=0):
    v = room.observe()
    assert all(r == "" for _, r in v["batch"].values())
    room.commit(k)
    return room.teach(None if k is None else Workshop(k, ((i, (t, 0, move)),)))


class InquiryTests(unittest.TestCase):
    def test_future_is_private_and_focus_irrevocable(self):
        q = FIRST[0]
        a = Inquiry(lesson([FIRST, LAST]))
        b = Inquiry(lesson([(q, LAST[1]), WAIT]))
        self.assertEqual(a.observe(), b.observe())
        self.assertNotEqual(a.commit(0), b.commit(0))
        with self.assertRaises(ValueError):
            a.teach(Workshop(1, ((0, (1, 0, "interpret")),)))
        with self.assertRaises(RuntimeError):
            a.commit(1)
        with self.assertRaises(ValueError):
            a.teach(Workshop(0, ((0, (2, 0, "interpret")),)))
        a.teach(None)
        with self.assertRaises(RuntimeError):
            a.teach(None)

    def test_draft_cannot_open_or_close_a_link(self):
        room = Inquiry(lesson([LAST], draft=FIRST[1]))
        room.observe()
        room.commit(0)
        with self.assertRaises(ValueError):
            room.teach(Workshop(0, ((0, (0, 0, "interpret")),)))
        room.teach(None)
        self.assertEqual(room.score()["links"], 0)
        self.assertEqual(opportunities(room)["link_opportunities"], 0)

    def test_historical_work_can_return_but_not_open(self):
        room = Inquiry(lesson([FIRST, WAIT, LAST, WAIT]))
        turn(room, None, 1)
        self.assertFalse(turn(room, 0, 1))
        turn(room, 1, 3)
        self.assertFalse(turn(room, 0, 1))
        self.assertFalse(room.connected)
        room = Inquiry(lesson([FIRST, LAST, WAIT]))
        turn(room, 0, 1)
        turn(room, None, 2)
        self.assertEqual(turn(room, 1, 2), (0,))
        self.assertEqual(room.score()["earlier"], 1)
        self.assertEqual(room.score()["links"], 1)
        self.assertNotIn((0, 1), room.pages)

    def test_revision_is_reused_at_the_right_time(self):
        room = Inquiry(lesson([ERROR, FIRST, LAST]))
        turn(room, 0, 1, "audit")
        turn(room, None, 2)
        turn(room, 1, 3)
        self.assertEqual(room.revision(0, 0)["change"], "arithmetic")
        self.assertEqual(room.review(0, 0, 1)["updated"]["turn"], 2)
        score, items = materials(room)
        self.assertEqual(score["revisions"], 1)
        self.assertEqual(score["updated"], 1)
        self.assertEqual(len(items["links"]), 1)
        self.assertEqual(score["alternate"], 1)
        self.assertTrue(room.alternate(0, 0, 1).answer("16-5", 11))
        self.assertTrue(room.revision_book(0, 0).answer(0, 15, setup="12+3"))

    def test_later_updates_do_not_rewrite_an_earlier_application(self):
        room = Inquiry(lesson([FIRST, LAST, ERROR]))
        turn(room, 0, 1)
        turn(room, 1, 2)
        before = room.review(0, 0, 1)
        turn(room, None, 3)
        self.assertEqual(before, room.review(0, 0, 1))
        self.assertIsNone(room.alternate(0, 0, 1))
        self.assertEqual(room.score()["revisions"], 1)

    def test_no_peer_borrowing_or_paraphrase_as_revision(self):
        room = Inquiry(lesson([FIRST, ("Good", "3+12 = 15.")], [WAIT, LAST]))
        turn(room, 0, 1)
        turn(room, 1, 2, i=1)
        self.assertFalse(room.connected)
        self.assertFalse(room.revisions)

    def test_the_activity_needs_the_cited_resource(self):
        room = Inquiry(lesson([ERROR, LAST]))
        self.assertFalse(turn(room, 0, 1))
        turn(room, 1, 2)
        self.assertFalse(room.connected)

    def test_role_requests_preserve_words_and_require_opposite_setups(self):
        room = Inquiry(lesson([LAST, FIRST]))
        turn(room, 1, 1)
        turn(room, 0, 2)
        q = role_pair(room, 0, 0, 1)
        self.assertEqual(len(q), 4)
        self.assertTrue(
            all(
                Counter(x.instruction.split()) == Counter(q[0].instruction.split())
                for x in q
            )
        )
        self.assertTrue(q[0].submit(1, 0, "10+5", 15))
        self.assertFalse(q[0].submit(1, 0, "", 15))
        self.assertFalse(q[2].submit(1, 0, "10+5", 15))
        self.assertTrue(q[2].submit(0, 1, "15-5", 10))
        self.assertNotIn("target", q[0].public())
        self.assertEqual(materials(room)[0]["inverse"], 1)

    def test_reverse_division_and_subtraction(self):
        for expression, result in [
            ("60 / 12", 5),
            ("17 - 12", 5),
            ("12 / 3", 4),
            ("12 * 2", 24),
            ("3 * (12 - 2)", 30),
        ]:
            c = compile_lesson(
                "4 and 3", f"4 * 3 = 12\n{expression} = {result}\n{result}"
            )
            q = exercise(c, 0, 1, 1)
            self.assertEqual(q.verify()["value"], "12")
        x = Slot(0)
        zero = Fraction(0)
        self.assertIsNone(isolate(("*", zero, x), x, zero))
        self.assertIsNone(isolate(("/", zero, x), x, zero))
        self.assertIsNone(isolate(("+", x, x), x, Fraction(10)))
        self.assertEqual(evaluate(isolate(("-", Fraction(7), x), x, Fraction(2))), 5)

    def test_general_question_scope_and_disjoint_fit(self):
        ask, given = question_parts("If the unit cost is known, what amount is left?")
        self.assertIn("left", ask)
        self.assertIn("cost", given)
        ask, given = question_parts(
            "How long will the trip take if the speed is unchanged?"
        )
        self.assertIn("long", ask)
        self.assertIn("speed", given)
        with self.assertRaises(ValueError):
            fit_followup([lesson([FIRST])])

    def test_native_probe_separates_the_question_and_the_hidden_reply(self):
        from teaching_pilot.inquiry_questions import probes, readers

        scripted = lesson([FIRST, LAST])
        other = lesson([(FIRST[0], LAST[1]), WAIT])
        _, pre, target = next(probes(scripted))
        _, alternate, different = next(probes(other))
        self.assertEqual(pre, alternate)
        self.assertNotEqual(target, different)
        stream = list(probes(scripted))
        self.assertEqual(stream[1][1].previous, (pre.question, FIRST[1]))
        with self.assertRaises(ValueError):
            readers([scripted])

    def test_probe_predictions_do_not_depend_on_the_pair(self):
        import numpy as np

        from teaching_pilot.inquiry_questions import evaluate
        from teaching_pilot.inquiry_roles import MODES

        class SameStep:
            calls = 0

            def predict_proba(self, rows):
                self.calls += 1
                return np.array([[0.0, 1.0], [1.0, 0.0]])

        topic = lesson([FIRST, WAIT], [WAIT, LAST])
        models = {m: SameStep() for m in MODES}
        stats, _ = evaluate(topic, models)
        self.assertEqual(stats["pairs"], 1)
        self.assertEqual(stats["edges"], 1)
        for m, reader in models.items():
            self.assertEqual(reader.calls, 2)
            self.assertEqual(stats[m + "_aligned"], 1)
            self.assertEqual(stats[m + "_both"], 0)

    def test_binding_on_all_four_directions_and_word_orders(self):
        import numpy as np

        from teaching_pilot.inquiry_roles import author, build, fit

        class Reader:
            def predict_proba(self, rows):
                return np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

        topic = lesson([FIRST, LAST])
        [(i, times, group)] = list(build(topic))
        self.assertEqual((i, times, len(group)), (0, (1, 2), 4))
        for task in group:
            response = author(
                topic.lesson, task.public(), times, 2, "numbers", Reader()
            )
            self.assertTrue(task.submit(*response))
        with self.assertRaises(ValueError):
            fit([topic])

    def test_transfer_rebinds_operands_and_keeps_direction(self):
        from teaching_pilot.inquiry_transfer import apply

        def problem(expr, n):
            return compile_lesson("4 and 3", f"4 * 3 = 12\n{expr} = {n}\n{n}")

        older = problem("12 + 5", 17)
        newer = problem("8 + 12", 20)
        for first, expected in [(0, "20"), (1, "12")]:
            source = exercise(older, 0, 1, first)
            target = exercise(newer, 0, 1, first)
            result = apply(source, target)
            self.assertEqual(result["value"], expected)
            self.assertTrue(target.answer(result["setup"], result["value"]))
            with self.assertRaises(ValueError):
                apply(source, exercise(newer, 0, 1, 1 - first))
        with self.assertRaises(ValueError):
            apply(
                exercise(problem("12 - 4", 8), 0, 1, 0),
                exercise(problem("16 - 12", 4), 0, 1, 0),
            )

    def test_transfer_needs_evidence_before_this_prompt_for_this_case(self):
        from teaching_pilot.inquiry_transfer import pages, propose

        room = Inquiry(lesson([FIRST, LAST]))
        turn(room, 0, 1)
        turn(room, 1, 2)
        _, record = materials(room)
        opened = pages(record["actions"])

        def options(i, t):
            return propose({(0, 1): True}, opened, i, t, {1: 1})

        self.assertEqual(options(0, 1), ((0, 1), None))
        self.assertEqual(options(0, 2), ((0, 1), (0, 1)))
        self.assertEqual(options(1, 2), ((0, 1), None))
        self.assertEqual(opportunities(room)["productive"], 2)

    def test_transfer_excludes_the_same_problem_and_structure(self):
        from collections import defaultdict
        from dataclasses import replace

        from teaching_pilot.inquiry_transfer import catalog, publish

        topic = lesson([FIRST, LAST])
        room = Inquiry(topic)
        turn(room, 0, 1)
        turn(room, 1, 2)
        library = defaultdict(list)
        _, record = materials(room)
        publish(topic, record, library)
        self.assertFalse(catalog(replace(topic, unit="another"), library))
        extended = lesson([FIRST, LAST], extra=True)
        self.assertFalse(catalog(extended, library))
        self.assertEqual(set(catalog(replace(extended, unit="new"), library)), {(0, 1)})
