"""Small authored examples. No archived conversations or paid calls."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from teaching_pilot.board_plan import compile_plan
from teaching_pilot.solution_board import Board, Move, closure, requires, worksheet
from teaching_pilot.solution_plan import publishable
from teaching_pilot.solution_session import (
    personal_score,
    play,
    score,
    translate,
    visible,
)
from teaching_pilot.solution_study import reference
from teaching_pilot.solution_worker import Sessions
from teaching_pilot.workshop_math import expression
from test_board import plan
from test_tutorial_class import lesson

START = ("Explain your reasoning.", "Let me think.")
SUB = ("How many pens?", "12 + 3 = 15.")
END = ("How many remain?", "15 - 5 = 10.")
MISTAKE = ("How many pens?", "12 + 3 = 16.")
PROBLEM = "A store has 12 pens and buys 3, then sells 5. How many remain?"


def room(*seq):
    return Board(compile_plan(plan("12+3", "s1-5")), PROBLEM, seq)


def take(board, method, pupil, step, **options):
    return next(
        m
        for m in board.menu(**options)
        if (m.method, m.pupil, m.target) == (method, pupil, step)
    )


class ClassBoard(unittest.TestCase):
    def test_one_shared_proof_cannot_supply_another_endpoint(self):
        b = room([SUB], [END], [END])
        b.advance(take(b, "present", 1, 1))
        self.assertFalse(score(b)["complete"])
        b.advance(take(b, "present", 0, 0))
        self.assertEqual(
            [personal_score(b, k)["complete"] for k in range(3)], [0, 1, 0]
        )
        b.advance(take(b, "present", 2, 1))
        self.assertEqual(score(b)["complete"], 2)
        self.assertEqual(score(b)["mixed"], 2)
        self.assertEqual(score(b)["multistage"], 2)

    def test_chalkboard_or_direct_method(self):
        b = room([SUB], [START, END])
        methods = [
            m for m in b.menu() if m.method == "ask" and m.target == 1 and m.pupil == 1
        ]
        self.assertEqual(len(methods), 2)
        self.assertFalse(
            any(
                m.examples
                for m in b.menu(share=False)
                if m.method == "ask" and m.pupil == 1
            )
        )
        assisted = next(m for m in methods if m.examples)
        self.assertIn("learner 1", worksheet(b.plan, assisted))
        b.advance(assisted)
        self.assertEqual(score(b)["complete"], 1)
        self.assertEqual(score(b)["independent"], 1)
        self.assertEqual(score(b)["elicited"], 1)

    def test_same_value_cannot_substitute_for_the_right_calculation(self):
        b = room([START])
        self.assertEqual(requires(b.plan, 1, expression("(3+12)-5")), ())
        self.assertEqual(requires(b.plan, 1, expression("15-5")), (0,))
        self.assertIsNone(requires(b.plan, 1, expression("20-10")))
        self.assertIsNone(requires(b.plan, 1, expression("12-2")))
        self.assertEqual(requires(b.plan, 1, expression("12-(5-3)")), ())

    def test_teacher_explanation_is_never_marked_as_a_pupil_derivation(self):
        b = room([END])
        self.assertFalse(any(m.method == "explain" for m in b.menu(explain=False)))
        b.advance(take(b, "explain", 0, 0))
        b.advance(take(b, "present", 0, 1))
        self.assertEqual(score(b)["assisted"], 1)
        self.assertEqual(score(b)["independent"], 0)
        self.assertEqual(score(b)["student"], 1)

    def test_errors_need_a_teacher_move(self):
        b = room([MISTAKE], [END])
        self.assertNotIn(0, closure(b.public))
        m = take(b, "explain", 0, 0)
        self.assertIn("Correct", worksheet(b.plan, m))
        self.assertIn("15", worksheet(b.plan, m))
        b.advance(m)
        b.advance(take(b, "present", 1, 1))
        self.assertEqual(score(b)["repair"], 1)
        self.assertEqual(score(b)["assisted"], 1)

    def test_no_help_means_the_student_who_asked_waits(self):
        a = room([("Try it.", "Could you help?"), SUB], [START, END])
        b = deepcopy(a.history)
        self.assertEqual(a.advance(Move("wait", -1)), (1,))
        self.assertEqual(b[0], a.history[0])
        self.assertEqual(a.visits, [1, 2])
        a.advance(take(a, "ask", 0, 0))
        self.assertEqual(a.visits, [2, 2])
        self.assertIn(0, closure(a.public))

    def test_last_personal_reply_is_not_the_latest_round(self):
        b = room([SUB], [START, START])
        b.advance(Move("wait", -1))
        self.assertTrue(any(m.method == "present" for m in b.menu(recent="personal")))
        self.assertFalse(any(m.method == "present" for m in b.menu(recent=True)))
        c = room([SUB, START], [START, END])
        c.advance(Move("wait", -1))
        self.assertTrue(any(m.method == "present" and m.target == 0 for m in c.menu()))
        self.assertFalse(
            any(
                m.method == "present" and m.target == 0
                for m in c.menu(recent="personal")
            )
        )
        info = visible(c, "", c.menu(recent="personal"), 1, "personal")
        self.assertEqual(len(info["group"][0]["history"]), 1)
        self.assertFalse(any(n["learner"] == 1 for n in info["notes"]))

    def test_retracted_method_reopens_dependent_work(self):
        b = room([SUB, START, ("Really?", "Not 15.")], [END])
        b.advance(take(b, "present", 0, 0))
        b.advance(take(b, "present", 1, 1))
        self.assertEqual(score(b)["complete"], 0)
        self.assertNotIn(0, closure(b.public))

    def test_no_posting_of_invented_source(self):
        teacher = room([SUB])
        judge = room([START])
        use = take(teacher, "present", 0, 0)
        self.assertEqual(translate(use, teacher, judge), (None, "source"))
        with self.assertRaises(ValueError):
            judge.advance(use)

    def test_only_opened_exchanges_enter_the_request(self):
        seen = []
        for last in (SUB, END):
            b = room([START, last])
            info = visible(b, "test draft", b.menu(), 2)
            seen.append(info)
            self.assertNotIn("grade", str(info))
            self.assertNotIn("12 + 3", str(info))
        self.assertEqual(seen[0]["notes"], seen[1]["notes"])
        self.assertEqual(seen[0]["group"][0]["history"], seen[1]["group"][0]["history"])

    def test_coverage_counts_are_causal(self):
        b = room([SUB], [END])
        top = (1, 1, (0,))
        leaf = (0, -1, ())
        self.assertEqual(publishable(1, frozenset(), frozenset([top, leaf]), 1), 0)
        self.assertEqual(publishable(1, frozenset([top]), frozenset([leaf]), 1), 1)
        self.assertEqual(
            publishable(1, frozenset(), frozenset([leaf, top, (1, 2, (0,))]), 3), 2
        )
        self.assertFalse(score(b)["complete"])

    def test_empty_outline_is_retained(self):
        t = lesson([START, SUB, END], extra=True)
        r = play(t, compile_plan({"steps": []}), "plan")
        self.assertEqual(r["summary"]["complete"], 0)
        self.assertGreater(r["pupils"], 0)

    def test_cents_and_percent_use_exact_conversion(self):
        for q, ans in [
            ("How many cents?", "Price $1 / 4 = $0.25"),
            ("What percent?", "The proportion is 1 / 4 = 25%"),
        ]:
            graph, tag = reference(q, ans + "\n25")
            self.assertEqual(tag, "unit")
            self.assertEqual(graph.run()[-1], 25)
            self.assertEqual(reference(q, ans + "\n35")[1], "unresolved")

    def test_concurrent_replay_reuses_identical_prompts(self):
        def fake(key, job):
            return {"key": job[0], "answer": '{"pick":0}', "model": "deepseek-flash"}

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "receipts.jsonl"
            with patch(
                "teaching_pilot.solution_worker.complete", side_effect=fake
            ) as worker:
                api = Sessions(path, "test", 1)
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results = list(
                        pool.map(lambda _: api.query("solution_group", [{}]), range(3))
                    )
                worker.assert_called_once()
                self.assertEqual(results[0], results[-1])
                self.assertEqual(
                    Sessions(path, None, 0).query("solution_group", [{}]), results[0]
                )


class WorkedScales(unittest.TestCase):
    def test_proven_alternatives(self):
        from teaching_pilot.solution_equivalence import method_matches

        for a, b in (
            ("30*1.2", "30+30*0.2"),
            ("12*0.8", "12-12*0.2"),
            ("13/(1/3)", "13*3"),
            ("25*0.15", "25*(15/100)"),
            ("2*(9+4)", "(9+4)+(4+9)"),
        ):
            with self.subTest(a=a, b=b):
                self.assertTrue(method_matches(expression(a), expression(b)))

    def test_unrelated_totals_and_cancellations(self):
        from teaching_pilot.solution_equivalence import method_matches

        for a, b in (
            ("9+9", "8+10"),
            ("12+4-4", "12*1"),
            ("15+3", "30*0.6"),
            ("14+14*0.1", "15+4*0.1"),
            ("12+3", "5*3"),
        ):
            self.assertFalse(method_matches(expression(a), expression(b)))

    def test_alternative_grading_does_not_inform_the_actor(self):
        class Fake:
            def __init__(self):
                self.data = []

            def query(self, role, rows):
                self.data.extend(rows)
                return [("k", {"pick": 0})]

        t = lesson([START, SUB, END], extra=True)
        p = compile_plan(plan("12+3", "s1-5"))
        sessions = []
        for setting in (False, True):
            client = Fake()
            play(t, p, "flash", client, scales=setting)
            sessions.append(client.data)
        self.assertTrue(sessions[0])
        self.assertEqual(*sessions)


class TeachingGuide(unittest.TestCase):
    def test_guide_contains_no_dialogue_or_written_answer(self):
        from teaching_pilot.calculations import compile_lesson
        from teaching_pilot.solution_study import curriculum

        solved = compile_lesson(
            "A 13 and 5.", "There are 13 + 5 = 18 books.\n18 books * 4 = 72 books.\n72"
        )
        guide = curriculum(solved)
        self.assertEqual(guide.run(), solved.run())
        self.assertEqual(guide.parents, solved.parents)
        self.assertTrue(guide.linked)
        for item in guide.nodes:
            self.assertNotRegex(item.line, r"[0-9]")
        self.assertIn("books", guide.nodes[0].line)

    def test_only_an_exact_rate_is_added(self):
        q = "The car averaged what speed?"
        a = "The miles are 110 - 30 = 80 miles.\nThe time is 5 - 3 = 2 hours.\nAverage 40 miles per hour for 80 miles in 2 hours\n"
        self.assertEqual(reference(q, a + "40")[1], "rate")
        self.assertEqual(reference(q, a + "41")[1], "unresolved")

    def test_fractional_subtotal_and_division(self):
        q = "What is the gross amount?"
        a = "Price: 180 / 0.6 = 300\nKeep: 1 - 1/4 = 3/4\nTotal: 300 / 3/4 = 400\n"
        g, mode = reference(q, a + "400")
        self.assertEqual(mode, "fraction")
        self.assertEqual(g.run()[g.final], 400)
        self.assertEqual(reference(q, a + "450")[1], "unresolved")
