"""Synthetic tests without transcripts, retraining or network calls."""

import json
import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np

from teaching_pilot.access import answer, exchange_order, resource, schedules
from teaching_pilot.consult import OfficeHours, play
from teaching_pilot.evidence_filter import advance, decode
from teaching_pilot.exchange_flash import inputs, parse
from teaching_pilot.fading import (
    FollowUp,
    Record,
    classify,
    evidence,
    frontier,
    opening,
)
from teaching_pilot.fading_flash import body
from teaching_pilot.fading_flash import parse as read_plan
from teaching_pilot.followup_text import digits, features, number
from teaching_pilot.handoff import Session
from teaching_pilot.preparation import sequence
from teaching_pilot.relay import opening_plans, relay
from teaching_pilot.retest import lik, matrices


class Tutoring(unittest.TestCase):
    def setUp(self):
        self.s = Session(
            "hidden",
            "Find the price",
            "2+3=6",
            "5",
            (("Why?", "2+3=5"), ("Good", "Thanks"), ("Later", "Okay")),
            "hidden outcome",
        )
        self.c = {"steps": [["price", "+", 2, 3]], "draft": [6]}
        self.row = {"probes": ["Try x plus y."], "worked": [[0, 0, 0]], "given": []}
        self.spec = {"sessions": [{"replies": [{"0": 5}, {}, {}]}]}
        self.events = evidence(self.c, self.spec, self.row, 0, "value")

    def test_mechanism(self):
        self.assertEqual(classify("!5", Fraction(5)), "model")
        self.assertEqual(classify("?5", Fraction(5)), "explain")
        self.assertEqual(opening(self.c), ("check",))
        self.assertEqual(number(2), "2")
        self.assertEqual(number([1, 2]), "0.5")
        self.assertEqual(
            evidence(self.c, self.spec, self.row, 0, "relation")[0][0], {0}
        )
        self.assertFalse(self.events[0][0])

    def test_time(self):
        draft = opening(self.c)
        self.assertEqual(answer(draft, self.events, 0, 0), ("transfer",))
        self.assertEqual(answer(draft, self.events, 0, 1), ("clear",))
        r = Record(draft)
        r.update(*self.events[0])
        r.update({0}, ())
        self.assertEqual(r.status, ["clear"])
        r.update((), ((0, "model"),))
        self.assertEqual(r.update(*self.events[0]), ("transfer",))

    def test_dependency(self):
        graph = self.c["steps"] + [["sale", "-", "price", 1], ["other", "+", 2, 1]]
        self.assertEqual(
            frontier(graph, ("transfer", "check", "model")),
            {("transfer", "price"), ("model", "other")},
        )
        self.assertEqual(
            frontier(graph, ("clear", "clear", "clear")), {("advance", "")}
        )
        self.assertNotIn("5", resource({"steps": graph}, 1, True))

    def test_binding_and_delayed_grades(self):
        f = FollowUp(self.s, self.c, self.row, self.events)
        f.show()[5][0][0] = "mutated"
        self.assertEqual(f.show()[5][0][0], "price")
        with self.assertRaises(RuntimeError):
            f.score()
        for plan in (
            [],
            [("advance", ""), ("check", "price")],
            [("transfer", "price"), ("model", "price")],
        ):
            with self.assertRaises(ValueError):
                f.submit(plan)
        for _ in self.events:
            f.submit([("advance", "")])
        self.assertIsNone(f.show())
        self.assertEqual(f.score(), ((True, True, False),) * 3)
        with self.assertRaises(RuntimeError):
            f.submit([("advance", "")])

    def test_same_final_input_disjoint_activities(self):
        a, b = schedules(0, 0, 1)
        envs = [OfficeHours(self.s, self.c, self.row, self.events, x) for x in (a, b)]
        for _ in range(2):
            self.assertEqual(digits(envs[0].observe()[0]), digits(envs[1].observe()[0]))
            for env in envs:
                env.act()
        self.assertEqual(envs[0].observe(), envs[1].observe())
        for env in envs:
            with self.assertRaises(ValueError):
                env.act()
            env.act([("advance", "")])
        self.assertEqual([env.score()["unsafe"] for env in envs], [1, 0])
        d = [(0, 0, self.s, self.c, self.spec, self.row)]
        row = exchange_order(d, [self.events], {})[0]
        self.assertEqual((row["pairs"], row["disjoint"]), (1, 1))

    def test_early_stopping(self):
        env = OfficeHours(self.s, self.c, self.row, self.events)
        with self.assertRaises(RuntimeError):
            env.score()
        env.act({("advance", "")})
        self.assertIsNone(env.observe())
        with self.assertRaises(RuntimeError):
            env.act()
        for pair in schedules(0, 0, 1):
            result = play(
                self.s, self.c, self.row, self.events, iter(self.events[:1]), cards=pair
            )
            self.assertEqual((result["used"], result["resolved"]), (1, 1))

    def test_probability(self):
        d = advance(
            {("model", False): 1.0},
            {"show": 0.6, "none": 0.4},
            {"clear": 0.5, "keep": 0.5},
        )
        self.assertAlmostEqual(sum(d.values()), 1)
        self.assertAlmostEqual(d["transfer", True], 0.3)
        a = [({"none": 1.0}, {"clear": 1.0}), ({"none": 1.0}, {"keep": 1.0})]
        self.assertEqual(decode("check", a, extra=0), ["transfer", "transfer"])
        self.assertEqual(decode("check", a, latest=True), ["clear", "check"])

    def test_no_future_or_answer_labels(self):
        later = replace(
            self.s, turns=(self.s.turns[0], ("changed", "future")), label="changed"
        )
        self.assertEqual(
            features(self.s, self.c, 0, 0, "full"),
            features(later, self.c, 0, 0, "full"),
        )

        def first(s):
            return next(inputs([(0, 0, s, self.c, None, None)]))

        self.assertEqual(first(self.s), first(later))
        for mode in ("full", "numbers", "latest", "teacher_latest"):
            payload = json.dumps(body(self.s, self.c, mode))
            self.assertNotIn("hidden", payload)
            self.assertNotIn("replies", payload)

    def test_model_validation(self):
        for x in (
            "not JSON",
            '{"actions":[]}',
            '{"actions":[["check",true]]}',
            '{"actions":[["check",0],["model",0]]}',
        ):
            self.assertIsNone(read_plan(x, self.c))
        self.assertEqual(
            read_plan('{"actions":[["advance",-1]]}', self.c), {("advance", "")}
        )
        self.assertIsNone(parse('{"shown":[0,0],"changes":[]}', 1))
        self.assertIsNone(parse('{"shown":[],"changes":[[0,"unsupported"]]}', 1))
        self.assertEqual(
            parse('{"shown":[0],"changes":[[0,"clear"]]}', 1), ({0}, ((0, "clear"),))
        )


class Assessments(unittest.TestCase):
    def setUp(self):
        self.start = (0.25, 0.55, 0.35)
        self.public = [
            np.array([0.1, 0.4, 0.35, 0.8]),
            np.array([0.15, 0.3, 0.4, 0.92]),
        ]
        self.exams = [[x] for x in self.public]
        self.tools = tuple([lik([0.2, 0.8], bit)] * 3 for bit in (0, 1, 1))
        self.t = matrices([0.2, 0.95])

    def plans(self, exams=None, trans=None):
        return opening_plans(
            self.start,
            self.public,
            exams or self.exams,
            self.tools,
            trans or self.t,
            2,
            preview=True,
        )

    def test_no_direct_cross_skill_bonus(self):
        self.assertAlmostEqual(self.plans()["preview"][1], 0.0)
        frozen = self.plans(trans=matrices([0.0, 1.0]))
        for x in frozen.values():
            np.testing.assert_allclose(x[1:], 0.0, atol=1e-10)

    def test_sealed_targets(self):
        x = self.plans()
        y = self.plans([[1 - z] for z in self.public])
        self.assertEqual([v[0] for v in x.values()], [v[0] for v in y.values()])
        self.assertEqual(x["both_goals"][0], x["update_once"][0])

    def test_original_policy(self):
        r = relay(self.start, self.public, self.exams, self.tools, self.t, 2)
        ab = self.plans()["ab_only"]
        self.assertEqual(r["both_goals"][0], int(ab[0] == 0))
        np.testing.assert_allclose(r["both_goals"][1:], ab[1:])

    def generate(self, tail):
        items = {"kc": [1, 2, 3, 4], "strata": []}
        m = {"pi": [0.45], "T": [[0.1, 0.9]], "B": [0, 0, 0], "E": [[0.15, 0.85]] * 3}
        tags = {1: (1,), 2: (2,), 3: (3,), 4: (1, 2), 5: (1, 3), 6: (3, 4), 7: (2, 4)}
        seq = [(t, 9, 1, 0) for t in range(150)] + [
            (t + 150, q, tags[q][0], y) for t, q, y in tail
        ]
        return list(
            sequence(
                seq,
                items,
                m,
                tags,
                {1: 0, 2: 1, 3: 2},
                {4: tags[4], 5: tags[5], 6: tags[6], 7: tags[7]},
                {1, 2, 3},
            )
        )

    def test_mixed_offers_a_date_only(self):
        for y in (0, 1):
            (w,) = self.generate([(0, 7, y), (1, 4, y), (2, 6, y), (3, 5, y)])
            self.assertEqual((w.source, w.duration, w.start), ("mixed", 1, (0.45,) * 3))

    def test_order_and_ties(self):
        (w,) = self.generate([(0, 3, 1), (1, 4, 0), (2, 1, 0), (2, 3, 1), (3, 5, 0)])
        self.assertEqual((w.source, w.duration, w.start), ("c_first", 1, (0.45,) * 3))
        self.assertFalse(self.generate([(0, 1, 0), (1, 4, 0), (1, 1, 1), (2, 5, 0)]))
        self.assertFalse(
            self.generate([(0, 1, 0), (1, 4, 0), (1, 5, 1), (2, 1, 1), (3, 5, 1)])
        )
        (w,) = self.generate(
            [(0, 1, 0), (1, 7, 1), (2, 4, 0), (3, 3, 0), (4, 6, 1), (5, 5, 1)]
        )
        self.assertEqual((w.source, w.duration), ("original", 1))
