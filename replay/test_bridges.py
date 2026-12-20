"""Synthetic examples for tutoring allocation and crossover planning."""

import unittest
from dataclasses import replace

import numpy as np

from teaching_pilot.crossover import evidence, oriented, scenario, windows
from teaching_pilot.handoff import Seminar, Session, features, mentions, play
from teaching_pilot.pooled_skills import lattice, nll
from teaching_pilot.relay import observe_before, relay
from teaching_pilot.release import Consultation, readiness
from teaching_pilot.retest import lik, matrices, policy, weights


class Tutoring(unittest.TestCase):
    def setUp(self):
        self.x = Session(
            "q",
            "Add",
            "2+3=6",
            "5",
            (("Why?", "Not sure."), ("Count", "5")),
            "independent",
        )
        self.y = replace(
            self.x,
            turns=(("How?", "I added."), ("Recheck", "6"), ("Again?", "6")),
            label="repair",
        )

    def test_sealed_features(self):
        altered = replace(
            self.x,
            label="repair",
            turns=(self.x.turns[0], ("Secret", "5"), ("Again", "Extra")),
        )
        self.assertEqual(features(self.x, 1), features(altered, 1))
        self.assertEqual(Seminar([self.x]).observe(), Seminar([altered]).observe())

    def test_order_affects_observation(self):
        env = Seminar([self.x, self.y])
        self.assertEqual(env.clock, 2)
        self.assertEqual(env.advance(1), self.y.turns[1])
        self.assertEqual(env.observe()[1][0], self.x.turns[:1])
        self.assertNotIn(self.y.turns[2], env.observe()[1][1])

    def test_binding(self):
        env = Seminar([self.x, self.y])
        env.advance(0)
        with self.assertRaises(ValueError):
            env.advance(1)
        env.assign(0, "repair")
        with self.assertRaises(ValueError):
            env.advance(0)
        with self.assertRaises(RuntimeError):
            env.score(3)
        env.advance(1)
        env.advance(1)
        env.assign(1, "repair")
        self.assertEqual(env.score(3), ((0, False),))
        self.assertEqual(env.score(5), ((0, False), (1, True)))

    def test_early_end(self):
        env = Consultation(self.x, ("continue", "independent"))
        with self.assertRaises(RuntimeError):
            env.score()
        env.act("independent")
        self.assertEqual(env.score()["false_release"], 1)
        with self.assertRaises(RuntimeError):
            env.act("continue")

    def test_retry_is_final(self):
        env = Consultation(self.x, ("continue", "continue"))
        env.act("continue")
        self.assertTrue(env.observe()[-1])
        env.act("continue")
        self.assertEqual(env.score()["correct"], 1)
        self.assertIsNone(env.observe())

    def test_wait_for_support(self):
        env = Consultation(self.x, ("continue", "independent"))
        env.act("continue")
        env.act("independent")
        self.assertEqual(env.score()["independent"], 1)
        self.assertEqual(readiness({("transfer", "")}), "transfer")
        self.assertEqual(readiness({("check", "problem")}), "continue")

    def test_digits(self):
        self.assertTrue(mentions("It's 5.", "5"))
        self.assertFalse(mentions("25 or 5.5", "5"))
        self.assertTrue(mentions("1,000", "1000"))

    def test_different_problems(self):
        with self.assertRaises(ValueError):
            Seminar([self.x, replace(self.y, draft="other")])
        with self.assertRaises(ValueError):
            play([self.x], "bogus", {})

    def test_once_and_replan(self):
        times = {(id(self.x), 1): 3, (id(self.y), 1): 2, (id(self.y), 2): 4}
        est = {"full": (times, {id(s): s.label for s in (self.x, self.y)})}
        for mode, who in (("once", 1), ("full", 0)):
            env, _ = play([self.x, self.y], mode, est)
            self.assertEqual(env.score(4), ((who, True),))


class Crossings(unittest.TestCase):
    def setUp(self):
        self.t = matrices([0.14, 0.96])
        self.tools = [[lik([0.17, 0.78], k) for _ in range(4)] for k in range(2)]
        self.public = np.array([0.1, 0.6, 0.3, 0.9])
        self.sealed = np.array([0.22, 0.42, 0.44, 0.92])
        self.prior = weights(0.4, 0.7)

    def cases(self, extra=(), y=0):
        first = [(i, 9, 1, 1) for i in range(1, 41)]
        s = first + [
            (41, 4, 1, 1),
            (42, 1, 1, y),
            (42, 4, 1, 0),
            (43, 4, 1, 1),
            *extra,
            (48, 2, 3, 1),
        ]
        m = {"pi": [0.3], "T": [[0.1, 0.97]], "E": [[0.3, 0.6]] * 5, "B": [0] * 5}
        return list(
            windows(
                s,
                40,
                {1: 0, 2: 1, 3: 2, 4: 3},
                m,
                {"kc": [1, 2, 3, 4], "strata": []},
                {1: (1, 2), 2: (3, 1), 3: (1, 4)},
                {4},
                True,
            )
        )

    def test_recorded_dates(self):
        a = self.cases()[0]
        self.assertEqual(a.skills, (1, 2, 3))
        self.assertEqual(a.practice, (((3, 0, 1),),))
        self.assertEqual(a.early, (0.3, 0.3, 0.3))
        self.assertEqual(a.prior, self.cases(y=1)[0].prior)
        self.assertNotEqual(a.early, a.prior)

    def test_no_skipping(self):
        x = self.cases(((44, 1, 1, 0),))
        self.assertEqual(x[0].practice, ())
        self.assertEqual(self.cases(((44, 1, 1, 0), (44, 3, 1, 1))), [])

    def test_partner_marginalization(self):
        e = np.array([0.12, 0.62, 0.43, 0.9])
        f = evidence([e, 1 - e], 0.4)
        self.assertTrue(
            np.allclose(f[:2], 0.6 * e[:2] * (1 - e[:2]) + 0.4 * e[2:] * (1 - e[2:]))
        )
        self.assertTrue(np.allclose(f[:2], f[2:]))
        self.assertFalse(np.allclose(f, evidence([e], 0.4) * evidence([1 - e], 0.4)))

    def test_orientation(self):
        self.assertTrue(
            np.allclose(oriented((3, 1), (1, 3), self.public), [0.1, 0.3, 0.6, 0.9])
        )
        with self.assertRaises(ValueError):
            oriented((3, 2), (1, 3), self.public)

    def test_lattice_exact(self):
        obj = np.column_stack([self.public, self.sealed])
        for h in range(1, 5):
            for kind in ("greedy", "joint", "static"):
                tools = (self.tools[0][:2], self.tools[1])
                a, _ = policy(self.prior, obj, tools, self.t, kind, h)
                b, _ = lattice(self.prior, obj, tools, self.t, kind, h)
                np.testing.assert_allclose(a, b, atol=1e-12)

    def test_sealed_rubric(self):
        for mode in ("static", "joint", "greedy"):
            plans = [
                lattice(
                    self.prior,
                    np.column_stack([self.public, y]),
                    self.tools,
                    self.t,
                    mode,
                    3,
                )
                for y in (self.sealed, 1 - self.sealed)
            ]
            self.assertEqual(plans[0][1], plans[1][1])
            np.testing.assert_allclose(plans[0][0][:, 0], plans[1][0][:, 0])

    def test_no_effect_if_frozen(self):
        gains, _ = scenario(
            self.prior,
            0.3,
            0.5,
            [self.public],
            self.public,
            self.sealed,
            self.tools,
            matrices([0.0, 1.0]),
            3,
        )
        np.testing.assert_allclose(list(gains.values()), 0, atol=1e-10)

    def test_partner_no_new_evidence(self):
        a, _ = scenario(
            self.prior,
            0.3,
            0.3,
            [self.public],
            self.public,
            self.sealed,
            self.tools,
            self.t,
            2,
        )
        self.assertAlmostEqual(a["joint"], a["no_partner_history"])

    def test_restoration_no_future_marks(self):
        self.assertIsNone(
            observe_before({1: 0.3, 2: 0.4, 3: 0.9}, {3: (6, 0.5)}, (1, 2, 3))
        )
        self.assertEqual(
            observe_before(
                {1: 0.3, 2: 0.4, 3: 0.9}, {1: (5, 0.8), 3: (5, 0.7)}, (1, 2, 3)
            ),
            (0.8, 0.4, 0.7),
        )

    def test_relay_decision_ignores_sealed(self):
        tools = (*self.tools, self.tools[1])
        runs = [
            relay(
                (0.2, 0.7, 0.3),
                (self.public, self.public),
                ([e], [e]),
                tools,
                self.t,
                2,
            )
            for e in (self.sealed, 1 - self.sealed)
        ]
        for key in runs[0]:
            self.assertEqual(runs[0][key][0], runs[1][key][0])
            self.assertAlmostEqual(runs[0][key][-1], -runs[1][key][-1])

    def test_controls_share_the_opening(self):
        result = relay(
            (0.4, 0.6, 0.7),
            (self.public, self.sealed),
            ([self.public], [self.sealed]),
            (*self.tools, self.tools[1]),
            self.t,
            1,
        )
        for k in ("ignore_first", "update_once"):
            self.assertEqual(result[k][:2], result["both_goals"][:2])
        np.testing.assert_allclose(result["update_once"], result["both_goals"])
        self.assertEqual(result["shared"][0], 1)
        self.assertEqual(result["partner"][0], 0)

    def test_planning_on_matched_objective(self):
        result = relay(
            (0.7, 0.4, 0.3),
            (self.public, self.sealed),
            ([self.public], [self.sealed]),
            (*self.tools, self.tools[1]),
            self.t,
            3,
        )
        for v in result.values():
            self.assertLessEqual(v[-1], result["both_goals"][-1] + 1.0e-10)

    def test_joint_assessments_do_not_train(self):
        result = relay(
            (0.4, 0.6, 0.7),
            (self.public, self.sealed),
            ([self.public], [self.sealed]),
            (*self.tools, self.tools[1]),
            matrices([0.0, 1.0]),
            2,
        )
        for row in result.values():
            np.testing.assert_allclose(row[1:], 0, atol=1e-10)

    def test_forward_likelihood(self):
        rows = np.array([[0, 1, 0.1], [0, 1, 0.7]])
        val = nll(rows, np.array([[0.2, 0.8]]), np.array([0.1, 0.95]))
        self.assertAlmostEqual(val, -np.log(0.26 * 0.62) / 2)
