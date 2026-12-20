"""Synthetic invariants for the observed, aligned and simulated environments."""

import json
import unittest
from math import comb

import numpy as np

from construct_audit.signals import sha
from teaching_pilot.branch_tutor import (
    Tutor,
    canonical,
    choices,
    evaluate,
    exact_graph,
    forks,
    read_turns,
    state_graph,
)
from teaching_pilot.joint_filter import Belief, calendar, legal_pool, simulate
from teaching_pilot.joint_kt import annotation, effects, expected, table
from teaching_pilot.strand_review import Review, Seminar, play, sparse_limit, views


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.history = (((1, 0), (5, 1)), ((2, 1),), ((3, 0),), ((4, 1),))
        self.s = Seminar(
            ((1, 5), (2,), (3,), (4,)),
            {"trace": [1, 2, 3, 4, 5], "cost": [1, 3]},
            [],
            list("abcde"),
            {i: 0.5 for i in range(1, 6)},
        )

    def test_single_goal(self):
        self.assertTrue(self.s.valid(Review(1, 2, 3, "trace"), 2))
        self.assertFalse(self.s.valid(Review(1, 2, 3, "cost"), 2))
        self.assertFalse(self.s.valid(Review(1, 5, 3, "trace"), 2))
        self.assertFalse(self.s.valid(Review(1, 4, 3, "trace"), 2))
        self.assertEqual(self.s.material(Review(1, 2, 3, "trace"), 2)["example"], "b")

    def test_recheck_after_failure(self):
        def controller(s, w, pub, closed):
            self.assertFalse(closed)
            self.assertTrue(all(s.days[i] < w for i in pub))
            return [Review(1, 2, w + 1, "trace")] if w >= 2 else []

        r = play(self.s, self.history, None, "all", controller)
        self.assertEqual([r["hits"], r["grounded"], r["distant_hits"]], [1, 2, 1])

    def test_no_double_credit(self):
        def choose(s, w, pub, closed):
            return [Review(1, 2, 3, "trace")] * 2 if w == 2 else []

        with self.assertRaises(ValueError):
            play(self.s, self.history, None, "all", choose)

    def test_false_claim(self):
        def choose(s, w, pub, closed):
            return [Review(2, 1, 4, "trace")] if w == 3 else []

        self.assertEqual(play(self.s, self.history, None, "all", choose)["grounded"], 0)

    def test_no_recall_after_eviction(self):
        memory = list(views(self.s, self.history, 0))
        self.assertEqual(memory[2], {2: 1})
        self.assertEqual(memory[3], {3: 0})
        self.assertEqual(
            list(views(self.s, self.history, ("sparse", 2)))[2], {1: 0, 2: 1}
        )

    def test_index_budget(self):
        for bits in range(8):
            for n in range(9):
                k = sparse_limit(n, bits)
                self.assertLessEqual(sum(comb(n, i) for i in range(k + 1)), 2**bits)
                if k < n:
                    self.assertGreater(sum(comb(n, i) for i in range(k + 2)), 2**bits)


class DialogueTest(unittest.TestCase):
    def setUp(self):
        self.c = {"steps": [["n", "+", 1, 1]], "draft": [3]}
        self.logs = [
            (("A", "three"), ("Count again", "two")),
            (("B", "still three"), ("Copy two", "two")),
        ]
        self.spec = {
            "openers": ["explain", "explain"],
            "sessions": [
                {
                    "id": sha(json.dumps(seq))[:12],
                    "replies": [{}, {"0": 2}],
                    "disclosures": [1] if i else [],
                }
                for i, seq in enumerate(self.logs)
            ],
            "align": [[1, 0, 1]],
        }

    def test_parse(self):
        self.assertEqual(
            read_turns("Teacher: (focus) Show|EOM|Teacher: (probe)|EOM|Sam: 3"),
            (("Show", "3"),),
        )
        self.assertEqual(read_turns("Teacher: (probe)|EOM|Student: 3"), ())
        self.assertEqual(
            read_turns("Teacher: hi|EOM|A: 1|EOM|Teacher: hi|EOM|B: 2"), ()
        )

    def test_observed_only(self):
        graph = exact_graph(self.logs)
        self.assertEqual(forks(graph)["later"], 0)
        env = Tutor(graph, lambda x: x[0])
        env.step("A")
        with self.assertRaises(ValueError):
            env.step("Copy two")
        env.step("Count again")
        with self.assertRaises(ValueError):
            env.grade()

    def test_merged(self):
        graph = state_graph(self.logs, self.c, self.spec)
        self.assertEqual(forks(graph)["later"], 1)
        env = Tutor(graph, lambda x: x[0])
        with self.assertRaises(RuntimeError):
            env.grade()
        self.assertEqual(env.observe()[0], ())
        self.assertEqual(env.step("B"), "still three")
        self.assertNotIn("two", env.observe()[0][0])
        self.assertEqual(env.step("Count again"), "two")
        self.assertEqual(env.grade(), 1)
        with self.assertRaises(RuntimeError):
            env.step(None)

    def test_no_cross_revision(self):
        self.spec["sessions"][0]["replies"][0] = {"0": 1}
        with self.assertRaises(ValueError):
            state_graph(self.logs, self.c, self.spec)

    def test_disclosure(self):
        graph = canonical(state_graph(self.logs, self.c, self.spec), self.spec)
        self.assertEqual(len(choices(graph[()])), 1)
        self.assertEqual(evaluate(graph, "uniform", 2)[0], 0.5)
        env = Tutor(graph, lambda x: x[0])
        env.step(env.observe()[1][0])
        env.step("Copy two")
        self.assertEqual(env.grade(), 0)

    def test_version_check(self):
        with self.assertRaises(ValueError):
            state_graph(self.logs[::-1], self.c, self.spec)


class JointTest(unittest.TestCase):
    def test_co_tags(self):
        row = {"questions": ["3", "3"], "concepts": ["5", "7"], "is_repeat": ["0", "1"]}
        self.assertEqual(annotation([row]), {3: (5, 7)})
        with self.assertRaises(ValueError):
            annotation([row, {**row, "concepts": ["5", "8"]}])

    def test_marginal(self):
        e = np.array([0.1, 0.2, 0.3, 0.9])
        left, right = effects(e, 0.3, 0.4)
        self.assertAlmostEqual(left, expected(e, 1, 0.4) - expected(e, 0, 0.4))
        self.assertAlmostEqual(right, expected(e, 0.3, 1) - expected(e, 0.3, 0))
        self.assertNotEqual(effects(e, 0.1, 0.2)[0], effects(e, 0.1, 0.8)[0])
        self.assertEqual(table(np.zeros(5), 0.5, 0.7).shape, (4,))

    def test_joint_evidence(self):
        z = Belief([0.4, 0.5, 0.2], {0, 1})
        e = np.array([0.1, 0.3, 0.5, 0.9])
        z.grade(z.weight(0, 1, e), 0)
        np.testing.assert_allclose(z.prob, np.array([0.03, 0.06, 0.15, 0.18]) / 0.42)
        np.testing.assert_allclose(z.p, [0.24 / 0.42, 0.33 / 0.42, 0.2])
        # An extra observation on A also changes B after their joint item.
        old = z.p[1]
        z.solo(0, [0.1, 0.9], 0)
        self.assertNotEqual(z.p[1], old)
        self.assertEqual(z.p[2], 0.2)

    def test_effect_equals_explicit_transition(self):
        z = Belief([0.4, 0.6], {0, 1})
        e = np.array([0.12, 0.27, 0.3, 0.95])
        z.grade(e, 0.0)
        old = z.prob @ e
        t = (0.15, 0.93)
        predicted = z.gain(1, e, t)
        other = z.p[0]
        z.solo(1, None, None, t)
        self.assertAlmostEqual(predicted, z.prob @ e - old)
        self.assertAlmostEqual(z.p[0], other)
        self.assertAlmostEqual(z.prob.sum(), 1)

    def test_capacity(self):
        legal = legal_pool(np.array([0, 1]), np.array([1, 1]), 0, (True, True))
        self.assertEqual(list(legal), [0])
        self.assertFalse(legal_pool(np.array([0]), np.array([1]), 0, (False,)))

    def test_no_future_labels(self):
        s = [(i, i, 1, 0) for i in range(150)]
        model = {"pi": [0.3], "B": [0] * 4, "T": [[0.1, 0.9]], "E": [[0.3, 0.8]] * 4}
        items = {"kc": [1, 2], "strata": [], "rate": [0.5] * 4}

        def draw(y):
            job = calendar(
                [*s, (150, 222, 1, y), (151, 223, 2, y)],
                {222: 0, 223: 1},
                model,
                items,
                {222: (1, 2)},
                {1: ((222, 0), (303, 2)), 2: ((304, 3),)},
                np.array([0, 0.5, 0.5, 2, 0]),
                {(1, 2): [0.5], 2: 0.5},
            )
            self.assertEqual(job[2], [(2,), (3,)])
            return simulate(
                job, model, "joint", np.zeros((2, 2)), np.ones(4) * 0.3, (True, True)
            )

        self.assertEqual(draw(0), draw(1))
