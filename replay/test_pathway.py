"""Offline synthetic invariants. No student records or model calls."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from eduplan_v3.pathway import core, diagnosis, proof, source
from eduplan_v3.pathway.audit import observed_delta, progressions
from test_bridge import base_task

MATERIALS = {"A": ["v", "shared"], "B": ["later", "shared"]}


def entry(key="item", label=0, v="shared", *, direct=True):
    return (key, label, [(v, True, direct, "term")])


class Grounding(unittest.TestCase):
    def test_exact_copy(self):
        fp = source.fingerprint
        self.assertEqual(
            fp(" Ｘ ", {"B": "2", "A": "1"}, "B"), fp("X", {"A": "1", "B": "2"}, "B")
        )
        self.assertNotEqual(fp("x", {}, "A"), fp("x", {}, "B"))
        self.assertNotEqual(fp("x", {"A": "1"}, "A"), fp("x", {"A": "2"}, "A"))
        self.assertIsNone(fp("<br>", {}, "A"))

    def test_search_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "logs"
            rows = [
                {
                    "user_id": u,
                    "problem_id": "Pm_" + str(j),
                    "submit_time": "t",
                    "is_correct": j % 2,
                }
                for u in ("aa", "ab", "ac", "ad", "bc", "cc", "ef", "zz")
                for j in range(17)
            ]
            lines = [json.dumps(r).encode() + b"\n" for r in rows]
            path.write_bytes(b"".join(lines))
            for page in (len(lines[0]) * 4, 529, 1024, 20000):
                us = {u: ([], []) for u in ("aa", "ac", "ae", "cc", "zz")}
                source.attach_answers(path, us, page=page)
                for u, (_, hits) in us.items():
                    self.assertEqual(len(hits), 0 if u == "ae" else 17)
                    self.assertEqual(len({q for _, q, y in hits}), len(hits))

    def test_same_course_before_alias(self):
        d = "计算机科学与技术"
        routes = {
            (d, "A"): [("v", True, [(0, 2)])],
            (d, "B"): [("later", False, [(0, 1)])],
        }
        index = ({"V": "v"}, {"v": {"c"}}, {"v": {}, "later": {}}, routes, {}, {}, {})
        qindex = ({8: "q"}, {"q": {(d, "A", "v", "c", 7, True, "A")}})
        seq = [("V", [{"local_start_time": 0, "start_point": 0, "end_point": 2}])]
        logs = [["1970-01-01 21:01", "Pm_8", 1], ["1970-01-02 00:01", "Pm_8", 0]]
        for expanded in (True, False):
            data = source.build(
                index,
                qindex,
                {"trial": base_task()},
                [(seq, logs), ([], logs)],
                extended=expanded,
            )
            self.assertEqual(data["stats"]["linked_attempts"], 1)
            self.assertEqual(len(data["episodes"]), 1)
            self.assertEqual(data["episodes"][0]["series"][0][1]["A"][1], [])
            self.assertEqual(bool(data["paths"]["trial"]["B"]), expanded)

    def test_tagged_vs_direct(self):
        delta = {"A": [[], [entry(direct=False)]], "B": [["later"], []]}
        self.assertEqual(observed_delta(delta, "direct"), {"B": [["later"], []]})
        self.assertEqual(observed_delta(delta, "all"), delta)


class GuidedPath(unittest.TestCase):
    def test_missing(self):
        with self.assertRaises(ValueError):
            core.Pathway(base_task(), {"A": [], "B": ["later"]})

    def test_reopen_only_affected_nodes(self):
        env = core.Pathway(base_task(), MATERIALS)
        obs = env.reveal(0, {"B": (["later"], [])})
        self.assertEqual(env.teach(1, [("recall", "", "later")]), "prerequisite")
        self.assertEqual(env.teach(0, []), "unverified")
        self.assertEqual(env.teach(0, [("introduce", "", "v")]), "progress")
        self.assertEqual(env.teach(1, [("recall", "", "later")]), "progress")
        self.assertEqual(env.state["progress"], 1)
        env.reveal(1, {"A": ([], [entry()])})
        self.assertEqual(env.state["progress"], 0)
        self.assertEqual(set(env.plan), {"B"})
        self.assertEqual(env.teach(0, [("correct", "item", "v")]), "unverified")
        self.assertEqual(env.teach(0, [("correct", "item", "shared")]), "progress")
        self.assertEqual(env.state["progress"], 1)
        self.assertEqual(obs["B"], (("later",), ()))
        self.assertEqual(env.memory.answers["A"]["item"][0], 0)
        env.reveal(2, {"A": ([], [entry(label=1)])})
        self.assertEqual(env.teach(0, [("correct", "item", "shared")]), "unverified")
        self.assertEqual(env.teach(0, [("retrieve", "item", "shared")]), "progress")
        with self.assertRaises(ValueError):
            env.reveal(2, {"B": ([], [])})
        with self.assertRaises(ValueError):
            env.reveal(3, {"A": (["later"], [])})

    def test_stale_success_and_omission(self):
        m = core.Record()
        m.observe({"A": [[], [entry(), entry("q2", 0, "v")]]})
        m.observe({"A": [[], [entry("q3", 1)]]})
        req = core.needs(MATERIALS, m)
        self.assertFalse(core.valid("A", [("correct", "q2", "v")], req, m))
        self.assertFalse(core.valid("A", [("retrieve", "q3", "shared")], req, m))
        self.assertTrue(
            core.valid(
                "A", [("correct", "q2", "v"), ("correct", "item", "shared")], req, m
            )
        )
        self.assertFalse(core.valid("A", [("correct", "q2", "v")] * 2, req, m))

    def test_inspection_changes_decision(self):
        a = {"A": (["v"], [entry(label=1)])}
        b = {"A": (["v"], [entry(label=0)])}
        c = proof.Contrast()
        for d in (a, b):
            m = core.Record()
            m.observe(d)
            c.add([], 0, d, core.needs(MATERIALS, m))
        self.assertEqual(c.assess()["feedback_conflict"], 1)
        self.assertEqual(c.assess()["pregrade_max"], 1)


class Costs(unittest.TestCase):
    def test_all_small_covers_and_ties(self):
        names = ["a", "b", "c"]
        cases = [
            frozenset(x for i, x in enumerate(names) if m >> i & 1) for m in range(1, 8)
        ]
        for weights in [(1, 1, 1), (2, 3, 5)]:
            prices = dict(zip(names, weights, strict=True))
            for data in itertools.product(cases, repeat=3):
                best, ties = core.exact(dict(enumerate(data)), prices)
                all_plans = list(itertools.product(*data))

                def score(a, prices=prices):
                    return sum(prices[v] for v in set(a))

                minimum = min(map(score, all_plans))
                self.assertEqual(core.cost(best, prices), minimum)
                for i in range(3):
                    self.assertEqual(
                        ties[i], {p[i] for p in all_plans if score(p) == minimum}
                    )

    def test_joint_revision(self):
        prices = {"v": 2, "later": 1, "shared": 4}
        m = core.Record()
        old = core.needs(MATERIALS, m)
        p, before = core.exact(old, prices)
        m.observe({"B": [[], [entry()]]})
        new = core.needs(MATERIALS, m)
        _, after = core.exact(new, prices)
        a = core.Need("A", "introduce", "")
        self.assertEqual(old[a], new[a])
        self.assertFalse(before[a] & after[a])
        self.assertEqual(core.cost(core.exact(new, prices, p)[0], prices), 6)

    def test_hindsight_inventory(self):
        inv = proof.Inventory()
        inv.add({0: frozenset(["a"])}, 1, 1)
        inv.add({0: frozenset(["b"])}, 1, 1)
        p = {"a": 1, "b": 1}
        self.assertEqual(inv.assess(p, p, "u")["u_larger"], 1)


class Triage(unittest.TestCase):
    def test_shared_question(self):
        menu = {"first": {"a", "b"}, "second": {"a"}, "third": {"b"}}
        for y in (0, 1):
            labels = {"first": y, "second": 0, "third": 1}
            desk = diagnosis.Desk(menu, labels)
            self.assertEqual(desk.inspect("first"), y)
            self.assertEqual(desk.verify(), not y)
            with self.assertRaises(ValueError):
                desk.inspect("first")
            self.assertEqual(diagnosis.hindsight(menu, labels), 1 if not y else 3)

    def test_no_same_day_peek(self):
        days = {
            1: {"q1": ({0}, {"v"}), "q2": ({0}, {"v"})},
            2: {"q3": ({1}, {"v"}), "q1": ({1}, {"v"})},
        }
        result = progressions({"r": days})
        self.assertEqual(result["prior_error"], 1)
        self.assertEqual(result["repeat_0_1"], 1)

    def test_rates_deduplication(self):
        row = {"row": 1, "tid": "trial", "series": [[0, {"A": ([], [entry()])}]]}
        data = {"paths": {"trial": MATERIALS}, "episodes": [row, row]}
        lookup = diagnosis.train(data, "all")
        self.assertEqual(len(lookup["item"]), 1)
        self.assertEqual(diagnosis.rates(lookup)[0], 1)


class Ordering(unittest.TestCase):
    def setUp(self):
        self.task = base_task()
        self.task["catalog"].append({"lesson": "C", "requires": []})
        self.task["catalog"][1]["requires"].append("C")
        self.task["private"]["required"].append("C")

    def test_all_ties_and_order(self):
        from eduplan_v3.pathway.order import Branches

        agent = Branches(self.task)
        self.assertEqual(set(agent.orders), {("A", "C", "B"), ("C", "A", "B")})
        x = core.Need("A", "correct", "1")
        z = core.Need("C", "correct", "2")
        q = core.Need("C", "correct", "3")
        self.assertEqual(agent.choose([x], [x], 0)[0][0], "A")
        seq, stats = agent.choose([x, z, q], [z, q], 1)
        self.assertEqual(seq[0], "C")
        self.assertEqual(stats["must_reorder"], 1)
        self.assertEqual(agent.hindsight()["fixed_miss"], 1)
        agent.start()
        self.assertEqual(agent.choose([x, z], [x, z], 0)[1]["must_reorder"], 0)
        self.assertEqual(agent.choose([x], [x], 1)[1]["must_reorder"], 0)

    def test_correction_once_per_exercise(self):
        from eduplan_v3.pathway.order import Branches

        agent = Branches(self.task)
        req = [core.Need(x, "correct", "q") for x in ("C", "A")]
        _, stats = agent.choose(req, req, 0)
        self.assertEqual(stats["issues"], 1)
        self.assertEqual(stats["best_pos"], 1)
        self.assertEqual(stats["movable"], 0)

    def test_transaction(self):
        env = core.Pathway(self.task, {**MATERIALS, "C": ["other"]})
        env.reveal(0, {"C": [["other"], []]})
        plan = core.render(
            {r: min(vs) for r, vs in env.requirements.items()}, env.memory
        )
        self.assertTrue(env.execute(plan, ["C", "A", "B"]))
        self.assertFalse(env.execute(plan, ["B", "A", "C"]))
        self.assertEqual(env.delivery, ("C", "A", "B"))
        self.assertEqual(env.state["progress"], 1)
