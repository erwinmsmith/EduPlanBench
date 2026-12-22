"""Protocol tests use scripted model messages. They never contribute measurements."""

import os
from pathlib import Path
from unittest import TestCase, skipUnless
import json
import tempfile
from teaching_pilot.named_world import State
from teaching_pilot.named_policy import Agent, NAMES, CITES
from teaching_pilot.named_pddl import ground, downward, valid
from teaching_pilot.named_run import Store


def exercise(left=3):
    options = [dict(id=0, queue=0, skills=[1]), dict(id=1, queue=1, skills=[1, 2])]
    return State(
        3,
        dict(remaining=left, choices=options),
        lambda ids, rng: (
            exercise(left - 1) if left > 1 else None,
            dict(simulated_mark=0),
        ),
    )


class Replay:
    def __init__(self, *rows):
        self.rows = list(rows)
        self.log = []

    def ask(self, name, ins, x):
        self.log.append((name, json.loads(json.dumps(x))))
        response = self.rows.pop(0) if self.rows else {}
        return str(len(self.log)), response


class Protocol(TestCase):
    def test_identity(self):
        self.assertEqual(len(set(NAMES)), 9)
        self.assertEqual(len(set(x[1] for x in CITES)), 9)

    def test_single_plan(self):
        api = Replay({"plan": [1, 0]})
        a = Agent("One-shot", 3, api)
        a.setup({"horizon": 2})
        self.assertEqual(a.act(exercise()), (1,))
        a.observe({"mark": 0}, {})
        self.assertEqual(a.act(exercise()), (0,))
        self.assertEqual(len(api.log), 1)

    def test_cot(self):
        api = Replay({"explanation": "positive", "pick": [1]})
        a = Agent("CoT", 3, api)
        self.assertEqual(a.act(exercise()), (1,))
        self.assertGreater(len(api.log[0][1]["examples"]), 1)

    def test_zero_shot_extraction(self):
        api = Replay({"solution": "first result"}, {"pick": [1]})
        a = Agent("Step-by-step", 3, api)
        self.assertEqual(a.act(exercise()), (1,))
        self.assertEqual(api.log[1][1]["solution"], {"solution": "first result"})
        self.assertNotIn("examples", api.log[0][1])

    def test_invalid_observation(self):
        api = Replay({"pick": [5]}, {"pick": [0]})
        a = Agent("ReAct", 2, api)
        s = State(2, dict(choices=[dict(id=0), dict(id=1)], remaining=2), None)
        self.assertEqual(a.act(s), ())
        entry = {}
        a.observe({"withdrawn": []}, entry)
        self.assertEqual(entry["invalid"], 1)
        self.assertEqual(a.act(s), (0,))
        previous = api.log[-1][1]["trajectory"][0]["observation"]
        self.assertTrue(previous["failed"])
        self.assertEqual(previous["rejected"], [5])

    def test_react(self):
        api = Replay({"intent": "A", "pick": [0]}, {"intent": "B", "pick": [1]})
        a = Agent("ReAct", 3, api)
        a.act(exercise())
        a.observe({"mark": 0}, {})
        a.act(exercise())
        self.assertEqual(api.log[-1][1]["trajectory"][0]["observation"]["mark"], 0)
        self.assertEqual(api.log[-1][1]["trajectory"][0]["intent"], "A")

    def test_plan_then_execute(self):
        api = Replay(
            {"steps": ["initial"]}, {"pick": [0]}, {"steps": ["revised"]}, {"pick": [1]}
        )
        a = Agent("Plan-and-Act", 3, api)
        a.act(exercise())
        a.observe({"mark": 0}, {})
        self.assertEqual(a.act(exercise()), (1,))
        self.assertEqual(
            [x.split(".")[1] for x, y in api.log],
            ["plan", "execute", "replan", "execute"],
        )
        self.assertEqual(api.log[3][1]["plan"], ["revised"])
        self.assertEqual(api.log[2][1]["executed"][0]["observation"]["mark"], 0)

    def test_hiagent(self):
        api = Replay(
            {"new": "first", "pick": [0]},
            {"new": "second", "pick": [1]},
            {"summary": "finished first"},
            {"retrieve": [0]},
            {"pick": [1]},
        )
        a = Agent("HiAgent", 3, api)
        a.act(exercise())
        a.observe({"mark": 0, "event": "first reply"}, {})
        a.act(exercise())
        a.observe({"mark": 1}, {})
        a.act(exercise())
        self.assertEqual(api.log[3][1]["archive"][0]["summary"], "finished first")
        self.assertNotIn("first reply", json.dumps(api.log[3]))
        self.assertEqual(
            api.log[4][1]["retrieved"]["0"][0]["observation"]["event"], "first reply"
        )
        self.assertTrue(any(x["event"] == "retrieve" for x in a.trace))

    def test_reactree(self):
        for flow, success, proceed in [
            ("sequence", False, False),
            ("sequence", True, True),
            ("fallback", True, False),
            ("fallback", False, True),
            ("parallel", False, True),
        ]:
            a = Agent(
                "ReAcTree",
                3,
                Replay(
                    {"expand": flow, "goals": ["A", "B"]},
                    {"pick": [1]},
                    {"status": "done" if success else "failure"},
                ),
            )
            self.assertEqual(a.act(exercise()), (1,))
            a.observe({"mark": int(success)}, {})
            self.assertEqual(a.tree.leaf().goal == "B", proceed)

    def test_lats(self):
        class Search:
            def ask(self, name, ins, x):
                if "propose" in name:
                    return "a", {"candidates": [{"pick": [0]}, {"pick": [1]}]}
                if "reflect" in name:
                    return "r", {"reflection": "update"}
                return "b", {"values": [0.0, 1.0]}

        a = Agent("LATS", 3, Search())
        self.assertEqual(a.act(exercise()), (1,))
        visits = [e for e in a.trace if e["event"] == "backup"]
        self.assertGreater(max(x["depth"] for x in visits), 1)
        self.assertGreater(min(visits[-1]["counts"]), 0)
        a.observe({"failed": True}, {})
        a.act(exercise())
        self.assertEqual(a.reflections, ["update"])

    def test_batch(self):
        s = State(
            1,
            dict(
                choices=[
                    dict(error=0, probe=2),
                    dict(error=0, probe=3),
                    dict(error=1, probe=2),
                ]
            ),
            None,
        )
        self.assertEqual(s.bind([1, 0, 2]), (1, 2))
        self.assertIsNone(s.legal([1, 0]))
        self.assertIsNone(s.legal([0, 2]))

    @skipUnless(
        Path(os.environ.get("EDUPLAN_DOWNWARD", "fd/fast-downward.py")).is_file(),
        "install Fast Downward",
    )
    def test_external_planner(self):
        d, _, e, _ = ground(exercise())
        x = "(define (problem lesson) (:domain edu) (:init (active)) (:goal (and (skill1) (skill2))))"
        self.assertIsNone(valid(x.replace("skill1", "skill9"), e))
        self.assertEqual(downward(d, valid(x, e)), (["teach1"], "solved"))
        a = Agent("LLM+P", 3, Replay({"pddl": x}))
        self.assertEqual(a.act(exercise()), (1,))

    def test_no_online_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            db = Store(root)
            with self.assertRaises(RuntimeError):
                db.ask("test", "test", {})
            db.db.close()
