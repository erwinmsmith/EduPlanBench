"""Checks for information boundaries, execution auditing and paper labels."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from teaching_pilot import named_world
from teaching_pilot.named_audit import inspect_run
from teaching_pilot.named_export import references
from teaching_pilot.named_policy import Agent, NAMES
from test_named import Replay, exercise


class NamedPaths(unittest.TestCase):
    def test_stop_at_unseen_reply(self):
        class Unreadable:
            def view(self, draft, menu, remaining):
                return dict(choices=[dict(id=0)], outline=[])

            def preview(self, action):
                return {}

            def advance(self, *args, **kwargs):
                raise AssertionError("lookahead read a private reply")

        choices = [SimpleNamespace(method="ask")]
        w = named_world.tutorial(Unreadable(), "", choices, 4)
        child, obs = w.run_forecast((0,), None)
        self.assertIsNone(child)
        self.assertTrue(obs["await_response"])

    def test_tutorial_branch_only_mutates_its_copy(self):
        class PublicBoard:
            def __init__(self):
                self.delivered = {}
                self.records = [1]

            def view(self, draft, menu, remaining):
                return dict(choices=[dict(id=0)], outline=[])

            def preview(self, action):
                return {}

            def advance(self, action, called=None):
                if called != ():
                    raise AssertionError("preview may not solicit new work")
                self.delivered[0] = True

        live = PublicBoard()
        w = named_world.tutorial(live, "", [SimpleNamespace(method="present")], 4)
        _, o = w.run_forecast((0,), None)
        self.assertEqual(o["new_deliveries"], [0])
        self.assertEqual(live.delivered, {})

    def test_audit_detects_action_replacement(self):
        a = Agent(
            "LATS",
            3,
            Replay(
                {"candidates": [{"pick": [0]}, {"pick": [1]}]}, {"values": [0.1, 0.9]}
            ),
        )
        s = exercise(1)
        chosen = a.act(s)
        step = {"options": 2}
        a.observe({"mark": 1}, step)
        row = dict(mode=a.name, setup=[], log=[step])
        self.assertEqual(inspect_run(3, row)["search_bound"], 1)
        next(x for x in step["events"] if x["event"] == "executed")["ids"] = [
            1 - chosen[0]
        ]
        with self.assertRaisesRegex(ValueError, "action mismatch"):
            inspect_run(3, row)

    def test_audit_requires_planner(self):
        step = {"options": 2}
        a = Agent("ReAct", 3, Replay({"pick": [1]}))
        a.act(exercise())
        a.observe({"mark": 1}, step)
        with self.assertRaisesRegex(ValueError, "PDDL"):
            inspect_run(3, dict(mode="LLM+P", setup=[], log=[step]))

    def test_no_relabel_of_other_grid(self):
        with TemporaryDirectory() as f:
            p = Path(f)
            (p / "Table2.csv").write_text(
                "Backbone,Controller,"
                + ",".join("m" + str(i) for i in range(9))
                + "\n"
                + "".join("Flash," + m + ",\n" for m in reversed(NAMES))
            )
            with self.assertRaisesRegex(ValueError, "Mismatched Table 2"):
                references(p, p)
