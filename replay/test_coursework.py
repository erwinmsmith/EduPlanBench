"""Offline regression tests. No learner files, API keys or network required."""

import unittest

from eduplan_v3 import engine
from eduplan_v3.coursework import plan, project
from eduplan_v3.coursework.contrasts import BANK, show, validate
from eduplan_v3.coursework.skills import NEED, REF


class CourseTests(unittest.TestCase):
    def test_project(self):
        validate()
        self.assertEqual(len(BANK), 37)
        self.assertEqual(project.goal()[1], [(3, 1)])
        for k in plan.ORDER:
            self.assertTrue(project.useful(k, project.minimal(k)))
            self.assertTrue(set(NEED[k]) <= set(plan.prerequisites(k)))
        self.assertEqual(
            set(plan.public_order(engine.public_problem(plan.task()))), set(plan.ORDER)
        )

    def test_ties_and_cold_start(self):
        visible, held = plan.split(
            [(1, 5824716, 1), (2, 5824726, 0), (2, 5824747, 1), (2, 5824828, 0)]
        )
        self.assertEqual(visible, [(1, 5824716, 1), (2, 5824828, 0)])
        self.assertEqual(len(held), 2)

    def test_hidden_mark_invariance(self):
        visible = [(1, 5824729, 0), (2, 5824747, 0)]
        old = plan.future_check(visible, [(2, 5824747, 0)], "history", {})
        new = plan.future_check(visible, [(2, 5824747, 1)], "history", {})
        self.assertEqual(old["ready_incorrect"], new["ready_correct"])
        self.assertEqual(old["ready_incorrect"], 0)

    def test_demonstration_must_distinguish(self):
        self.assertFalse(plan.can_show(5824747, 5824729))
        self.assertTrue(plan.can_show(5824747, 5824747))
        self.assertTrue(plan.can_show(5824788, 5824729))
        self.assertIsNone(show(5824747, 5824783))

    def test_partial_and_valid_transition(self):
        t = plan.task()
        state = engine.launch(t, 30)
        i = plan.ORDER.index("logic")
        self.assertEqual(plan.execute(t, state, i, [], {5824747})[0], "needs_example")
        self.assertEqual(state["progress"], 0)
        self.assertNotIn("logic", state["evidence"])
        self.assertEqual(plan.execute(t, state, i, [5824747], {5824747})[0], "progress")
        self.assertEqual(
            plan.execute(t, state, i, [5824747], {5824747})[0], "duplicate"
        )
        self.assertEqual(state["progress"], 1 / len(plan.ORDER))

    def test_graph_guards(self):
        t = plan.task()
        state = engine.launch(t, 30)
        idx = plan.ORDER.index("sort")
        self.assertEqual(plan.execute(t, state, idx, [], set())[0], "prerequisite")
        self.assertEqual(plan.execute(t, state, 0, ["SELECT 1"], set())[0], "invalid")
        self.assertEqual(state["progress"], 0)

    def test_fixed_and_compressed_controls(self):
        rows = [(i, q, 0) for i, q in enumerate(sorted(REF))]
        for method in ("fixed", "fixed_skip", "summary", "history"):
            result = plan.workbook(rows, method, {})
            self.assertEqual(result["unaddressed"], 0)
        self.assertEqual(plan.plan(rows, "summary", {}), plan.plan(rows, "history", {}))

    def test_inventory_does_not_cross_learners(self):
        a = (1, 5824729, 0)
        b = (2, 5824788, 0)
        self.assertEqual(plan.stream([a, b], "inventory")["issued"], 1)
        self.assertEqual(plan.stream([a, b], "no_inventory")["issued"], 2)
        self.assertEqual(plan.stream([b], "inventory")["issued"], 1)

    def test_latest_assignment_uses_actual_assignment(self):
        a, b, c = 5824729, 5824747, 5824788
        self.assertEqual(
            plan.memory(
                [(1, a, 0), (2, b, 1), (3, c, 0)], "current", {a: 1, b: 2, c: 2}
            ),
            {c},
        )

    def test_feedback_repair_stays_in_t1(self):
        rows = [(1, 5824747, 0), (2, 5824788, 1)]
        result = plan.workbook(rows, "current", {5824747: 1, 5824788: 2})
        self.assertEqual(result["first_valid"], 0)
        self.assertEqual(result["extra_reviews"], 1)
        self.assertEqual(result["final_stage_count"], len(plan.ORDER))


if __name__ == "__main__":
    unittest.main()
