"""Synthetic teacher plans, private marking and blinded quantity readings."""

import json
import unittest
from copy import deepcopy
from fractions import Fraction

from teaching_pilot.board_actor import align, options, requested, teach, update
from teaching_pilot.board_goals import interpret, prompt, vocabulary
from teaching_pilot.board_language import redact
from teaching_pilot.board_notebook import notebook, remember
from teaching_pilot.board_plan import compile_plan, drafting
from teaching_pilot.board_routes import alternatives, coverage
from teaching_pilot.board_study import grade
from teaching_pilot.workshop_actor import request
from teaching_pilot.workshop_public import classroom, visible
from teaching_pilot.workshop_records import timeline
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_tutorial_class import lesson


def plan(*formulas):
    return {
        "steps": [
            {"name": name, "formula": formula}
            for name, formula in zip(
                ("after delivery", "after sale", "both stores", "all groups"), formulas
            )
        ]
    }


OUTLINE = plan("12+3", "s1-5")


class Reader:
    def __init__(self, pick=0, wait=False):
        self.calls = []
        self.pick = pick
        self.wait = wait

    def query(self, role, batch):
        result = []
        for info in batch:
            self.calls.append((role, deepcopy(info)))
            if role == "outline":
                data = OUTLINE
            elif role == "meaning":
                data = {"pick": self.pick}
            elif self.wait and info["time"] == 1:
                data = {"pass": True}
            else:
                data = {"pick": 0}
            result.append((request(role, info)[0], data))
        return result


class BoardPlan(unittest.TestCase):
    def test_aliases_link_actual_steps_and_preserve_precision(self):
        p = compile_plan(plan("12", "s1+3", "s2", "s3*0.1"))
        self.assertEqual(p.parents, ((), (0,)))
        self.assertEqual(tuple(p.run()), (15, Fraction(3, 2)))
        self.assertEqual(p.final, 1)
        self.assertEqual(compile_plan({"steps": []}).nodes, ())

    def test_no_code_cycles_unused_work_or_answer_constants(self):
        for formulas in [
            ("s1+1",),
            ("3+2", "2+3"),
            ("3+4", "4"),
            ("42",),
            ("2**5",),
            ("4//2",),
            ("1/0",),
            ("s1()",),
            ("os.system('x')",),
            ("2+2", "s1+1", "s1"),
        ]:
            with self.assertRaises(
                (ValueError, ArithmeticError, SyntaxError), msg=formulas
            ):
                compile_plan(plan(*formulas))

    def test_problem_only_prior_and_no_preview_or_hidden_answer(self):
        view = classroom(lesson([FIRST, LAST]), "unseen")
        reader = Reader()
        [(p, info)] = drafting([view], reader)
        self.assertEqual(reader.calls, [("outline", {"problem": view["problem"]})])
        self.assertEqual(info["first"], info["used"])
        self.assertEqual(len(p.nodes), 2)

    def test_diagnosis_requires_inputs_and_operation(self):
        p = compile_plan(OUTLINE)
        examples = [
            (FIRST[1], (0, "use")),
            (ERROR[1], (0, "recalculate")),
            ("12 * 3 = 36.", (0, "rebuild")),
            ("10+5=15.", None),
        ]
        for text, want in examples:
            self.assertEqual(align(p, visible(text)[0]), want)
        same = compile_plan(plan("12+3", "3+12", "s1+s2"))
        self.assertIsNone(align(same, visible(FIRST[1])[0]))


class Teaching(unittest.TestCase):
    def setUp(self):
        self.plan = compile_plan(OUTLINE)

    def test_number_blind_reader_receives_no_suggested_role_or_future(self):
        self.assertNotRegex(redact("£5.50, 25% of 47; 3 × 9 = 27"), r"\d")
        calls = []
        for end in (LAST, ERROR):
            api = Reader()
            v = classroom(lesson([FIRST, end]), "later problem")
            teach(v, self.plan, api, "flash")
            (role, question), (decision, prompt) = api.calls[:2]
            self.assertEqual((role, decision), ("meaning", "schedule"))
            self.assertEqual(
                set(question),
                {"problem", "quantities", "prompt", "previous", "statement"},
            )
            self.assertEqual(
                [r["meaning"] for r in question.pop("quantities")],
                ["after delivery", "after sale"],
            )
            self.assertNotRegex(json.dumps(question), r"\d")
            self.assertNotIn("later problem", json.dumps(prompt))
            calls.append(api.calls[:2])
        self.assertEqual(*calls)

    def test_defer_and_use_retained_evidence_without_backdating(self):
        topic = lesson([FIRST, WAIT])
        v = classroom(topic, None)
        log = teach(v, self.plan, Reader(wait=True), "flash")
        totals, work, _, _ = grade(topic, timeline(topic), log)
        self.assertEqual((totals["historical"], totals["accepted"]), (1, 1))
        self.assertEqual((work[0]["turn"], work[0]["issued"]), (1, 2))
        self.assertEqual(work[0]["exercise"]["next"], "(x - 5)")
        self.assertEqual(work[0]["worksheet"]["work"], "(12 + 3) = 15")

    def test_retraction_and_correction_replace_old_evidence(self):
        for last in (LAST, ("Check.", "It is not 15.")):
            v = classroom(lesson([FIRST, last]), None)
            self.assertIsNone(
                teach(v, self.plan, Reader(wait=True), "flash")[1]["chosen"]
            )
        topic = lesson([ERROR, FIRST])
        events = teach(classroom(topic, None), self.plan, Reader(wait=True), "flash")
        claim = events[1]["chosen"]["claim"]
        self.assertEqual((claim["turn"], claim["move"]), (2, "use"))
        self.assertEqual(grade(topic, timeline(topic), events)[0]["accepted"], 1)

    def test_all_policies_can_replay_the_same_readings(self):
        v = classroom(lesson([FIRST, WAIT], [FIRST, ERROR]), None)
        results = []
        for policy in ("flash", "due", "latest", "sequence"):
            events = teach(v, self.plan, Reader(), policy)
            results.append([e["read"] for e in events])
        self.assertTrue(all(row == results[0] for row in results))
        self.assertTrue(results[0][0])

    def test_personal_evidence_and_time_in_latest_policy(self):
        v = classroom(lesson([FIRST, WAIT], [WAIT, WAIT]), None)
        belief = {0: ({}, set(), set()), 1: ({}, set(), set())}
        for t, batch in enumerate(v["rounds"], 1):
            for row in batch:
                update(self.plan, belief[row["case"]], {**v, **row}, t)
        self.assertEqual(
            [x["case"] for x in options(self.plan, v, belief, set(), 2)], [0]
        )
        self.assertFalse(options(self.plan, v, belief, set(), 2, True))
        self.assertFalse(options(self.plan, v, belief, {(0, 1)}, 2))

    def test_justification_needs_an_independent_reading_and_is_separate(self):
        v = classroom(lesson([("How is it going?", "I have 15 pens left.")]), None)
        self.assertIsNone(teach(v, self.plan, Reader(pick=1), "flash")[0]["chosen"])
        agreed = teach(v, self.plan, Reader(), "flash")
        self.assertEqual(agreed[0]["chosen"]["activity"], "justify")
        topic = lesson([("How is it going?", "I have 15 pens left.")])
        self.assertEqual(grade(topic, timeline(topic), agreed)[0]["accepted"], 0)

    def test_semantic_disagreement_is_reported_and_cannot_overrule_private_math(self):
        t = lesson([FIRST])
        events = teach(classroom(t, None), self.plan, Reader(pick=1), "flash")
        counts = grade(t, timeline(t), events)[0]
        self.assertEqual((counts["accepted"], counts["meaning_conflicts"]), (1, 1))
        events[0]["chosen"]["material"].update(next="30-x-5", value="10")
        self.assertEqual(grade(t, timeline(t), events)[0]["accepted"], 0)


class NamedGoals(unittest.TestCase):
    def test_names_sorted_after_redaction_no_identical_labels_or_unseen_text(self):
        p = compile_plan(plan("12+3", "s1-5", "s2*2"))
        names = vocabulary(p)
        self.assertEqual([k for _, k in names], [0, 1, 2])
        v = classroom(lesson([FIRST, WAIT, LAST]), "next item")
        r = prompt(v, v["rounds"][0][0], names)
        self.assertEqual(len(r["conversation"]), 1)
        self.assertNotIn("next item", json.dumps(r))
        for item in r["calculations"] + r["quantities"]:
            del item["id"]
        self.assertNotRegex(json.dumps(r), r"\d")
        data = plan("12+3", "s1-5")
        for j, node in enumerate(data["steps"]):
            node["name"] = f"pens after {j}"
        self.assertEqual(vocabulary(compile_plan(data)), [])

    def test_reject_cross_student_id_negative_boolean_or_unbound_goal(self):
        v = classroom(lesson([FIRST]), None)
        row = v["rounds"][0][0]
        names = [("a", 1), ("b", 0)]
        choice = {"work": 0, "source": 1, "target": 0}
        self.assertEqual(
            interpret(choice, row, names), {"work": 0, "source": 0, "target": 1}
        )
        for change in (
            {"work": 1},
            {"work": False},
            {"source": -1},
            {"target": 1},
            {"target": 2},
            {"score": 1},
        ):
            self.assertIsNone(interpret({**choice, **change}, row, names))

    def test_same_operands_do_not_identify_a_role_after_changing_method(self):
        # Duration and rate can be confused when the same numbers recur.
        p = compile_plan(plan("8/4", "s1/4", "8/s2"))
        w = visible("4 * 2 = 8 weeks.")[0]
        self.assertIsNone(align(p, w, require_role=True))
        for index, source in [(1, 1), (0, 0)]:
            self.assertIsNone(
                align(
                    p, w, reading={"work": index, "source": source}, require_role=True
                )
            )
        self.assertEqual(
            align(p, w, reading={"work": 0, "source": 1}, require_role=True),
            (1, "rebuild"),
        )

    def test_explicit_choice_binds_one_of_two_legitimate_directions(self):
        p = compile_plan(plan("12+3", "s1-5", "2*s2"))
        topic = lesson([("What remains?", LAST[1])], extra=True)
        v = classroom(topic, None)
        submissions = {
            (1, 0): {"receipt": "h", "intent": {"work": 0, "source": 1, "target": 2}}
        }
        for ordered, value in ((False, "20"), (True, "15")):
            events = requested(p, v, submissions, ordered)
            self.assertEqual(events[0]["readings"][0]["available"], [0, 2])
            self.assertEqual(events[0]["chosen"]["material"]["value"], value)
            totals = grade(topic, timeline(topic), events)[0]
            self.assertEqual(totals["accepted_with_choice"], 1)
            self.assertEqual(totals["accepted_nonfirst"], int(not ordered))
        counts = coverage([topic])["availability"]
        self.assertEqual(counts["same_claim_targets"]["questions"], 1)
        self.assertEqual(counts["same_target_programs"]["questions"], 0)

    def test_unavailable_goal_never_becomes_a_different_application(self):
        p = compile_plan(plan("12+3", "s1-5", "s2*2"))
        v = classroom(lesson([FIRST], extra=True), None)
        submissions = {
            (1, 0): {"receipt": "h", "intent": {"work": 0, "source": 0, "target": 2}}
        }
        self.assertIsNone(requested(p, v, submissions)[0]["chosen"])
        self.assertIsNone(notebook(p, v, submissions, "notebook")[0]["chosen"])
        self.assertEqual(
            notebook(p, v, submissions, "curriculum")[0]["chosen"]["target"], 1
        )

    def test_new_objective_can_use_an_earlier_submission_only_for_that_learner(self):
        p = compile_plan(plan("12+3", "s1-5", "s2*2"))
        unrelated = ("Check again.", "2 + 5 = 7.")
        topic = lesson([FIRST, unrelated], [WAIT, unrelated], extra=True)
        v = classroom(topic, None)
        submissions = {
            (2, i): {"receipt": "h", "intent": {"work": 0, "source": 0, "target": 1}}
            for i in range(2)
        }
        actual = notebook(p, v, submissions, "notebook")
        self.assertEqual(actual[1]["count"], 1)
        self.assertEqual(actual[1]["chosen"]["case"], 0)
        self.assertEqual(grade(topic, timeline(topic), actual)[0]["recovered"], 1)
        self.assertIsNone(notebook(p, v, submissions, "snapshot")[1]["chosen"])

    def test_subtotal_is_reversible_and_retraction_removes_it(self):
        p = compile_plan(plan("60-15-25"))
        archive = {}
        reply = "15 + 25 = 40."
        remember(
            p,
            archive,
            {"history": [("What was given?", reply)], "work": visible(reply)},
            1,
        )
        self.assertEqual(next(iter(archive.values()))[1]["next"], "(60 - x)")
        remember(p, archive, {"history": [("Really?", "It is not 40.")], "work": []}, 2)
        self.assertFalse(archive)

    def test_duplicate_reference_is_not_a_second_path(self):
        t = lesson([FIRST])
        [o] = timeline(t)[1]
        self.assertFalse(alternatives([o, o])["learner_routes"])


if __name__ == "__main__":
    unittest.main()
