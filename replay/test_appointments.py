"""Synthetic appointments and exact scheduling checks. No network or data files."""

import unittest
from copy import deepcopy
from itertools import product

from teaching_pilot.appointment_actor import conduct, observe, visits
from teaching_pilot.appointment_choices import clinic
from teaching_pilot.appointment_curriculum import curriculum
from teaching_pilot.appointment_plans import Calendar, histories
from teaching_pilot.appointment_study import grade
from teaching_pilot.board_plan import compile_plan
from teaching_pilot.derivations import same
from teaching_pilot.workshop_actor import inspect_card
from teaching_pilot.workshop_math import expression
from teaching_pilot.workshop_public import classroom, visible
from teaching_pilot.workshop_records import check, timeline
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_board import plan
from test_tutorial_class import lesson


class Visits(unittest.TestCase):
    def setUp(self):
        self.topic = lesson([FIRST, WAIT, WAIT], [FIRST, LAST, WAIT], extra=True)
        self.view = classroom(self.topic, None)
        self.plan = compile_plan(plan("12+3", "s1-5", "s2*2"))
        self.record = visits(self.view, self.plan, 0)
        self.frames = timeline(self.topic, composed=True)

    def test_earlier_worksheet_used_with_same_citation(self):
        scores = grade(self.topic, 0, self.record, self.frames)
        self.assertEqual(
            [s["status"] for s in scores], ["observe", "accepted", "accepted"]
        )
        form = scores[2]["work"]["worksheet"]
        self.assertEqual(form["take_result_from_visit"], 2)
        self.assertEqual(form["application"], "(y * 2)")
        for fake in [
            {"previous": 1},
            {"previous": 3},
            {"apply": "y+10"},
            {"apply": "x*2"},
        ]:
            r = deepcopy(self.record)
            r[2]["exercise"].update(fake)
            with self.assertRaises(ValueError):
                grade(self.topic, 0, r, self.frames)
        direct = visits(self.view, self.plan, 0, handoff=False)
        self.assertNotIn("previous", direct[-1]["exercise"])
        self.assertEqual(
            grade(self.topic, 0, direct, self.frames)[2]["status"], "accepted"
        )

    def test_no_backdating_repetition_or_future_preview(self):
        for entry in [self.record[1], self.record[2]]:
            r = deepcopy(self.record)
            r[0]["exercise"] = entry["exercise"]
            with self.assertRaises(ValueError):
                grade(self.topic, 0, r, self.frames)
        r = deepcopy(self.record)
        r[2]["exercise"] = r[1]["exercise"]
        with self.assertRaises(ValueError):
            grade(self.topic, 0, r, self.frames)
        other = visits(self.view, self.plan, 1)

        def prefix(r):
            return observe([self.topic.question], [r], [1], 2)

        self.assertEqual(prefix(self.record), prefix(other))
        self.assertNotIn("15", str(prefix(other)))
        self.assertNotIn("finished", str(prefix(other)))
        self.assertNotIn("status", str(prefix(other)))
        self.assertNotIn("target", str(prefix(other)))

    def test_booking_one_pupil_does_not_reveal_the_other(self):
        short = self.record[:1]
        log = conduct(["A", "B"], [short, self.record], 4, "order")
        self.assertEqual([e["visit"] for e in log], [1, 1, 2, 3])
        self.assertEqual(
            observe(["A", "B"], [short, self.record], [1, 0], 1)["appointments"][0][
                "completed"
            ],
            [],
        )

    def test_agent_selects_an_objective_and_changes_later_materials(self):
        def run(mode):
            return clinic([self.view], [self.plan], [0], 3, mode)

        a, first = run("forward")
        b, second = run("final")
        self.assertEqual(a[1]["own_goals"], 2)
        self.assertEqual(a[2]["new_goals"], 0)
        self.assertEqual(a[2]["new_routes"], 1)
        self.assertEqual(b[2]["new_routes"], 0)
        self.assertIn("previous", first[0][2]["exercise"])
        self.assertNotIn("previous", second[0][2]["exercise"])
        for record in [first[0], second[0]]:
            scores = grade(self.topic, 0, record, self.frames)
            self.assertEqual(
                sorted(s["work"]["to"] for s in scores if "work" in s), [1, 2]
            )

    def test_waiting_does_not_create_new_routes(self):
        class Listen:
            def __init__(self):
                self.seen = []

            def query(self, role, messages):
                self.seen.append((role, deepcopy(messages[0])))
                return [("fake", {"pick": 0})]

        teacher = Listen()
        log, records = clinic([self.view], [self.plan], [0], 3, "flash", teacher)
        self.assertEqual([e["new_routes"] for e in log], [0, 2, 0])
        self.assertTrue(all(e["exercise"] is None for e in records[0]))
        self.assertNotIn("correct", str(teacher.seen))
        self.assertNotIn("12", str(teacher.seen))
        self.assertNotIn("roster", str(teacher.seen))
        self.assertEqual(teacher.seen[0][1]["pupils"][0]["history"], [])

    def test_latest_citation_expires_even_if_old_work_is_still_teachable(self):
        _, rows = clinic([self.view], [self.plan], [0], 3, "latest")
        self.assertIsNotNone(rows[0][1]["exercise"])
        self.assertIsNone(rows[0][2]["exercise"])

    def test_reference_does_not_expose_answers(self):
        r, s = curriculum([self.topic], grade)
        self.assertTrue(all(e["preview"] is None for row in r[0] for e in row))
        self.assertEqual(s[0][0][0]["status"], "observe")
        self.assertEqual(s[0][0][1]["status"], "accepted")
        self.assertTrue(
            all(
                "accepted" not in obs for row in histories(r[0], s[0]) for obs, _ in row
            )
        )

    def test_source_must_remain_live(self):
        t = lesson([ERROR, FIRST, WAIT])
        card = visits(classroom(t, None), compile_plan(plan("12+3", "s1-5")), 0)[1][
            "exercise"
        ]["material"]
        frames = timeline(t, composed=True)
        self.assertEqual(card["move"], "recalculate")
        proposal = {"turn": 1, "case": 0, "card": card}
        self.assertEqual(check(t, frames[1], proposal, composed=True)[1], "accepted")
        self.assertEqual(
            check(t, frames.get(2, ()), proposal, composed=True)[1], "no_live_link"
        )

    def test_any_verified_application_but_no_matching_by_value(self):
        proposal = {
            "case": 0,
            "turn": 1,
            "card": self.record[2]["exercise"]["material"].copy(),
        }
        for program in ["(x-5)*2", "2*x-5*2", "(x-5)/0.5"]:
            proposal["card"]["next"] = program
            self.assertEqual(
                check(self.topic, self.frames[1], proposal, composed=True)[0].target, 2
            )
        self.assertIsNone(check(self.topic, timeline(self.topic)[1], proposal)[0])
        for program in ["20+0*x", "x+5", "(x-5)*2+8-8", "x*2-10", "(x-5)*2*1"]:
            proposal["card"]["next"] = program
            self.assertIsNone(
                check(self.topic, self.frames[1], proposal, composed=True)[0]
            )
        proposal["card"].update(next="(x-5)*2", check="13+2")
        self.assertIsNone(check(self.topic, self.frames[1], proposal, composed=True)[0])
        proposal["card"].update(check="3+12", ask="The answer is 20.")
        self.assertEqual(
            check(self.topic, self.frames[1], proposal, composed=True)[1],
            "disclosed_amount",
        )

    def test_repeated_x_allowed_only_with_distribution_proof(self):
        self.assertTrue(same(expression("x*4+x*7"), expression("x*(4+7)")))
        self.assertFalse(same(expression("x*11"), expression("x*(4+7)")))
        card = dict(self.record[1]["exercise"]["material"], next="x*4+x*7", value="165")
        self.assertNotEqual(inspect_card(card, visible(FIRST[1])), "ready")
        self.assertEqual(inspect_card(card, visible(FIRST[1]), composed=True), "ready")
        self.assertFalse(same(expression("x-x+15"), expression("x*1")))

    def test_student_grouping_can_differ_from_the_graph(self):
        t = lesson([("How many remain?", "12 + 3 - 5 = 10."), WAIT], extra=True)
        card = {
            "id": 0,
            "move": "use",
            "check": "(3+12)-5",
            "next": "x*2",
            "ask": "Both stores?",
            "value": "20",
        }
        hit, why = check(
            t,
            timeline(t, composed=True)[1],
            {"case": 0, "turn": 1, "card": card},
            composed=True,
        )
        self.assertEqual(why, "accepted")
        self.assertEqual((hit.start, hit.target), (1, 2))


def exhaustive(pupils, skip):
    """Tiny independent oracle. Enumerate actual worlds, scripts, and stopping decisions."""
    worlds = tuple(product(*pupils))
    h = max(len(r) for variants in pupils for r in variants)
    ids = range(len(pupils))

    def play(group, used, time, script, revise):
        if not time:
            return 0
        if not script:
            return optimize(group, used, time, False) if revise else 0
        j = script[0]
        if used[j] >= len(group[0][j]):
            return play(group, used, time - int(not skip), script[1:], revise)
        buckets = {}
        total = 0
        for w in group:
            obs, reward = w[j][used[j]]
            buckets.setdefault((obs, len(w[j]) == used[j] + 1), []).append(w)
            total += reward
        next_used = used[:j] + (used[j] + 1,) + used[j + 1 :]
        return total + sum(
            max(
                play(batch, next_used, time - 1, script[1:], revise),
                optimize(batch, next_used, time - 1, False) if revise else 0,
            )
            for batch in buckets.values()
        )

    def optimize(group, used, time, revise):
        if not time:
            return 0
        length = (
            sum(max(len(w[j]) for w in group) - used[j] for j in ids) if skip else time
        )
        return max(
            play(group, used, time, s, revise) for s in product(ids, repeat=length)
        )

    return tuple(
        optimize(worlds, (0,) * len(pupils), h, change) for change in (False, True)
    )


class Scheduling(unittest.TestCase):
    def test_multiple_updates_against_exhaustive_one_change_oracle(self):
        patterns = [["0000", "0110", "0000", "0101"], ["0000", "0111", "0000", "0100"]]
        rows = [
            [
                [(i if k else i // 2, int(bit)) for k, bit in enumerate(word)]
                for i, word in enumerate(variants)
            ]
            for variants in patterns
        ]
        counts = Calendar(rows).report()["counts"]
        self.assertEqual(exhaustive(rows, False), (16, 22))
        self.assertEqual((counts["fixed"], counts["once"]), (16, 22))
        self.assertEqual(counts["skip_once"], 22)
        self.assertEqual(counts["ongoing"], 23)

    def test_end_of_record_must_be_observable(self):
        with self.assertRaisesRegex(ValueError, "departures"):
            Calendar([[[("start", 0), ("finish", 1)], [("start", 0)]]])

    def test_free_departures_and_conditional_switch_against_all_calendars(self):
        pupils = [
            [[("left", 0)], [("a", 0), ("b", 1), ("end", 1)]],
            [[("c", 0), ("end", 1)], [("d", 0), ("end", 0)]],
        ]
        scores = Calendar(pupils).report()["counts"]
        self.assertGreater(scores["skip"], scores["fixed"])
        self.assertEqual((scores["fixed"], scores["once"]), exhaustive(pupils, False))
        self.assertEqual(
            (scores["skip"], scores["skip_once"]), exhaustive(pupils, True)
        )

    def test_hidden_reward_cannot_split_the_posterior(self):
        def pupil(reveal):
            return [[(str(i) if reveal else "same", 0), ("end", i)] for i in [0, 1]]

        other = [[("waiting", 0), ("busy", 0), ("end", 0)]]

        def value(reveal):
            return Calendar([pupil(reveal), pupil(reveal), other]).report()["counts"]

        self.assertEqual(value(False)["ongoing"], 2)
        self.assertEqual(value(True)["ongoing"], 3)
        self.assertEqual(value(True)["fixed"], 2)
        self.assertEqual(value(True)["once"], 3)
