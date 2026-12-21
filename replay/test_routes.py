"""Synthetic tests of classroom timing, example reuse and exact order bounds."""

import itertools
import random
import unittest
from copy import deepcopy

from teaching_pilot.board_plan import compile_plan
from teaching_pilot.route_actor import menu, offers, prompt, shape
from teaching_pilot.route_bounds import limits, precede
from teaching_pilot.route_class import audience, teach
from teaching_pilot.route_class_study import exact
from teaching_pilot.route_examples import build
from teaching_pilot.route_sections import script
from teaching_pilot.route_seminar import catalogue, join, online, solve, verify
from teaching_pilot.route_study import apply_example, assign, prepare, score
from teaching_pilot.workshop_public import classroom
from teaching_pilot.workshop_records import timeline
from test_active_questions import ERROR, FIRST, LAST, WAIT
from test_board import OUTLINE
from test_tutorial_class import lesson


def setup(*rows):
    t = lesson(*rows)
    v = classroom(t, None)
    p = compile_plan(OUTLINE)
    prepare(v)
    return t, v, p, list(offers(p, v, {}))


class Routes(unittest.TestCase):
    def test_no_future_turns_or_solutions(self):
        calls = []
        for last in (LAST, ERROR):
            t, v, p, rows = setup([FIRST, last])
            q = prompt(v, p, menu(rows[0], set(), {}, 1), 1, set())
            self.assertNotIn(t.solution, str(q))
            self.assertNotIn("12 + 3", str(q))
            calls.append(q)
        self.assertEqual(*calls)

    def test_learner_owns_the_cited_calculation(self):
        t, v, p, rows = setup([FIRST], [ERROR], [WAIT])
        slate = menu(rows[0], set(), {}, 1)
        self.assertEqual(len(slate), 2)
        self.assertEqual([x["case"] for x in slate[0]["audience"]], [0, 1])
        self.assertEqual(
            [x["material"]["move"] for x in slate[0]["audience"]],
            ["use", "recalculate"],
        )
        a = assign(v, p, rows, {}, "reach", None)
        book = {}
        counts, items = score(t, timeline(t), a, 0, book)
        self.assertEqual(counts["accepted"], 2)
        self.assertEqual(counts["guided"], 0)
        self.assertEqual(len(book), 1)
        self.assertNotEqual(items[0]["statement"], items[1]["statement"])

    def test_matching_number_cannot_close_target_in_public_planner(self):
        _, _, _, rows = setup([("Do you remember seeing 10?", FIRST[1])])
        self.assertTrue(rows[0])
        _, _, _, rows = setup([("We have 15 - 5 = 10.", FIRST[1])])
        self.assertFalse(rows[0])

    def test_withdrawals_and_fresh_work(self):
        _, _, _, rows = setup([FIRST, WAIT, ("Really?", "It is not 15.")])
        self.assertTrue(menu(rows[1], set(), {}, 2))
        self.assertFalse(menu(rows[1], set(), {}, 2, True))
        self.assertFalse(menu(rows[2], set(), {}, 3))
        self.assertFalse(menu(rows[1], {(0, 1)}, {}, 2))

    def test_consumed_failure_cannot_seed_an_example(self):
        t, v, p, rows = setup([FIRST, WAIT])
        log = assign(v, p, rows, {}, "reach", None)
        self.assertIsNone(log[1]["selection"])
        library = {}
        counts, _ = score(t, {}, log, 0, library)
        self.assertEqual(counts["issued"], 1)
        self.assertFalse(library)

    def test_current_lesson_never_certifies_itself(self):
        t, v, p, rows = setup([FIRST])
        book = {}
        score(t, timeline(t), assign(v, p, rows, book, "reach", None), 0, book)
        self.assertTrue(book)
        with self.assertRaises(ValueError):
            score(t, timeline(t), assign(v, p, rows, book, "reach", None), 0, book)
        earlier = next(iter(book.values()))
        earlier["problem"] = "A different, earlier purchase."
        log = assign(v, p, rows, book, "reach", None)
        counts, _ = score(t, timeline(t), log, 1, book)
        self.assertEqual(counts["guided"], 1)

    def test_template_preserves_operand_roles(self):
        old = {"id": 2, "card": {"next": "12 / x"}}
        self.assertIsNone(apply_example(old, {"next": "x / 5"}))
        self.assertTrue(
            apply_example(old, {"next": "24 / x", "check": "2+2", "value": "6"})
        )

    def test_fixed_choice_really_precedes_visibility_of_the_work(self):
        class Spy:
            def __init__(self):
                self.calls = []

            def query(self, role, batch):
                self.calls.append(batch)
                return [("h", {"pick": 0}) for _ in batch]

        agent = Spy()
        a = {
            "examples": [{"id": 0, "masked_problem": "old", "next": "x-2"}],
            "masked_problem": "now",
            "objective": "stock",
            "names": ["stock", "sold"],
            "source": "sold",
            "work": {},
            "plan": [],
            "problem": "new",
            "reading": {"statement": "learner A"},
        }
        build([a, {**a, "reading": {"statement": "learner B"}}], agent)
        before, pair, after, *other = agent.calls[0]
        self.assertEqual(before, other[0])
        self.assertEqual(pair, other[1])
        self.assertNotEqual(after, other[2])
        self.assertNotIn("source", before)
        self.assertNotIn("statement", pair)
        self.assertNotIn("plan", after)


class Seminar(unittest.TestCase):
    def test_transitive_constraints_survive_an_expired_topic(self):
        a = precede((), 0, {0, 1})
        b = precede(a, 1, {1, 2})
        self.assertIsNone(precede(b, 2, {0, 2}))
        self.assertIn(2, dict(b)[0])

    def test_personal_citations_and_separate_topics(self):
        t, _, _, _ = setup([FIRST, WAIT])
        first = catalogue(t)
        self.assertTrue(first[1])
        self.assertFalse(catalogue(t, True)[1])
        rows = join([first, first])
        self.assertEqual(online(rows)["count"], 2)
        self.assertEqual(solve(rows, True)["count"], 2)

    def test_swapping_urgency_can_require_a_changed_priority(self):
        a, b = ("a",), ("b",)
        slots = [
            {(a, (0, 0, 1)), (b, (1, 0, 1))},
            {(b, (1, 0, 1))},
            {(a, (0, 0, 2)), (b, (1, 0, 2))},
            {(a, (0, 0, 2))},
        ]
        self.assertEqual(solve(slots)["count"], 4)
        ans = solve(slots, True)
        self.assertEqual(ans["count"], 3)
        bad = deepcopy(ans)
        bad["schedule"][0]["recipients"] *= 2
        with self.assertRaises(ValueError):
            verify(slots, bad)

    def test_script_can_wait_or_skip_but_cannot_reverse(self):
        a, b = ("a",), ("b",)
        one = [{(a, (0, 0, 0))}, {(b, (0, 0, 1))}]
        other = [{(b, (0, 0, 0))}, {(a, (0, 0, 1))}]
        self.assertEqual(script([one, other])[0], 3)
        self.assertEqual(script([one + [set()], other + [set()]])[0], 4)
        self.assertEqual(script([[], []]), (0, []))

    def test_one_exercise_per_person_and_no_double_credit(self):
        slots = [{(("a",), (0, 0, 0)), (("a",), (0, 0, 1))}]
        self.assertEqual(solve(slots)["count"], 1)
        self.assertEqual(solve(slots * 3)["count"], 2)
        self.assertEqual(solve([set()])["count"], 0)

    def test_independent_brute_force_schedule(self):
        rng = random.Random(27)
        rules = [("a",), ("b",), ("c",)]

        def best(slots, order, t=0, spent=frozenset()):
            if t == len(slots):
                return len(spent)
            score = best(slots, order, t + 1, spent)
            eligible = [
                m for m in order if any(k == m and e not in spent for k, e in slots[t])
            ]
            if not eligible:
                return score
            proposed = [e for k, e in slots[t] if k == eligible[0] and e not in spent]
            for n in range(1, len(proposed) + 1):
                for targets in itertools.combinations(proposed, n):
                    if len({e[:2] for e in targets}) == n:
                        score = max(
                            score, best(slots, order, t + 1, spent | set(targets))
                        )
            return score

        for _ in range(6):
            slots = [
                {
                    (rng.choice(rules), (0, rng.randrange(2), rng.randrange(2)))
                    for _ in range(4)
                }
                for _ in range(3)
            ]
            self.assertEqual(
                solve(slots, True)["count"],
                max(best(slots, order) for order in itertools.permutations(rules)),
            )

    def test_public_mixed_group_and_private_bounds(self):
        t, _, _, pools = setup([FIRST, WAIT])
        rows = [[{**x, "lesson": j} for x in row for j in range(2)] for row in pools]
        self.assertEqual(len(audience(rows[0], set(), 1)[0]), 2)
        room = {"pools": rows}
        self.assertFalse(teach(room, "size", None)[1]["selected"])
        self.assertEqual(
            exact(room, [t, t], [timeline(t), timeline(t)]), {"free": 2, "fixed": 2}
        )
        self.assertEqual(
            limits(t, timeline(t), pools), {"free": 1, "written": 1, "priority": 1}
        )
        a, b = map(deepcopy, rows[0])
        b["material"]["next"] = "5-x"
        self.assertNotEqual(shape(a), shape(b))


if __name__ == "__main__":
    unittest.main()
