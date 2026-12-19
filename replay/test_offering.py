"""Focused checks on real assignment boundaries and learner-visible decisions."""

import itertools
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from eduplan_v3.offering.audit import horizon, memory, section_cases
from eduplan_v3.offering.core import (
    Batch,
    Snapshot,
    Term,
    batches,
    evidence,
    joint,
    released,
)
from eduplan_v3.offering.feedback import first_checks, respond
from eduplan_v3.offering.source import (
    Resolver,
    exercise_index,
    forms,
    panels,
    project,
    registrations,
    signature,
    waves,
)
from eduplan_v3.offering.teachers import case_only, catalog_reviews, replan, scan
from eduplan_v3.transfer.core import Action, Route
from eduplan_v3.transfer.experiment import fixed
from eduplan_v3.transfer.integrated import certificate
from test_transfer import fixture


class AssignmentIdentity(unittest.TestCase):
    def setUp(self):
        self.open = datetime.fromisoformat("2020-01-02")
        self.reg = registrations(([1], ["2020-01-01 00:00:00"]))
        self.owners = {"listed": {("C_1", 0)}}
        self.inv = {"listed": {1, 2}, "other": {3, 4}}
        self.data = {
            "listed": {1: ("t", "1", "h"), 2: ("t", "1", "z")},
            "other": {3: ("t", "1", "z"), 4: ("t", "1", "h")},
        }

    def test_direct_and_complete_form(self):
        resolver = Resolver(self.owners, self.inv, self.data)
        self.assertEqual(
            resolver.resolve("listed", self.reg, self.open),
            ("direct", ("C_1", 0, "listed")),
        )
        self.assertEqual(
            resolver.resolve("other", self.reg, self.open),
            ("equivalent", ("C_1", 0, "listed")),
        )

    def test_catalog_cannot_override_registered_direct_owner(self):
        self.owners["other"] = {("C_2", 3)}
        resolver = Resolver(self.owners, self.inv, self.data)
        self.assertEqual(
            resolver.resolve("other", self.reg, self.open)[0], "not_enrolled_at_open"
        )

    def test_inventory_multiplicity_and_missing(self):
        for bad in [
            {3: ("t", "1", "h")},
            {3: ("t", "1", "h"), 4: ("t", "1", "h")},
            {3: ("t", "2", "z"), 4: ("t", "1", "h")},
            {3: ("t", "1", None), 4: ("t", "1", "h")},
        ]:
            self.data["other"] = bad
            self.assertIsNone(
                Resolver(self.owners, self.inv, self.data).resolve(
                    "other", self.reg, self.open
                )[1]
            )
        self.assertIsNone(signature({}, set()))

    def test_options_and_key_belong_to_identity(self):
        for field, value in (
            (3, "new"),
            (4, "changed"),
            (5, {"A": "different"}),
            (6, "B"),
        ):
            one = [1, "e", "loc", "title", "body", {"A": "option"}, "A", []]
            two = [2, "f", *one[2:]]
            two[field] = value
            items = forms([one, two], {"e": {1}, "f": {2}}, {})
            self.assertNotEqual(signature(items["e"], {1}), signature(items["f"], {2}))

    def test_ambiguous_slot_and_enrollment(self):
        self.owners["listed"].add(("C_1", 5))
        self.assertEqual(
            Resolver(self.owners, self.inv, self.data).resolve(
                "other", self.reg, self.open
            )[0],
            "ambiguous",
        )
        self.assertFalse(registrations(([1, 1], ["2020-01-01", "2020-01-02"])))
        self.assertFalse(registrations(([1], [])))
        self.assertFalse(registrations(None))
        self.assertIsNone(
            Resolver(self.owners, self.inv, self.data).resolve(
                "listed", self.reg, datetime.fromisoformat("2019-01-01")
            )[1]
        )

    def test_relation_includes_unsubmitted_members(self):
        with TemporaryDirectory() as d:
            file = Path(d) / "relations.txt"
            file.write_text("Ex_1 Pm_1\nEx_2 Pm_2\nEx_2 Pm_3\nEx_3 Pm_3\n")
            m, inv = exercise_index(file, {"Ex_1": set()}, {2, 3})
            self.assertEqual(m, {2: "Ex_2"})
            self.assertEqual(inv, {"Ex_1": {1}, "Ex_2": {2, 3}, "Ex_3": {3}})

    def test_project_distinct_direct_panel_and_same_slot(self):
        resolver = Resolver(self.owners, self.inv, self.data)
        logs = [[("2020-01-02", "Pm_4", 0), ("2020-01-03", "Pm_1", 1)]]
        args = (
            logs,
            {0: ([1], ["2020-01-01"])},
            {4: "other", 1: "listed"},
            resolver,
            ({}, {"C_1": "g"}, {("C_1", "h"): 1}, {"g": {1: 0}}),
            {},
        )
        v = project(*args)
        self.assertEqual(v["stats"]["repeated_slot"], 1)
        self.assertEqual(v["streams"][0]["work"][0]["marks"], [[1, 0]])
        strict = project(*args, direct_only=True)
        self.assertEqual(strict["streams"][0]["work"][0]["marks"], [[1, 1]])

    def test_holdout_blocks_do_not_overlap(self):
        parts = sorted((a, b) for s in panels().values() for a, b, h in s["video"])
        self.assertTrue(all(v[1] < w[0] for v, w in itertools.pairwise(parts)))


class IndependentWork(unittest.TestCase):
    def setUp(self):
        self.book = fixture()
        self.slots = {i: i for i in range(5)}
        self.first = Batch((0,), ((0, 0),))
        self.route = Route(0, "x", "solve")

    def test_overlapping_and_touching_intervals(self):
        rows = [
            {"start": a, "end": b, "slot": i, "marks": [(i, 1)]}
            for i, (a, b) in enumerate([(4, 6), (1, 4), (2, 3), (7, 8)])
        ]
        self.assertEqual([len(r["work"]) for r in waves(rows)], [3, 1])
        self.assertEqual(batches(rows)[0].slots, (0, 1, 2))

    def test_conflicting_attempts(self):
        row = {
            "start": 0,
            "end": 2,
            "slot": 0,
            "marks": [(0, 0), (0, 1), (1, 0), (1, 0)],
        }
        self.assertEqual(batches([row])[0].marks, ((1, 0),))

    def test_same_assignment_cannot_retest_or_anchor(self):
        b = Batch((0, 1), ((0, 0), (1, 1)))
        term = Term(self.book, self.slots, (b,))
        _pos, _s, menu, _ = term.advance(0, Snapshot())
        self.assertFalse(any(1 in tests or a.example == 1 for a, tests in menu.items()))
        self.assertFalse(term.play(fixed("direct"))["checks"])
        with self.assertRaises(ValueError):
            Term(self.book, self.slots, (self.first, self.first))

    def test_hiding_a_solution_cannot_reopen_a_lesson(self):
        state = Snapshot(shown=frozenset({0}))
        state, metrics = released(self.book, state, self.first)
        self.assertFalse(state.errors)
        self.assertEqual(metrics["hidden_errors"], 1)

    def test_first_release_all_marks_and_no_success_cherry_pick(self):
        work = (self.first, Batch((1, 2), ((1, 0), (2, 1))), Batch((3,), ((3, 1),)))
        term = Term(self.book, self.slots, work)
        self.assertEqual(first_checks(term, 0, (1, 2, 3)), (1, ((1, 0), (2, 1))))
        a = Action(self.route)
        self.assertEqual(respond(self.book, 0, a, 1, 0).corrections, (0, 1))
        self.assertEqual(respond(self.book, 0, a, 1, 1).comparison, (1,))
        with self.assertRaises(ValueError):
            respond(self.book, 0, a, 4, 1)

    def test_replan_no_future_and_carryover(self):
        actions = []
        for y in (0, 1):
            work = (self.first, Batch((1,), ((1, y),)))
            term = Term(self.book, self.slots, work)
            _pos, s, m, _d = term.advance(0, Snapshot())
            actions.append(replan(term.book, term.slots, s))
            self.assertIn(actions[-1], m)
            self.assertLessEqual(
                term.play(replan, batch_plan=True)["paired"], term.optimum()[0]
            )
        self.assertEqual(*actions)

    def test_common_plan_may_not_read_future(self):
        b = fixture(3)
        sessions = [
            Term(b, {i: i for i in range(3)}, (self.first, Batch((j,), ((j, 1),))))
            for j in (1, 2)
        ]
        self.assertEqual(sum(s.optimum()[0] for s in sessions), 2)
        self.assertEqual(joint(sessions), 1)
        self.assertEqual(certificate(sessions, 1, "fixed")[:2], (1, 1))

    def test_never_count_one_check_twice(self):
        s = Snapshot(pending=frozenset({((1, 2), True), ((1,), True)}))
        s, delta = released(self.book, s, Batch((1,), ((1, 0),)))
        self.assertEqual(delta["paired"], 1)
        self.assertFalse(s.pending)

    def test_exact_memory_and_static_controller(self):
        empty = Batch((2,), ())
        rows = []
        cat = catalog_reviews(5, lambda p: evidence(self.book, p, 1))
        for y in (1, 0):
            past = (Batch((0,), ((0, y),)), empty)
            opts = evidence(self.book, past, 1)
            self.assertIn(scan(cat, past), opts)
            self.assertIsNone(scan(cat, past[-1:]))
            self.assertEqual(
                case_only(cat, {0}, {("g", 0): Counter({1: 1})}, "g").method,
                "worked_contrast",
            )
            rows.append((past, opts))
        self.assertEqual(memory({"x": rows})["previous"], 1)
        self.assertEqual(memory({"x": rows})["no_grades"], 1)
        self.assertEqual(horizon({"x": rows}), 2)

    def test_same_named_section_and_video_only(self):
        info = {
            "cases": [
                [["unit", "A"], [0], 0],
                [["unit", "A"], [0, 1], 1],
                [["unit", "B"], [0], 2],
                [["unit", "A"], [1], 3],
                [["unit", "A"], [0], 0],
            ]
        }
        earlier = (Batch((0,), ((0, 1),)),)
        self.assertTrue(section_cases(info, earlier, 1))
        for q in (2, 3, 4):
            self.assertFalse(section_cases(info, earlier, q))
