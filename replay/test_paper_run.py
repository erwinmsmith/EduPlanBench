"""Synthetic coverage for the joint study. No network and no research records."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from teaching_pilot.course_practice import Term, teach_term
from teaching_pilot.paper_api import Ledger, ask_action, ask_order
from teaching_pilot.paper_bank import shorten, steps
from teaching_pilot.paper_course import play
from teaching_pilot.paper_review import recent
from teaching_pilot.paper_run import CONTROLLERS
from teaching_pilot.paper_tables import adjust, load, measure, paired
from teaching_pilot.workshop_actor import parse
from test_lesson_returns import demo_kernel, part


class PaperProtocol(unittest.TestCase):
    def test_cutoff_preserves_intervening_empty_batches(self):
        d = {"history": [[], [(1, 0)], [], [(2, 1)], [(3, 0)], [(4, 1)]], "capacity": 3}
        a = shorten(1, d, 2)
        self.assertEqual(a["history"], d["history"][:4])
        self.assertEqual(a["capacity"], 3)
        self.assertEqual([steps(5, q) for q in range(1, 5)], [2, 3, 4, 5])
        with self.assertRaises(ValueError):
            steps(5, 5)

    def test_recent_keeps_batch_ties_per_sign(self):
        c = SimpleNamespace(
            days={1: 0, 2: 1, 3: 2, 4: 2, 5: 3}, initial={"a": [1, 2, 3, 4, 5]}
        )
        self.assertEqual(recent(c, {1: 0, 2: 1, 3: 0, 4: 0}), {2: 1, 3: 0, 4: 0})

    def test_missing_receipt_stops(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch("teaching_pilot.paper_api.complete") as complete,
        ):
            ledger = Ledger(Path(td) / "offline")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                ledger.ask("example", "example", {})
            complete.assert_not_called()

    def test_cache_replays_exact_request_only(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch("teaching_pilot.paper_api.complete") as complete,
        ):
            complete.side_effect = lambda _, job: {
                "key": job[0],
                "model": "deepseek-flash",
                "answer": '{"pick":0}',
            }
            f = Path(td) / "requests"
            l = Ledger(f, "unused", 1)
            x = l.ask("role", "task", {"view": 1})
            self.assertEqual(Ledger(f).ask("role", "task", {"view": 1}), x)
            with self.assertRaises(RuntimeError):
                l.ask("role", "task", {"view": 2})
            self.assertNotIn("unused", f.read_text())
            self.assertEqual(complete.call_count, 1)

    def test_non_integer_and_duplicate(self):
        self.assertEqual(parse('{"pick":0,"pick":1}'), {})
        for v in [True, -1, 2, "0", 0.0]:
            api = Mock()
            api.ask.return_value = ("k", {"pick": v})
            self.assertIsNone(ask_action(api, 2, {"choices": [{}, {}]}, "task")[0])

    def test_partial_and_forced(self):
        api = Mock()
        api.ask.return_value = ("k", {"order": [2, True, 2, 99]})
        self.assertEqual(
            ask_order(api, 2, [{}, {}, {}], {}), ([2, 0, 1], "k", "partial")
        )
        self.assertEqual(ask_order(api, 1, [{}], {}), ([0], None, "forced"))
        self.assertEqual(api.ask.call_count, 1)

    def test_trajectory_uses_terminal_padding(self):
        r = {
            "size": 1,
            "h": 4,
            "log": [{"count": 0, "key": None}, {"count": 1, "key": None}],
            "scores": [
                dict.fromkeys(
                    [
                        "student",
                        "independent",
                        "mixed",
                        "complete",
                        "multistage",
                        "earlier",
                        "assisted",
                        "guided",
                        "endpoint",
                    ],
                    1,
                )
            ],
        }
        self.assertEqual(measure(2, r)[0], (0.75, 1, 1, 1))

    def test_absence_of_assessment_is_distinct_from_inactivity(self):
        r = {"size": 0, "h": 0, "log": []}
        self.assertIsNone(measure(3, r)[0])
        self.assertEqual(measure(3, dict(r, size=2))[0], (0, 0, 0, 1))

    def test_all_teachers_ignore_sealed_forms(self):
        left = part(1)
        right = replace(left, grade=1 - left.grade)
        api = Mock()
        api.ask.return_value = ("key", {"pick": 0})
        for m in CONTROLLERS:
            a, b = [
                play(Term([p], demo_kernel()), [0, 1], m, api, 19, 0)
                for p in (left, right)
            ]
            self.assertEqual(
                [e["item"] for e in a["log"]], [e["item"] for e in b["log"]]
            )
            self.assertAlmostEqual(a["log"][-1]["count"], -b["log"][-1]["count"])
        for args, _ in api.ask.call_args_list:
            view = json.dumps(args[2])
            self.assertNotIn("grade", view)
            self.assertNotIn("exams", view)

    def test_cursor_groups_cannot_overlap_after_increment(self):
        t = Term([part(1)], demo_kernel())
        # The second trajectory starts the second date with a fresh solo
        # queue while the first trajectory is already using its second item.
        with patch(
            "teaching_pilot.course_practice.candidates",
            side_effect=[np.eye(2), np.array([[1.0, 0.0], [1.0, 0.0]])],
        ):
            a = teach_term(t, 2, 1, "adaptive")
        np.testing.assert_array_equal(a["path"], [[1, 3], [2, 1]])

    def test_missing_roster_is_detected(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            list(load(Path(td), 4, 3, CONTROLLERS, 1))

    def test_cluster_contrasts_and_holm(self):
        a = {1: [2, 3], 2: [0, 1]}
        b = {1: [1, 3], 2: [0, 1]}
        self.assertEqual(paired(a, b)[:2], [2, 0.25])
        self.assertEqual(paired(a, a)[-1], 1.0)
        f = [[0.04], [0.01], [0.03]]
        adjust(f)
        self.assertEqual([v[-1] for v in f], [0.06, 0.03, 0.06])


if __name__ == "__main__":
    unittest.main()
