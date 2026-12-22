"""Synthetic checks for the offline full-budget recount."""

import gzip
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import recount_named as audit


class RecountTest(TestCase):
    def test_course_capacity_and_reach_have_different_denominators(self):
        check = {"stage": "check", "mark": 1, "error": "a"}
        transfer = {"stage": "transfer", "mark": 1, "error": "a"}
        steps = [{"actions": [check]}, {"actions": [transfer]}]
        rows = [{"size": 1, "h": 2, "log": steps}, {"size": 0, "h": 0, "log": []}]
        result = audit.recount(1, rows)
        self.assertEqual(result["AUP"], 0.5)
        self.assertEqual(result["End"], 1)
        self.assertEqual(result["Any"], 0.5)
        self.assertEqual(result["Check"], 1)
        self.assertEqual(result["Apply"], 1)

    def test_replacement_recovery_and_early_finish(self):
        row = {
            "size": 2,
            "h": 4,
            "log": [
                {"delivered": [0], "withdrawn": []},
                {"delivered": [1], "withdrawn": [0]},
                {"delivered": [0], "withdrawn": []},
            ],
            "packets": [{"pupil": 0}, {"pupil": 1}],
            "scores": [
                {"student": 1, "independent": 1, "mixed": 0},
                {"student": 0, "independent": 0, "mixed": 1},
            ],
        }
        result = audit.recount(2, [row])
        self.assertEqual(result["End"], 1)
        self.assertEqual(result["AUP"], 0.75)
        for key in ("Own", "AllMath", "Mixed"):
            self.assertEqual(result[key], 0.5)
        row["packets"].pop()
        with self.assertRaisesRegex(ValueError, "handouts"):
            audit.recount(2, [row])

    def test_target_filter_inactive_learners_and_overlapping_pairs(self):
        steps = [
            {"skills": [1, 2], "increment": 0.01},
            {"skills": [2, 1], "increment": 0.01},
            {"skills": [2, 3], "increment": 0.01},
            {"skills": [3], "increment": 0.01},
        ]
        rows = [
            {"size": 2, "h": 4, "log": steps},
            {"size": 1, "h": 0, "log": []},
            {"size": 0, "h": 0, "log": []},
        ]
        result = audit.recount(3, rows)
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["AUG"], 0.625)
        self.assertEqual(result["Gain"], 1)
        self.assertEqual(result["Pos"], 0.5)
        self.assertEqual(result["Joint"], 0.75)
        self.assertEqual(result["Bridge"], 1 / 3)
        self.assertIsNone(audit.recount(3, rows[1:])["Joint"])

    def test_paired_streams_must_have_the_expected_identity(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(audit, "N", {3: 1}):
            root = Path(temp)
            entry = {
                "track": 3,
                "quarter": 4,
                "id": 1,
                "run": {"mode": "CoT", "tape": 0},
            }
            first = audit.filename(root, 4, 3, "CoT", 1, 0)
            first.parent.mkdir(parents=True)
            first.write_bytes(gzip.compress(json.dumps(entry).encode()))
            with self.assertRaises(FileNotFoundError):
                list(audit.runs(root, 3, "CoT"))
            second = audit.filename(root, 4, 3, "CoT", 1, 1)
            second.write_bytes(first.read_bytes())
            with self.assertRaisesRegex(ValueError, "identity"):
                list(audit.runs(root, 3, "CoT"))
            entry["run"]["tape"] = 1
            second.write_bytes(gzip.compress(json.dumps(entry).encode()))
            self.assertEqual(len(list(audit.runs(root, 3, "CoT"))), 2)
