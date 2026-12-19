"""Synthetic invariants. No files, network, credentials or real learners required."""

import unittest
from itertools import product

import numpy as np
import pandas as pd

import curriculum
import evaluate
import math_trial as math
import programming as prog


class Decisions(unittest.TestCase):
    def test_no_return_or_incomplete_retest(self):
        a = prog.retest({"a", "b"}, {"a": "passed"})
        self.assertEqual((a["success"], a["upper"], a["partial"]), (0, 1, 0.5))
        self.assertTrue(np.isnan(a["conditional"]))
        self.assertEqual(prog.retest({"a"}, {})["success"], 0)
        self.assertEqual(prog.retest({"a", "b"}, {"a": "failed"})["upper"], 0)

    def test_compressed_control_exhaustively(self):
        for early, late in product([False, True], repeat=2):
            result = prog.policy([(1, early), (2, late)])
            self.assertEqual(result["both"], result["note"])
            self.assertEqual(result["last"] != result["both"], early and not late)

    def test_use_first_real_delivery_and_next_return_only(self):
        def attempt(mark, hint=False):
            return pd.DataFrame(
                {"test_name": ["a"], "delivered": [hint], "status": [mark]}
            )

        events = [
            (0, attempt("failed")),
            (1, attempt("failed", True)),
            (2, attempt("failed")),
            (3, attempt("passed")),
        ]
        self.assertFalse(prog.earlier_success(events))
        self.assertTrue(prog.earlier_success(events[:2] + events[-1:]))

    def test_missed_followup(self):
        result = curriculum.followup([], {"x", "y"})
        self.assertEqual(
            (result["success"], result["upper"], result["seen"]), (0, 1, 0)
        )

    def test_wrong_rotation_rejected(self):
        rows = pd.DataFrame(
            {
                "student_id": [1, 1],
                "time": [1, 2],
                "lab": ["lab05", "lab06"],
                "test_name": ["x", "y"],
                "exp_group": [1, 1],
                "delivered": [False, True],
            }
        )
        with self.assertRaisesRegex(ValueError, "Sequence"):
            curriculum.cohort(rows)

    def test_assignment_not_delivery(self):
        x = pd.DataFrame(
            {
                "student_id": [1, 1],
                "lab": ["lab05", "lab05"],
                "time": [1, 2],
                "exp_group": [2, 2],
                "delivered": [False, False],
                "status": ["failed", "passed"],
                "test_name": ["x", "x"],
            }
        )
        d, _ = prog.episodes(x)
        self.assertEqual(
            (d.arm.iloc[0], d.delivered.iloc[0], d.success.iloc[0]), (2, 0, 1)
        )


class Chronology(unittest.TestCase):
    def test_no_guide_overlap_or_target(self):
        x = pd.DataFrame(
            {
                "user_id": ["u"] * 7,
                "psa_id": ["old"] * 6 + [math.TARGET],
                "assignment_id": [1, 2, 2, 3, 4, 5, 6],
                "problem_id": [1, 2, 3, 1505320, 1641490, 4, 5],
                "section_names": ["posttest"] * 7,
                "problem_log_id": range(7),
                "end": [1, 2, 11, 3, 4, 10, 5],
            }
        )
        info = pd.DataFrame({"start": [10]}, index=["u"])
        self.assertEqual(math.prior_events(x, info).problem_id.tolist(), [1])

    def test_first_branch_and_first_record_only(self):
        x = pd.DataFrame(
            {
                "user_id": ["u"] * 6,
                "teacher_id": ["t"] * 6,
                "psa_id": [math.TARGET] * 6,
                "assignment_id": [1, 1, 1, 1, 1, 2],
                "academic_year": [math.YEARS[0]] * 6,
                "problem_id": [
                    math.GATE,
                    1356358,
                    math.POST[0],
                    math.POST[0],
                    1356360,
                    math.POST[1],
                ],
                "section_names": ["record"] * 6,
                "pass_check": [True] + [False] * 5,
                "independent": [0, 0, 0, 1, 0, 1],
                "continuous_score": [0, 0, 0, 1, 0, 1],
                "problem_log_id": range(6),
                "start": pd.date_range("2020-01-01", periods=6),
            }
        )
        x["end"] = x.start + pd.Timedelta(minutes=1)
        info, flow = math.targets(x)
        self.assertEqual(
            (info.arm.iloc[0], info.success.iloc[0], info.upper.iloc[0]), (1, 0, 0.5)
        )
        self.assertEqual(flow["conflicting_pages"], 1)
        x.loc[0, "pass_check"] = False
        self.assertEqual(math.targets(x)[1]["eligible"], 0)

    def test_no_cross_assignment_transitions(self):
        x = pd.DataFrame(
            {
                "user_id": ["u"] * 4,
                "assignment_id": [1, 2, 2, 2],
                "independent": [0, 1, 0, 1],
                "helped": [1, 0, 1, 0],
                "start": [1, 3, 5, 7],
                "end": [2, 4, 6, 8],
            }
        )
        row = math.summarize(x).iloc[0]
        self.assertEqual((row.errors, row.recovery, row.regression), (1, 1, 1))

    def test_no_future_predictors(self):
        cols = math.FEATURES["transitions"]
        train = pd.DataFrame(np.ones((6, len(cols))), columns=cols)
        train["success"] = [0, 0, 1, 1, 0, 0]
        train["arm"] = [0, 0, 1, 1, 2, 2]
        d = math.decide(train, train[cols])
        self.assertTrue(d.pool.eq(1).all())
        self.assertEqual(
            set(cols)
            & {"arm", "success", "cluster", "teacher_id", "complete", "closed"},
            set(),
        )


class Estimation(unittest.TestCase):
    def test_replay_unequal_probabilities(self):
        a = np.array([0, 0, 0, 1, 1, 2])
        y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        for j in range(3):
            v, inf = evaluate.replay(a, y, np.full(len(a), j))
            self.assertAlmostEqual(v, y[a == j].mean())
            self.assertAlmostEqual(inf.sum(), 0)
        q = np.array([0, 1, 2, 1, 0, 2])
        mix, _ = evaluate.replay(a, y, q, True)
        self.assertAlmostEqual(mix, (2 / 3 + 1 / 2) / 3)
        with self.assertRaises(ValueError):
            evaluate.replay(a[:4], y[:4], q[:4])
        with self.assertRaises(ValueError):
            evaluate.replay(a, y, (a + 1) % 3)

    def test_bounds_account_for_shared_missing_records(self):
        x = pd.DataFrame(
            {
                "arm": [0, 1, 2, 0, 1, 2],
                "period": ["a"] * 6,
                "cluster": range(6),
                "success": [0.0] * 6,
                "upper": [1.0] * 6,
                "p": [0, 1, 2, 1, 1, 0],
            }
        )
        _, delta = evaluate.compare(
            x, ["x", "y", "z"], ["p"], [("p", "p"), ("p", "x")], "p"
        )
        self.assertEqual(delta[0]["missing_high"], 0)
        self.assertEqual(delta[0]["missing_low"], 0)
        values = []
        for y in product([0.0, 1.0], repeat=len(x)):
            values.append(
                evaluate.replay(x.arm, y, x.p)[0] - np.mean(np.asarray(y)[x.arm == 0])
            )
        self.assertAlmostEqual(min(values), delta[1]["missing_low"])
        self.assertAlmostEqual(max(values), delta[1]["missing_high"])


if __name__ == "__main__":
    unittest.main()
