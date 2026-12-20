"""Counterexamples, chronology and grade isolation for the planning pilots."""

import unittest
from dataclasses import replace

import numpy as np

from teaching_pilot.capstone import construct
from teaching_pilot.conference import handout, sequence, tasks
from teaching_pilot.conference_study import train_timing, update
from teaching_pilot.course_kt import Visit
from teaching_pilot.exam_check import constrained, later, protected
from teaching_pilot.exam_plan import comparison, control, select, syllabus
from teaching_pilot.exam_study import learner
from teaching_pilot.shared_course import simulate
from teaching_pilot.turn_reader import context, probabilities
from test_choices import build, source


class ConferenceTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "steps": [
                ["sold", "/", 18, 2],
                ["kept", "-", 18, "sold"],
                ["total", "+", "kept", 27],
            ],
            "draft": ["!10", "!18", "!45"],
        }

    def test_release_order(self):
        path = list(sequence(self.case, [["2m"], ["0c", "2m"], ["1c", "2m"]]))
        self.assertEqual(tasks(path[0]), ((0, "model", ()), (2, "model", (0,))))
        self.assertEqual(path[1][-1].after, (1,))
        self.assertEqual(path[2][-1].after, ())

    def test_branch_dependencies(self):
        case = dict(
            self.case,
            steps=[
                ["red", "given", 3],
                ["blue", "given", 2],
                ["all", "+", "red", "blue"],
            ],
        )
        proposal = next(sequence(case, [["2v"]]))
        self.assertEqual(proposal[-1].after, (0, 1))

    def test_contrast_and_retraction(self):
        path = list(sequence(self.case, [["0m"], ["0c"], ["0a"]]))
        self.assertEqual(path[1][0].action, "contrast")
        self.assertEqual(path[1][0].compare, (0, 0))
        self.assertEqual(path[2][0].compare, (1, 0))
        self.assertEqual(path[2][0].action, "recompute")
        self.assertEqual(path[2][0].line, (2, 0))

    def test_alternative_quotations(self):
        paths = list(sequence(self.case, [["0m"], ["0m"], ["0w"]], reference=True))
        self.assertEqual(len(paths[1]), 2)
        self.assertTrue(paths[0] <= paths[1])
        self.assertFalse(paths[0] & paths[2])

    def test_transfer_probe_after_teacher_help(self):
        path = next(sequence(self.case, [["0c"]], help_log=[{0}]))
        self.assertEqual(path[0].action, "transfer")
        sheet = handout(
            self.case, ["another example", "next", "last"], [("", "I sold 9.")], path
        )
        self.assertEqual(sheet[0]["question"], "another example")
        self.assertEqual(sheet[0]["revisit"], "I sold 9.")
        with self.assertRaises(ValueError):
            handout(self.case, ["p"] * 3, [], path)

    def test_single_update_replays_prefix_not_future(self):
        h = [["0m"], ["0c"], ["1c"], ["2w"], []]
        paths = update(self.case, h, None)
        full = list(sequence(self.case, h))
        self.assertEqual(paths[2][1], paths[0][1])
        self.assertEqual(paths[2][2], full[2])
        self.assertEqual(paths[2][3], full[3])
        self.assertNotEqual(paths[2][4], full[4])
        self.assertEqual(paths[2][:3], list(sequence(self.case, h[:3], refresh=2)))

    def test_older_than_previous(self):
        h = [["0c"], [], ["1m"]]
        full = list(sequence(self.case, h))
        self.assertNotEqual(
            tasks(full[-1]), tasks(list(sequence(self.case, h, window=2))[-1])
        )
        self.assertEqual(full, list(sequence(self.case, h, past=h)))
        with self.assertRaises(ValueError):
            list(sequence(self.case, h, window=1, past=h))

    def test_window_retains_original_source_coordinates(self):
        path = list(sequence(self.case, [["0m"], ["0c"], [], ["2w"]], window=2))
        self.assertEqual(path[2][0].line, (-1, 1))
        self.assertEqual(path[3][-1].line, (3, 0))
        self.assertEqual(path[3][-1].after, (0,))
        with self.assertRaises(ValueError):
            list(sequence(self.case, [[]], window=0))

    def test_held_problem_timing(self):
        def row(j, early, late):
            scores = {0: early, 1: late, "change": early}
            return ({"problem": j, "turns": 2}, scores, scores)

        rows = [row(0, 0, 2), row(0, 0, 2), row(1, 2, 0)]
        train_timing(rows)
        self.assertEqual([r["learned_time"] for r, *_ in rows], [0, 0, 1])
        self.assertTrue(all(r["learned"] == 0 for r, *_ in rows))

    def test_shared_abstention(self):
        p, norm = probabilities(np.zeros((3, 5)), np.array([0, 0, 1]))
        np.testing.assert_allclose(p[:, 0], [1 / 11, 1 / 11, 1 / 6])
        np.testing.assert_allclose(np.exp(norm), [11, 6])

    def test_numeric_context_does_not_retain_words(self):
        a = context(self.case, ("How many sold?", "Sold 9."), 0, "digits")
        b = context(self.case, ("How many kept?", "Kept 9."), 0, "digits")
        self.assertEqual(a, b)


def course(y=1, alternate=True):
    u, info, _ = build(source(y=y), used=[] if alternate else [20])
    return syllabus(
        u,
        info,
        {12},
        {(0, 1): [12, 20] if alternate else [12]},
        {12: (1, 0)},
        {12: 0.4},
        0.6,
        [0, 0.1, 0.25, 0.5, 0.6],
    )


class ExaminationTests(unittest.TestCase):
    def test_uses_only_scheduled_form_for_forecast(self):
        u, ledger = course()
        g = construct(u).goals[0]
        v = ledger[0]
        np.testing.assert_allclose(g.sealed, v["matched"][0][1] * v["integrated"][0][1])
        from teaching_pilot.joint_kt import table

        rate = table(np.asarray([0, 0.1, 0.25, 0.5, 0.6]), 0.4, 0.6)
        np.testing.assert_allclose(v["forecast"][0, 1], rate[[0, 2, 1, 3]])
        self.assertEqual(len(v["fallback"]), 0)

    def test_unavailable_joint_check_keeps_components(self):
        u, ledger = course(alternate=False)
        c = construct(u)
        self.assertTrue(protected(c, ledger).all())
        np.testing.assert_array_equal(c.goals[0].sealed, ledger[0]["fallback"][0][1])
        self.assertFalse(ledger[0]["forecast"])

    def test_control_preserves_grader_and_ignores_post_entry_marks(self):
        rows = []
        for y in (0, 1):
            u, ledger = course(y)
            c = construct(u)
            for policy in ("switch", "separate", "double", "focus_joint", "sum"):
                alt = control(c, ledger, policy)
                for k in c.gains:
                    np.testing.assert_array_equal(c.gains[k][1], alt.gains[k][1])
            choose = comparison(c, ledger, "protect_transfer")
            rows.append(simulate(c, 32, 21, "rolling", selector=choose))
        for a, b in zip(*rows, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_menu_with_separate_strata(self):
        values = np.array(
            [[[3, 2, 1]], [[1, 2, 1.5]], [[1, 2, 3]], [[0, 2, 0.5]], [[1, 0, 1]]], float
        )
        ok = np.ones((1, 3), bool)
        self.assertEqual(select(values[:3], ok, "protect_transfer")[0], 1)
        self.assertEqual(select(values[:3], ok, "protect_components")[0], 2)
        self.assertEqual(select(values, ok, "protect_groups")[0], 2)

    def test_constrained_dates_and_inventory(self):
        u, ledger = course()
        c = construct(u)
        agenda = np.array([0, 1, 0])
        choose = constrained(c, agenda, np.array([True, False]), "separate", ledger)
        _, p = simulate(c, 12, 18, "rolling", selector=choose)
        np.testing.assert_array_equal(p, np.tile(agenda[:, None], (1, 12)))
        with self.assertRaises(ValueError):
            simulate(c, 12, 18, "rolling", selector=lambda t, p, m: np.full(len(m), -1))
        with self.assertRaises(ValueError):
            simulate(c, 12, 18, "review", agenda, selector=choose)

    def test_equal_support(self):
        u, ledger = course()
        info, v = learner(u, ledger, 12, 37)
        self.assertNotIn("fallback", v)
        self.assertEqual(info["start_components"], info["start_matched"])
        for name in v["components"]:
            np.testing.assert_allclose(v["components"][name], v["matched"][name])
            np.testing.assert_allclose(v["exit"][name], v["triple"][name])

    def test_later_first_attempts_and_ties(self):
        u = source()
        quiz = u.visits[1].tests[0]
        exams = Visit(4, (quiz, quiz), (), ())
        logs = list(later(replace(u, visits=u.visits + (exams,))))
        self.assertEqual([n for n, _ in logs], [2, 2])
        np.testing.assert_array_equal(logs[0][1], logs[1][1])
        newer = replace(exams, tests=((quiz[0], quiz[1], quiz[2], 0), quiz))
        revised = list(later(replace(u, visits=u.visits + (newer,))))
        np.testing.assert_array_equal(revised[1][1], logs[1][1])
        self.assertEqual(len(list(later(replace(u, visits=(exams,))))), 0)
