"""Feedback changes only observability. No grade-bearing task enters a controller."""

import json
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from eduplan_v3.clinic import remaining
from eduplan_v3.clinic.agents import Forecast
from eduplan_v3.clinic.bank import export, read
from eduplan_v3.clinic.census import eligible
from eduplan_v3.clinic.core import REPAIR, syllabus
from eduplan_v3.clinic.flash import C, episode
from eduplan_v3.clinic.solver import problem
from eduplan_v3.jobs import dumps
from eduplan_v3.policy import parse
from eduplan_v3.seminar.source import SIZE, WIDTH
from test_derivation import materials
from test_goals import exercise


def mock(query, spec):
    kind = spec["kind"]
    choices = spec.get("allowed", list(range(spec["n"])))
    if kind == "judge":
        value = [0.5] * spec["count"]
    elif kind == "act":
        value = choices[0], "diagnose"
    elif kind == "reflect":
        value = "Check the earlier cases"
    else:
        value = choices[: spec.get("size", len(choices))]
    return value, {"hashes": [], "tokens": 0}


class Scope(unittest.TestCase):
    def setUp(self):
        self.t = replace(exercise(), owner=("unit", 7))
        self.kit = materials()
        for tag in self.kit[1].values():
            tag["worked_example"] = "Derivation for " + tag["cue"]
        self.counts = ((1, 2),) * 4

    def test_complement(self):
        gaps = remaining.complement()
        self.assertEqual(len(gaps), 129)
        self.assertEqual(gaps[0][0], 0)
        self.assertEqual(gaps[-1][1], SIZE - 1)
        self.assertEqual(sum(b - a + 1 for a, b in gaps) + 128 * 19 * WIDTH, SIZE)
        codes = json.loads(Path(remaining.__file__).with_suffix(".json").read_text())
        self.assertEqual(len(codes), len(gaps))
        self.assertEqual(len(set(codes)), len(gaps))
        with self.assertRaisesRegex(ValueError, "Missing window"):
            remaining.collect_remaining([], set(), {})

    def test_packet(self):
        t = self.t
        m = syllabus(t.request, "return", waves=(1, 1, 2, 3))
        self.assertEqual(
            [c.packet for c in m], [(3, 4), (3, 4), (3, 4, 5), (3, 4, 5, 6)]
        )
        self.assertEqual(m, syllabus(t.request, "return", waves=(7, 7, 8, 9)))
        for x in ((), (0, 0, 0, 0), (1, 2)):
            with self.assertRaises(ValueError):
                syllabus(t.request, "return", waves=x)
        for view in REPAIR:
            same = syllabus(t.request, view, waves=t.waves)
            self.assertEqual(
                [replace(c, packet=()) for c in same],
                [replace(c, packet=()) for c in m],
            )
            p = problem(t.request, t.old, self.counts, view, True, waves=t.waves)
            self.assertTrue(p.repair)
            for i, c in enumerate(same):
                self.assertEqual(
                    p.batches[i], sum(1 << t.request.cases.index(j) for j in c.packet)
                )

    def test_forecast_against_enumeration(self):
        for risk in (True, False):
            for mask in range(4):
                for marks in product((0, 1, None), repeat=3):
                    seen = {i: x for i, x in enumerate(marks) if x is not None}
                    done = {j for j in (0, 1) if mask & (1 << j)}
                    w = Forecast(
                        [set(), set(), {0, 1}],
                        [False, False, risk],
                        [(1, 1)] * 3,
                        done,
                        seen,
                    )
                    cases = [
                        s
                        for s in product((0, 1), repeat=3)
                        if all(s[i] == v for i, v in seen.items())
                    ]
                    hits = 0
                    for a, b, c in cases:
                        wrong = {j for j, y in enumerate((a, b)) if not y}
                        need = set() if not c else wrong if wrong or risk else {0, 1}
                        hits += int(need == done)
                    self.assertEqual(w.chance(2, done), hits / len(cases))
                    self.assertEqual(w.conflicts(2, done), hits == 0)

    def test_edge_order_evidence(self):
        for risk in (True, False):
            for marks in product((0, 1, None), repeat=3):
                seen = {i: y for i, y in enumerate(marks) if y is not None}
                w = Forecast(
                    [set(), set(), {0, 1}],
                    [False, False, risk],
                    [(1, 1)] * 3,
                    set(),
                    seen,
                )
                profiles = [
                    s
                    for s in product((0, 1), repeat=3)
                    if all(s[i] == v for i, v in seen.items())
                ]
                for a, b, p in w.directions():
                    correct = 0
                    for x, y, z in profiles:
                        wrong = {j for j, v in enumerate((x, y)) if not v}
                        need = set() if not z else wrong if wrong or risk else {0, 1}
                        correct += a in need if b == 2 else b not in need
                    self.assertEqual(p, correct / len(profiles))
                w.worked.add(2)
                self.assertEqual(list(w.directions()), [])

    def test_bank(self):
        t = self.t
        data = (
            [{"arm": "streams", "tasks": 1}],
            [t],
            {"course": self.kit[1]},
            {"course": self.kit[0]},
            lambda r: (self.counts, False),
        )
        with TemporaryDirectory() as d:
            f = Path(d) / "private.gz"
            export(f, "F", data)
            with self.assertRaises(ValueError):
                read(f, "G")
            _, tasks, tags, books, weights = read(f, "F")
            new = tasks[0]
            self.assertEqual(
                (new.old, new.marks, new.request), (t.old, t.marks, t.request)
            )
            self.assertEqual(new.history[-1].marks, ())
            self.assertEqual(weights(new.request), (self.counts, False))
            self.assertNotEqual(t.owner, new.owner)
            self.assertEqual(
                episode(
                    new,
                    (books["course"], tags["course"], self.kit[2]),
                    self.counts,
                    "Open",
                    "return",
                    1,
                    mock,
                ),
                episode(t, self.kit, self.counts, "Open", "return", 1, mock),
            )

    def test_visibility_and_search(self):
        for view in REPAIR:
            for name in C["controllers"]:

                def run(t, view=view, name=name):
                    queries = []

                    def spy(q, s):
                        queries.append(json.loads(dumps(q)))
                        return mock(q, s)

                    rec = episode(t, self.kit, self.counts, name, view, 1, spy)
                    self.assertEqual(len(rec["trace"]), 4)
                    self.assertEqual(len({r["case"] for r in rec["trace"]}), 4)
                    self.assertEqual(sum(len(r["opened"]) for r in rec["trace"]), 4)
                    if name in ("ToT", "LATS"):
                        self.assertGreater(rec["expanded"], 0)
                    for q in queries:
                        self.assertNotIn("owner", q)
                        state = q["state"]
                        if name == "Blind":
                            self.assertNotIn("marks", state)
                            self.assertNotIn("last", state)
                        else:
                            visible = {
                                k: y
                                for r in rec["trace"][: len(state["worked"])]
                                for k, y in r["opened"].items()
                            }
                            self.assertEqual(
                                state["marks"], {str(k): v for k, v in visible.items()}
                            )
                    return queries

                a = run(self.t)
                b = run(replace(self.t, marks=(1,) * 4))
                self.assertEqual(a[0], b[0])
                if name in ("Blind", "Open", "Repair"):
                    self.assertEqual(a, b)

    def test_invalid(self):
        self.assertIsNone(
            parse({"intent": "x", "id": 1}, {"kind": "act", "n": 3, "allowed": [0, 2]})
        )
        r = episode(
            self.t, self.kit, self.counts, "ReAct", "return", 1, lambda q, s: (None, {})
        )
        self.assertEqual((r["gsr"], r["hits"], r["error"]), (0, 0, "act"))

    def test_launch(self):
        scores = dict.fromkeys(
            ["recent", "no_history", "defer", "stack", "selector", "once"], 1
        )
        scores["adaptive"] = 2
        d = {v: {"success": dict(scores), "min_selector_gap": 1} for v in REPAIR}
        self.assertTrue(eligible(d))
        d["narrow"]["success"]["once"] = 2
        self.assertFalse(eligible(d))


class Results(unittest.TestCase):
    def test_scoring(self):
        from scope_results import score

        row = {
            "cases": 4,
            "trace": [{"met": True}, {"met": False}],
            "hits": 1,
            "gsr": 0,
            "error": "act",
        }
        self.assertEqual(score(row), (0.25, 0, 0.25))
        row["error"] = ""
        with self.assertRaises(ValueError):
            score(row)
        row.update(trace=[{"met": True}] * 4, hits=4, gsr=1)
        self.assertEqual(score(row), (0.625, 1, 1.0))

    def test_group_keys_are_local(self):
        from scope_results import paired

        rows = [
            {
                "panel": p,
                "student": "alder-0",
                "cases": "3",
                "adaptive_gsr": "1",
                "selector_gsr": "0",
                "adaptive_packet": "1",
                "adaptive_pr": "3",
            }
            for p in "DG"
        ]
        self.assertEqual(next(paired("return", "ALL", "ALL", rows))["students"], 2)
