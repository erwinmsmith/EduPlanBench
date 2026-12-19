"""Test the opt-in MOOCCubeX review study on tiny invented case indices only."""

import json
import unittest
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

from eduplan_v3.conference.archive import certificate, memory
from eduplan_v3.conference.core import Teacher
from eduplan_v3.conference.orders import Policies
from eduplan_v3.longitudinal.core import Return
from eduplan_v3.unitreview.core import (
    TOPIC,
    Record,
    chapters,
    recover,
    references,
    requests,
    rolling,
)
from eduplan_v3.unitreview.materials import explain, guide, resolve
from eduplan_v3.unitreview.source import manifest, placements
from eduplan_v3.unitreview.teaching import (
    course_replay,
    direction_ceiling,
    filtered,
    fitted_filter,
)


def example(grades=(1, 0, 1, 0, 0, 1)):
    b = SimpleNamespace(
        family=tuple(range(6)),
        rank=(1, 1, 1, 2, 2, 2),
        media=tuple({TOPIC: (str(i),)} for i in range(6)),
        labels={1: "one", 2: "two"},
    )
    tags = {
        i: {"operation": "op", "item": str(i), "cue": str(i)} for i in (0, 1, 3, 4, 5)
    }
    stream = tuple(
        Return(
            ((k, tuple((i, grades[i]) for i in ids)),),
            tuple((i, grades[i]) for i in ids),
        )
        for k, ids in enumerate(((0, 1), (2,), (3, 4, 5)))
    )
    rec = Record("g", ("cohort", 1), stream, ((0, 1), (2, 3), (4, 5)), ())
    return b, tags, rec


class TestUnit(unittest.TestCase):
    def test_receipts_and_guidance(self):
        panels = manifest()
        self.assertEqual(list(panels)[-4:], ["north", "south", "east", "west"])
        self.assertEqual(len({v["answer_receipt"] for v in panels.values()}), 14)
        data = json.loads(Path("eduplan_v3/unitreview/rubric.json").read_text())
        s = guide()
        for g, rows in data.items():
            self.assertEqual({v["item"] for v in rows}, set(s["mapping"][g]))
            self.assertTrue(
                all(s["prompts"][code] for code in s["mapping"][g].values())
            )
        self.assertEqual(sum(map(len, data.values())), 77)

    def test_resolve(self):
        refs = [
            {"resource_id": "V_1", "titles": ["A-10 title"]},
            {"resource_id": "V_2", "titles": ["a-1 title"]},
        ]
        self.assertEqual(resolve(refs, {"V_1": "x", "V_2": "y"}, "A-1"), "y")
        with self.assertRaises(ValueError):
            resolve(refs, {}, "A-1")
        with self.assertRaises(ValueError):
            resolve(
                refs + [{"resource_id": "V_3", "titles": ["A-1 other"]}],
                {"V_2": "y", "V_3": "z"},
                "A-1",
            )

    def test_complete_forms_only(self):
        b, _, _ = example()
        c = {
            "id": "c",
            "resource": [{"titles": [s]} for s in ("one", "one", "two", "one")],
        }
        parents = {"e": {("c", 0), ("c", 1), ("c", 2)}, "f": {("c", 3)}}
        raw = {2: ("a", "b", "h"), 1: ("a", "a", "other")}
        index = ({"g": b}, {"c": "g"}, {("c", "h"): 0}, {})
        p = placements(
            [c], parents, {"e": {1, 2}, "f": {1, 2, 3}}, {"e": raw, "f": raw}, index
        )
        self.assertEqual(p, {"g": {"0": [[1, 0]], "1": [[1, 0]]}})

    def test_reuse_conflict_and_fallback(self):
        b, _, _ = example()
        work = [
            {
                "work": [
                    {"slot": 0, "paper": [(0, 0), (0, 1), (1, 1)], "marks": [(2, 1)]}
                ]
            },
            {"work": [{"slot": 1, "paper": [(0, 1), (1, 0)], "marks": []}]},
        ]
        rows = recover(b, {0: {0: 0, 1: 1}, 1: {0: 0, 1: 1}}, work)
        self.assertEqual(rows[0].marks, ((1, 1), (2, 1)))
        self.assertEqual(rows[1].marks, ())
        self.assertEqual(len(rows[0].paper[0][1]), 3)

    def test_no_choice_by_grade(self):
        b, tags, rec = example()
        a = dict(requests(b, tags, rec))
        c = dict(requests(*example((0, 0, 1, 1, 1, 1))))
        self.assertEqual(
            {k: v.menu for k, v in a.items()}, {k: v.menu for k, v in c.items()}
        )
        self.assertTrue(a["rolling"].branching and a["rolling"].delayed)
        self.assertEqual(direction_ceiling([a["rolling"], c["rolling"]], 1), 1)
        self.assertEqual(memory([a["rolling"], c["rolling"]], 1), 1)
        self.assertEqual(memory([a["rolling"], c["rolling"]], 2), 2)

    def test_chapter_sealed_until_closed(self):
        b, tags, rec = example()
        rec = replace(
            rec,
            stream=(
                *rec.stream[:2],
                Return((), ((3, 0),)),
                Return((), ((4, 0), (5, 1))),
            ),
            intervals=(*rec.intervals, (6, 7)),
        )
        chapter = dict(chapters(b, tags, rec))["cumulative"]
        self.assertEqual(chapter.history, rec.stream[:2])
        self.assertEqual(chapter.menu.cases, (3, 4, 5))
        live = [e for k, e in rolling(b, tags, rec) if k == "rolling"]
        self.assertEqual(live[0].menu.cases, (3,))
        self.assertIn(3, live[1].menu.earlier)
        t = Teacher(b, Policies([]).choose("fixed"))
        seq = course_replay(b, rec, live, t)
        next(seq)
        self.assertNotIn(3, t.notes)
        next(seq)
        self.assertIn(3, t.notes)
        self.assertNotIn(4, t.notes)
        self.assertEqual(list(seq), [])
        self.assertEqual(t.notes, rec.marks())
        with self.assertRaises(ValueError):
            list(course_replay(b, rec, [replace(live[0], answers=(1,))], t))

    def test_reference_is_whole_and_unique(self):
        b, tags, rec = example()
        e = dict(chapters(b, tags, rec))["cumulative"]
        r = replace(rec, owner=("other", 0))
        self.assertEqual([x.answers for x in references([e, e], [r])], [e.answers])
        with self.assertRaises(ValueError):
            list(references([e], [r, r]))
        self.assertEqual(list(references([e], [replace(r, stream=r.stream[:2])])), [])

    def test_evidence_is_actionable(self):
        b, tags, rec = example()
        e = dict(rolling(b, tags, rec))["rolling"]
        r = next(
            iter(
                course_replay(b, rec, [e], Teacher(b, Policies([]).choose("adaptive")))
            )
        )
        spec = {
            "mapping": {"g": {str(i): str(i) for i in tags}},
            "prompts": {str(i): "question" for i in tags},
        }
        pairs = explain(r.links, "g", tags, spec)
        self.assertTrue(
            all(
                a.role == "explain"
                and b.role == "repair"
                and b.video == b.lecture
                and a.video is None
                for a, b in pairs
            )
        )

    def test_deletion_matches_all_small_supports(self):
        b, tags, rec = example()
        e = dict(rolling(b, tags, rec))["rolling"]
        cubes = list(product((0, 1), repeat=3))
        for n in range(1, len(cubes) + 1):
            for rows in combinations(cubes, n):
                _, z, _, _, _ = certificate(rows, e.need)
                policy = fitted_filter(rows, e.need, 3)
                results = [filtered(b, replace(e, answers=y), policy) for y in rows]
                self.assertTrue(all(ok for v, ok in results))
                self.assertEqual(sum(v for v, ok in results), z)
                self.assertEqual(policy[0], z)
                for branch in policy[2]:
                    self.assertEqual(tuple(i for i in policy[1] if i in branch), branch)
