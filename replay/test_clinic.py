"""Independent exhaustive comparisons for the one-use teaching protocol."""

import json
import unittest
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import permutations
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from eduplan_v3.clinic import replication, source
from eduplan_v3.clinic.core import Teacher, replay, syllabus
from eduplan_v3.clinic.solver import (
    Problem,
    compile_solver,
    informed,
    problem,
    search,
    verify,
    verify_once,
)
from eduplan_v3.derivation.source import manifest
from test_derivation import materials
from test_goals import exercise


def brute(p, lifo):
    """Literal skip/issue choices over whole papers, with no priority pruning."""
    n = len(p.counts)
    w = {
        e: prod(pair[int(not e & 1 << j)] for j, pair in enumerate(p.counts))
        for e in range(1 << n)
    }

    def correct(j, done, e):
        sources = {k for k in range(n) if p.parents[j] & 1 << k}
        wrong = {k for k in sources if e & 1 << k}
        before = {k for k in sources if done & 1 << k}
        if e & 1 << j:
            return not before
        if p.repair and (wrong or p.risk[j]):
            return before == wrong
        return not before if p.risk[j] else before == sources

    @lru_cache(None)
    def solve(rows, done, mode, left, queue):
        if not rows:
            return 0
        if done.bit_count() == n:
            return sum(w[e] for e in rows) if p.joint else 0
        if mode == "once" and done:
            return max(
                solve(rows, done, "fixed", q, ())
                for q in permutations(i for i in range(n) if not done & 1 << i)
            )
        options = []
        if mode == "defer" and left:
            pushed = left[:1] + queue if lifo else queue + left[:1]
            options.append((0, solve(rows, done, mode, left[1:], pushed)))
        actions = (
            (left or queue)[:1]
            if mode in ("fixed", "defer")
            else [j for j in range(n) if not done & 1 << j]
        )
        for j in actions:
            hit = 0
            groups = defaultdict(list)
            for e in rows:
                passed = correct(j, done, e)
                hit += w[e] * passed
                if passed or not p.joint:
                    groups[e & p.batches[j]].append(e)
            future = sum(
                solve(
                    tuple(a),
                    done | 1 << j,
                    mode,
                    left[1:],
                    queue if left else queue[1:],
                )
                for a in groups.values()
            )
            options.append(
                (hit if mode == "myopic" else 0, future + (0 if p.joint else hit))
            )
        return max(options)[1]

    rows = tuple(e for e, m in w.items() if m)
    return {
        name: max(
            solve(rows, 0, name, perm, ())
            for perm in (permutations(range(n)) if name in ("defer", "fixed") else [()])
        )
        for name in ("adaptive", "myopic", "defer", "fixed", "once")
    }


class Clinic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        cls.exe = compile_solver(d.name)

    def test_sample(self):
        self.assertFalse(
            (set(source.GROUPS) | set(replication.GROUPS)) & set(manifest(linked=True))
        )
        for mod, name, n in (
            (source, "windows", 128),
            (replication, "replication", 512),
        ):
            codes = json.loads(Path(mod.__file__).with_name(name + ".json").read_text())
            self.assertEqual(len(set(codes)), n)
            self.assertTrue(all(len(bytes.fromhex(k)) == 32 for k in codes))
            with self.assertRaisesRegex(ValueError, "Missing window"):
                (mod.collect_new if n == 128 else mod.collect_final)([], set(), {})

    def test_exact(self):
        for repair in (False, True):
            for joint in (False, True):
                for parent, batch in [
                    ((0, 1, 3, 7), (3, 7, 7, 15)),
                    ((0, 0, 3, 7), (5, 7, 15, 15)),
                    ((0, 4, 1, 7), (1, 15, 5, 15)),
                ]:
                    for counts in (
                        ((2, 3), (3, 1), (2, 5), (1, 2)),
                        ((0, 1), (1, 0), (3, 1), (1, 1)),
                    ):
                        p = Problem(
                            counts,
                            batch,
                            parent,
                            (False, True, False, False),
                            joint,
                            repair,
                        )
                        for mode in ("base", "stack"):
                            expected = brute(p, mode == "stack")
                            one = expected.pop("once")
                            code = search(p, self.exe, mode=mode)
                            self.assertEqual(verify(p, code, mode).values, expected)
                            if joint and repair:
                                self.assertEqual(
                                    verify_once(p, search(p, self.exe, mode="once"))[0],
                                    one,
                                )
                        self.assertEqual(
                            verify(
                                p, search(p, self.exe, mode="adaptive"), "adaptive"
                            ).values["adaptive"],
                            expected["adaptive"],
                        )

    def test_projection_with_longer_orders(self):
        p = Problem(
            ((2, 1),) * 5,
            (7, 7, 15, 31, 31),
            (0, 1, 3, 7, 15),
            (False,) * 5,
            True,
            True,
        )
        for mode in ("base", "stack"):
            expected = brute(p, mode == "stack")
            expected.pop("once")
            self.assertEqual(
                verify(p, search(p, self.exe, mode=mode), mode).values, expected
            )

    def test_artifacts(self):
        t = exercise()
        kit = materials()
        for tag in kit[1].values():
            tag["worked_example"] = "Derivation for " + tag["cue"]
        p = problem(t.request, t.old, ((1, 2),) * 4, "bridge", True)
        from eduplan_v3.clinic.solver import Once

        for e in range(16):
            marks = tuple(int(not e & 1 << j) for j in range(4))
            order = informed(p, e)
            agent = Teacher(lambda r, h, o=order: Once(p, o), *kit)
            log = replay(replace(t, marks=marks), agent, "bridge", *kit)
            self.assertTrue(all(s.met for s in log))
            self.assertEqual(len({j for s in log for j, _ in s.opened}), 4)
        self.assertEqual(syllabus(t.request, "bridge")[-1].sources, (3, 4, 5))
        self.assertIn(6, syllabus(t.request, "bridge")[0].packet)

        class Forged(Teacher):
            def solution(self, i):
                return None

        with self.assertRaisesRegex(ValueError, "Missing worked"):
            replay(t, Forged(lambda r, h: Once(p, (0, 1, 2, 3)), *kit), "bridge", *kit)

    def test_irreversible(self):
        t = replace(exercise(), marks=(0, 1, 1, 1))
        kit = materials()
        for tag in kit[1].values():
            tag["worked_example"] = "Derivation for " + tag["cue"]
        p = problem(t.request, t.old, ((1, 1),) * 4, "bridge", True)
        from eduplan_v3.clinic.solver import Once

        logs = [
            replay(t, Teacher(lambda r, h, o=order: Once(p, o), *kit), "bridge", *kit)
            for order in ((0, 2, 1, 3), (1, 0, 2, 3))
        ]
        a, b = [next(s for s in log if s.case == 5) for log in logs]
        self.assertTrue(a.met)
        self.assertEqual(a.question.kind, "reconstruct")
        self.assertEqual(a.required, (3,))
        self.assertFalse(b.met)
        self.assertEqual(b.already_worked, (3, 4))
        self.assertEqual(len(logs[0]), len(logs[1]))
