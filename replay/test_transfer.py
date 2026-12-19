"""Small counterexamples for Track 1 evidence, planning and information bounds."""

import unittest
from itertools import pairwise, permutations

from eduplan_v3.transfer.audit import hidden_bound, stats_for
from eduplan_v3.transfer.core import (
    Action,
    Context,
    Record,
    Replay,
    Route,
    Syllabus,
    search,
)
from eduplan_v3.transfer.experiment import fixed
from eduplan_v3.transfer.integrated import certificate, integrate, linked
from eduplan_v3.transfer.priority import compatible, ranked, target_orders
from eduplan_v3.transfer.source import observed_cues, slices
from eduplan_v3.transfer.trajectory import (
    Course,
    Ledger,
    contingent,
    joint,
    request,
    submit,
)


def fixture(n=5, duplicates=False):
    keys = list("abcdef"[:n])
    # An unrelated item can distinguish two prefixes with exactly the same menu.
    nodes = {h: [int(h == "e"), ["x"]] for h in keys}
    skills = {h: ["solve"] if h != "f" else ["other"] for h in keys}
    materials = {
        str(i): {
            "course": "lesson",
            "chapter": str(i),
            "cues": {"x": [("v", [[1, 3]], [])]},
        }
        for i in (0, 1)
    }
    spec = {
        "nodes": nodes,
        "order": keys,
        "focus": ["e"] if n >= 5 else keys,
        "skills": skills,
        "end": int(n >= 5),
        "materials": {k: k for k in materials},
    }
    stems = {h: h for h in keys}
    if duplicates:
        stems["d"] = "b"
    return Syllabus(spec, materials, {}, stems)


def event(i, y, t):
    return Record(i, y, t, t, True)


def replay(b, *pairs):
    return Replay(b, [event(i, y, t) for t, (i, y) in enumerate(pairs)])


def first(env):
    return next(env.roots())[1]


local = Route(0, "x", "solve")
final = Route(1, "x", "solve")


class Decisions(unittest.TestCase):
    def setUp(self):
        self.b = fixture()
        self.r = replay(self.b, (0, 0), (1, 0), (2, 1), (3, 1), (4, 1))
        self.start = first(self.r)

    def test_public_menu_does_not_depend_on_any_future(self):
        for env in [self.r, replay(self.b, (0, 0)), replay(self.b, (0, 0), (4, 1))]:
            self.assertEqual(
                self.b.menu(first(env).context), self.b.menu(self.start.context)
            )
            self.assertFalse(hasattr(first(env).context, "tick"))
            self.assertFalse(hasattr(self.b, "events"))

    def test_disclose_or_check(self):
        one = self.r.advance(self.start, Action(local, 1))
        two = self.r.advance(self.start, Action(local, 2))
        self.assertEqual(
            (one.response.case, one.response.grade, one.withheld), (2, 1, 1)
        )
        self.assertEqual(
            (two.response.case, two.response.grade, two.withheld), (1, 0, 0)
        )
        self.assertNotIn((1, 0), one.following.context.history)
        self.assertNotIn(1, self.b.remaining(one.following.context, Action(local)))
        self.assertEqual(self.r.advance(self.start, Action(local)).response.grade, 0)

    def test_real_failure_reopens_repair_success_revisits_error(self):
        for grade in (0, 1):
            env = replay(self.b, (0, 0), (1, grade), (4, 0))
            ctx = env.advance(first(env), Action(local)).following.context
            self.assertEqual(Action(final, 1, 0) in self.b.menu(ctx), bool(grade))
            self.assertEqual(ctx.mode, "apply" if grade else "repair")
            if grade:
                self.assertEqual(
                    self.b.lesson(ctx, Action(final, 1, 0)).mode, "revisit"
                )
            else:
                self.assertNotIn(Action(final, 0), self.b.menu(ctx))

    def test_no_replay_of_correct_copy_or_hidden_copy(self):
        b = fixture(duplicates=True)
        r = replay(b, (0, 0), (1, 0), (3, 1), (2, 0))
        step = r.advance(first(r), Action(local, 1))
        self.assertEqual(step.response.case, 2)
        self.assertEqual(step.withheld, 1)
        self.assertNotIn(Action(local, 3), b.menu(Context(((1, 0), (0, 0)))))
        # Bypass an unavailable earlier submission in the visible prefix.
        env = replay(b, (1, 1), (0, 0), (3, 1), (2, 0))
        state = type(self.start)(Context(((0, 0),)), 1, 1)
        self.assertEqual(env.advance(state, Action(local)).response.case, 2)

    def test_ambiguous_and_unobserved(self):
        tied = Replay(self.b, [event(0, 0, 0), event(1, 0, 1), event(2, 1, 1)])
        self.assertEqual(
            tied.advance(first(tied), Action(local)).status, "simultaneous"
        )
        with self.assertRaises(ValueError):
            Course(tied)
        env = replay(self.b, (0, 0), (1, 1))
        step = env.advance(first(env), Action(local, 1))
        self.assertEqual(step.status, "unobserved")
        self.assertIsNone(step.response)
        self.assertFalse(search(env)[1](first(env), Action(local, 1)).check)
        with self.assertRaises(ValueError):
            env.advance(first(env), Action(local, 4))

    def test_complete_video_strictly_between(self):
        spans = observed_cues(
            {"v": [(10, 0, 5, 2)]}, {"x": [("v", [[1, 3], [2, 6]], [])]}, 10
        )
        self.assertEqual(spans, [("x", "v", 0.5, 1.5)])
        for tick in (1, 2):
            env = Replay(self.b, [event(0, 0, 0), event(1, 1, tick)], {"0": spans})
            self.assertEqual(env.advance(first(env), Action(local)).cue_seen, tick == 2)

    def test_support_and_grade_are_distinct(self):
        env = replay(self.b, (0, 0), (4, 0))
        v = search(env)[0](first(env))
        self.assertTrue(v.all_paired_target)
        self.assertFalse(v.success)
        self.assertFalse(
            stats_for(self.b, env.play(first(env), fixed("direct")), env.events[0])[
                "paired"
            ]
        )

    def test_exact_search_versus_enumeration(self):
        def all_paths(st):
            if st is None:
                yield []
                return
            for action in self.b.menu(st.context):
                step = self.r.advance(st, action)
                for tail in all_paths(step.following):
                    yield [step, *tail]

        stats = [
            stats_for(self.b, path, self.r.events[0]) for path in all_paths(self.start)
        ]
        possible, branch = search(self.r)
        v = possible(self.start)
        self.assertEqual(
            [
                any(r[k] for r in stats)
                for k in ("check", "target", "correct_target", "paired")
            ],
            list(vars(v).values()),
        )
        witness = compatible([target_orders(self.r, branch)(self.start)])
        self.assertIsNotNone(witness)
        self.assertTrue(
            stats_for(
                self.b, self.r.play(self.start, ranked(witness)), self.r.events[0]
            )["paired"]
        )

    def test_identical_prefix_bounds(self):
        b = fixture(3)
        rows = []
        for i in (1, 2):
            r = replay(b, (0, 0), (i, 1))
            rows.append((r, first(r), search(r)[0]))
        self.assertEqual(hidden_bound(rows), 1)
        self.assertEqual(joint([Course(env) for env, _, _ in rows])[0], 1)


class Lifetime(unittest.TestCase):
    def test_commitment_hidden_for_the_whole_course(self):
        b = fixture()
        env = replay(b, (0, 0), (1, 0), (2, 1))
        v = Course(env).play(fixed("course"))
        self.assertEqual(
            (v["errors"], v["hidden_errors"], v["lessons"], v["paired"]), (2, 1, 1, 1)
        )
        self.assertEqual(Course(env).optimum()[0], 2)

    def test_shared_probe_and_existing_success(self):
        b = fixture()
        ctx = Context(((1, 1), (0, 0)))
        ledger = request(b, Ledger(ctx), Action(local, 1))
        self.assertFalse(ledger.context.demonstrated)
        ledger = request(b, ledger, Action(local))
        ledger, _, v = submit(b, ledger, event(2, 1, 4))
        self.assertFalse(ledger.pending)
        self.assertEqual((v["checks"], v["paired"]), (1, 1))

    def test_different_histories_same_case_same_menu(self):
        b = fixture(6)
        # Only two plausible examples for the local assessment. Case d has
        # already failed and cannot be a successful anchor.
        rows = [
            Course(replay(b, (5, y), (3, 0), (0, 0), (i, 1)))
            for y, i in ((0, 1), (1, 2))
        ]
        # Start at the recorded failure of a. Mark d as unavailable in the
        # catalog instead of asking a teacher to act on it.
        b.tests = tuple({} if i == 3 else v for i, v in enumerate(b.tests))
        bound, plan = joint(rows)
        self.assertEqual(bound, 2)
        self.assertEqual(
            sum(r.play(contingent(plan, fixed("course")))["paired"] for r in rows), 2
        )
        for view in ("fixed", "menu", "previous", "items"):
            self.assertEqual(certificate(rows, bound, view)[:2], (1, 1))

    def test_branching_solver_rejects_cycle_and_finds_alternative(self):
        a, b, c = Action(local), Action(local, 1), Action(local, 2)
        ab, bc, ca = [frozenset([(0, x, y)]) for x, y in [(a, b), (b, c), (c, a)]]
        self.assertIsNone(compatible([(ab,), (bc,), (ca,)]))
        options = [(ab,), (bc,), (ca, frozenset([(0, a, c)]))]
        result = compatible(options)
        self.assertEqual(result, ((0, a), (0, b), (0, c)))

    def test_same_menu_can_require_previous_evidence(self):
        b = fixture(6)
        b.tests = tuple({} if i == 3 else v for i, v in enumerate(b.tests))
        rows = [
            Course(replay(b, (3, 0), (5, y), (0, 0), (i, 1)))
            for y, i in ((0, 1), (1, 2))
        ]
        bound, _ = joint(rows)
        self.assertEqual(certificate(rows, bound, "menu")[:2], (1, 1))
        self.assertEqual(certificate(rows, bound, "previous")[:2], (2, 2))

    def test_bruteforce_priority(self):
        b = fixture(3)
        students = [Course(replay(b, (0, 0), (i, 1))) for i in (1, 2)]
        menu = b.menu(Context(((0, 0),)))
        best = max(
            sum(s.play(ranked([(0, a) for a in order]))["paired"] for s in students)
            for order in permutations(menu)
        )
        self.assertEqual(certificate(students, 1, "fixed")[:2], (best, best))

    def test_join_each_chapter_once(self):
        data = {"stems_by_key": {"a": "a", "b": "b"}, "materials": {}, "graphs": {}}
        tracks = []
        for i in (0, 1):
            k = str(i)
            data["materials"][k] = {
                "course": "lesson",
                "chapter": k,
                "cues": {"x": [("v", [[1, 3]], [])]},
            }
            items = list("ab"[: i + 1])
            data["graphs"][k] = {
                "panel": "course",
                "course": "c",
                "subject": "d",
                "end": i,
                "focus": [items[-1]],
                "order": items,
                "skills": {h: ["solve"] for h in items},
                "materials": {k: k},
                "nodes": {h: [j, ["x"]] for j, h in enumerate(items)},
            }
            tracks.append(
                {
                    "graph": k,
                    "row": 0,
                    "series": [[j, j, {h: [j, True]}] for j, h in enumerate(items)],
                }
            )
        tasks = list(linked({"tracks": tracks}, *integrate(data)))
        self.assertEqual(len(tasks), 1)
        self.assertEqual([r.case for r in tasks[0].env.events], [0, 1])

    def test_nonoverlap(self):
        ranges = sorted((a, b) for p in slices().values() for a, b, h in p["video"])
        self.assertTrue(all(b < c for (a, b), (c, d) in pairwise(ranges)))
