"""Verify teaching transitions, conditional planning and optimal delay bounds."""

import unittest
from dataclasses import replace
from itertools import permutations, product
from types import SimpleNamespace

from eduplan_v3.derivation.casebook import play
from eduplan_v3.derivation.core import Graph, Module, Request, Rule, Task, task
from eduplan_v3.derivation.exam import author, exams, grade, submit
from eduplan_v3.derivation.linked import joined
from eduplan_v3.derivation.plan import Planner
from eduplan_v3.derivation.priority import optimum, project
from eduplan_v3.derivation.session import Teacher, replay, stats
from eduplan_v3.derivation.source import manifest
from eduplan_v3.longitudinal.core import Return
from eduplan_v3.unitreview.core import TOPIC


def sample():
    m = Module(
        "unit",
        "course",
        (1, 2),
        (
            Rule((1,), 3, "from 1"),
            Rule((2,), 4, "from 2"),
            Rule((3, 4), 5, "combine"),
            Rule((3,), 6, "specialize"),
            Rule((5,), 6, "apply instead"),
        ),
    )
    return Request(m, (1, 2), m.cases)


def materials():
    tags = {j: {"item": str(j), "cue": str(j)} for j in range(6)}
    guide = {
        "mapping": {"course": {str(j): str(j) for j in tags}},
        "prompts": {str(j): "why" for j in tags},
    }
    book = SimpleNamespace(media=[{TOPIC: ("lesson" + str(i),)} for i in tags])
    return book, tags, guide


def data():
    req = sample()
    return [
        Task(
            (n,),
            req,
            (Return((), ((0, n % 2), (1, 1))), Return((), ())),
            r,
            (2, 3, 4, 4),
        )
        for n, r in enumerate(product((0, 1), repeat=4))
    ]


def brute(graph, rows, state, rest, greedy=False):
    if not rest or not rows:
        return 0
    gains = {
        j: sum(row[j] for row in rows) if graph.bridge(*state, j)[1] else 0
        for j in rest
    }
    return max(
        gain
        + sum(
            brute(
                graph,
                [row for row in rows if row[j] == y],
                Planner.advance(state, j, y),
                rest - {j},
                greedy,
            )
            for y in (0, 1)
        )
        for j, gain in gains.items()
        if not greedy or gain == max(gains.values())
    )


class Tests(unittest.TestCase):
    def test_geometry(self):
        names = manifest(linked=True)
        self.assertEqual(len(names), 22)
        self.assertEqual(len({m["answer_receipt"] for m in names.values()}), 22)
        self.assertEqual(list(names)[:-2], list(manifest()))

    def test_stages(self):
        m = sample().module
        rec = SimpleNamespace(
            course="course",
            owner=("group", 1),
            stream=(
                Return((), ((0, 0),)),
                Return((), ((1, 1), (2, 0))),
                Return((), ((3, 0),)),
            ),
        )
        t = task(rec, m)
        self.assertEqual(t.request.past, (1,))
        self.assertEqual(t.marks, (0, 0))
        self.assertEqual(t.waves, (1, 2))
        self.assertIsNone(
            task(SimpleNamespace(**{**vars(rec), "stream": rec.stream[:2]}), m)
        )
        self.assertIsNone(
            task(SimpleNamespace(**{**vars(rec), "stream": rec.stream[1:]}), m)
        )

    def test_join(self):
        m = sample().module
        b = Module("B", "course", (3,), (Rule((3,), 6, "new"), Rule((6,), 7, "next")))
        (both,) = joined([m, b])
        self.assertEqual(both.cases, (3, 4, 5, 6, 7))
        self.assertEqual(both.past, (1, 2))
        self.assertEqual(len(both.rules), 7)
        self.assertFalse(list(joined([m, replace(b, course="other")])))

    def test_rules(self):
        g = Graph(sample(), ((1, 1), (2, 0)))
        self.assertEqual(g.eligible(0, 0, 0), 1)
        self.assertEqual(g.bridge(1, 0, 1, 2)[0], "introduce")
        self.assertEqual(g.bridge(3, 0, 2, 2)[0], "apply")
        self.assertEqual(g.bridge(1, 2, 2, 2)[0], "introduce")
        self.assertEqual(g.bridge(0, 4, 4, 0)[0], "trace")
        self.assertEqual(g.bridge(0, 4, 4, 1)[0], "trace")
        self.assertEqual(g.bridge(11, 0, 8, 2)[0], "introduce")
        self.assertEqual(Graph(sample(), (), "all").bridge(11, 0, 8, 2)[0], "apply")

    def test_policy_values(self):
        rows = [t.marks for t in data()]
        for old in (((1, 1), (2, 0)), ((1, 0), (2, 1)), ()):
            for agenda in (rows, rows[::3] + rows[-3:]):
                g = Graph(sample(), old)
                p = Planner(g, papers=agenda)
                values = p.optima()
                self.assertEqual(
                    values["fixed"],
                    max(
                        sum(self.fixed(g, r, o) for r in agenda)
                        for o in permutations(p.ids)
                    ),
                )
                for method in values:
                    self.assertEqual(
                        sum(play(p, method, r) for r in agenda), values[method]
                    )
                for greedy in (True, False):
                    self.assertEqual(
                        brute(g, agenda, p.start, set(p.ids), greedy),
                        values["myopic" if greedy else "adaptive"],
                    )
                self.assertEqual(optimum(p)[0], values["defer"])
                p.release()

    @staticmethod
    def fixed(g, r, o):
        s = Planner.start
        result = 0
        for j in o:
            result += r[j] * bool(g.bridge(*s, j)[1])
            s = Planner.advance(s, j, r[j])
        return result

    def test_projected_search(self):
        # Compare branch-and-bound with every permutation, including delayed ties.
        m = sample().module
        for i in (7, 8):
            m = replace(m, rules=m.rules + (Rule((i - 1,), i, "follow"),))
            req = Request(m, (1, 2), m.cases)
            allrows = list(product((0, 1), repeat=len(req.cases)))
            for offset in range(3):
                p = Planner(Graph(req, ((1, 1), (2, 1))), papers=allrows[offset::3])
                v, _ = optimum(p)
                self.assertEqual(v, p.priority()[0])
                p.release()
        self.assertEqual(project((1, 2), (0,), 0), ((), (1, 2)))
        self.assertIsNone(project((2,), (0, 1), 1))

    def test_marginal_equivalence(self):
        g = Graph(sample(), ((1, 1), (2, 1)))
        rows = list(product((0, 1, 1), (0, 0, 1), (1, 0), (1,)))
        p = Planner(g, counts=[(1, 2), (2, 1), (1, 1), (0, 1)])
        self.assertEqual(p.optima(), Planner(g, papers=rows).optima())
        self.assertRaises(ValueError, Planner, g, papers=[])
        self.assertRaises(ValueError, Planner, g, counts=[(1, 0)] * 3)

    def test_session(self):
        book, tags, guide = materials()

        def factory(req, old):
            return Planner(Graph(req, old), counts=[(1, 1)] * 4)

        for t in data():
            teacher = Teacher(tags, guide, factory, "adaptive")
            trace = replay(t, teacher, book, tags, guide)
            self.assertEqual(len({x.move.case for x in trace}), 4)
            self.assertEqual(stats(trace)["repaired"], t.marks.count(0))
            self.assertTrue(all(bool(x.video) != bool(x.mark) for x in trace))

    def test_submitted(self):
        book, tags, guide = materials()
        (exam,) = exams(data())
        plans = [author(exam, h, "adaptive", tags, guide) for h in exam.histories]
        pair = grade(exam, plans, book, tags, guide)
        for row, h in zip(pair, exam.histories, strict=True):
            old = tuple((i + 1, y) for b in h for i, y in b.marks)
            p = Planner(Graph(exam.request, old), papers=exam.papers)
            self.assertEqual(row["supported"], p.solve(p.start, "adaptive")[0])

        class Agent:
            def __init__(self):
                self.blocks = []

            def receive(self, block):
                self.blocks.append(block)

            def present(self, request, support):
                if request != exam.request or support != exam.support():
                    raise ValueError()
                return plans[exam.histories.index(tuple(self.blocks))]

        self.assertEqual(pair, submit(exam, Agent, book, tags, guide))
        self.assertRaises(ValueError, grade, exam, [{}, {}], book, tags, guide)
        plans[0][()] = replace(plans[0][()], question="forged")
        self.assertRaises(ValueError, grade, exam, plans, book, tags, guide)
