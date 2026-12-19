"""Standalone plan submission. The task is to author a complete contingent lesson."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .casebook import library, shared_suffix
from .core import Graph, Request, Task
from .plan import Planner
from .session import prompt, replay, stats


@dataclass(frozen=True)
class Exam:
    request: Request
    histories: tuple
    papers: tuple

    def support(self):
        """Public distribution of anonymous examples. No recipient identifiers."""
        return tuple(sorted(Counter(self.papers).items()))


def exams(tasks):
    """Generate every matched historical contrast before scoring any policy.

    One chronological pair per pair of grade patterns, preferring the longest
    identical recent suffix. Never filter this set by controller performance.
    """
    groups = defaultdict(list)
    pool = library(tasks)
    if len({t.request.module for t in pool}) > 1:
        raise ValueError("Use a single seminar")
    for t in pool:
        if t.request.past == t.request.module.past:
            groups[tuple(sorted(t.old))].append(t)
    for a, b in combinations(sorted(groups), 2):
        x, y = max(
            ((x, y) for x in groups[a] for y in groups[b]),
            key=lambda pair: shared_suffix(*pair),
        )
        if shared_suffix(x, y):
            yield Exam(x.request, (x.history, y.history), tuple(t.marks for t in pool))


def author(exam, history, plan, tags, guide):
    """Reference teacher. History arrives before the actual request."""
    notes = {i + 1: y for b in history for i, y in b.marks}
    req = exam.request
    old = tuple((i, notes[i]) for i in req.past)
    g = Graph(req, old)
    p = Planner(g, papers=exam.papers)
    actions = {}

    def write(s, prefix, left, queue):
        if not p.left(s):
            return
        if plan == "defer":
            j, left, queue = p.defer_step(s, left, queue)
        elif plan == "fixed":
            j = p.fixed(0, 0)[1][len(prefix)]
        else:
            j = p.solve(s, plan)[1][0]
        actions[prefix] = prompt(req, tags, guide, req.cases[j], *g.bridge(*s, j))
        for q in p.branches(s, j):
            write(q, prefix + (int(bool(q[0] & (1 << j))),), left, queue)

    write(p.start, (), p.priority()[1] if plan == "defer" else (), ())
    p.release()
    return actions


def grade(exam, plans, book, tags, guide):
    """Evaluate two plans committed before opening any held paper.

    All branches with the same observed binary prefix must share one proposal.
    A mark belongs to an anonymous comparison paper, never to the recipient.
    """
    if len(plans) != len(exam.histories):
        raise ValueError("One plan per history required")

    class Submitted:
        def __init__(self, table):
            self.table = dict(table)
            self.prefix = ()

        def receive(self, block):
            pass

        def open(self, request):
            pass

        def propose(self):
            if self.prefix not in self.table:
                raise ValueError("Incomplete branch")
            return self.table[self.prefix]

        def observe(self, result):
            self.prefix += (result.mark,)

    values = []
    for history, plan in zip(exam.histories, plans, strict=True):
        total = Counter()
        for row in exam.papers:
            paper = Task((), exam.request, history, row, ())
            total.update(stats(replay(paper, Submitted(plan), book, tags, guide)))
        values.append(total)
    return tuple(values)


def submit(exam, make_agent, book, tags, guide):
    """Give each isolated agent just one history, then reveal the seminar."""
    plans = []
    for history in exam.histories:
        agent = make_agent()
        for block in history:
            agent.receive(block)
        plans.append(dict(agent.present(exam.request, exam.support())))
    return grade(exam, plans, book, tags, guide)
