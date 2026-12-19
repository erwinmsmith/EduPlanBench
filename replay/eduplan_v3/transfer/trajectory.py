"""Carry lesson disclosures through all mistakes within a student's graph."""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from .core import Context
from .priority import minimal, precedes


@dataclass(frozen=True)
class Ledger:
    context: Context = field(default_factory=lambda: Context(()))
    # Identical requests opened before a check share that single piece of evidence.
    pending: frozenset = frozenset()


def submit(book, ledger, event):
    ctx = ledger.context
    counts = Counter()
    family = book.family[event.case]
    if any(book.family[i] == family for i in ctx.demonstrated):
        counts["hidden"] = 1
        counts["hidden_errors"] = int(not event.grade)
        return ledger, (), counts
    matches = set()
    if family not in book.used(ctx):
        matches = {r for r in ledger.pending if event.case in r[0]}
    if matches:
        paired = any(p for cases, p in matches)
        counts.update(
            checks=1,
            paired=int(paired),
            correct=event.grade,
            target=int(event.case in book.focus),
            paired_target=int(paired and event.case in book.focus),
        )
    ctx = Context((*ctx.history, (event.case, event.grade)), ctx.demonstrated)
    menu = () if event.grade else book.menu(ctx)
    return Ledger(ctx, ledger.pending - matches), menu, counts


def request(book, ledger, action):
    ctx = ledger.context
    cases = book.remaining(ctx, action)
    if book.role(ctx, action) == "new_solution":
        ctx = Context(ctx.history, ctx.demonstrated | {action.example})
    return Ledger(ctx, ledger.pending | {(cases, action.example != -1)})


class Course:
    """Everyone sees ordinary coursework as it arrives, except disclosed solutions."""

    def __init__(self, env):
        self.events = env.events
        self.book = env.book
        if any(a.tick == b.tick for a, b in zip(self.events, self.events[1:])):
            raise ValueError("Simultaneous decisions have no course order")

    def play(self, policy):
        ledger = Ledger()
        counts = Counter(
            tracks=1,
            errors=sum(not e.grade for e in self.events),
            lessons=0,
            paired=0,
            checks=0,
            correct=0,
            target=0,
            paired_target=0,
            hidden=0,
            hidden_errors=0,
            prior=0,
            reused=0,
            new=0,
            repeated=0,
        )
        for event in self.events:
            ledger, menu, delta = submit(self.book, ledger, event)
            counts.update(delta)
            if menu:
                action = policy(self.book, ledger.context, menu)
                if action not in menu:
                    raise ValueError("Unavailable lesson")
                role = self.book.role(ledger.context, action)
                counts.update(
                    lessons=1,
                    prior=int(role == "successful"),
                    reused=int(role == "demonstrated"),
                    new=int(role == "new_solution"),
                )
                ledger = request(self.book, ledger, action)
        counts["repeated"] = int(counts["lessons"] > 1)
        return counts

    def optimum(self, view="fixed"):
        """Maximum distinct paired follow-ups. Return every minimal order certificate."""

        @lru_cache(None)
        def visit(i, ledger):
            while i < len(self.events):
                ledger, menu, delta = submit(self.book, ledger, self.events[i])
                i += 1
                score = delta["paired"]
                if menu:
                    best = -1
                    choices = []
                    for a in menu:
                        value, options = visit(i, request(self.book, ledger, a))
                        if value > best:
                            best = value
                            choices = []
                        if value == best:
                            now = precedes(ledger.context, a, menu, view)
                            choices.extend(now | suffix for suffix in options)
                    return score + best, minimal(choices)
                if score:
                    rest, opts = visit(i, ledger)
                    return score + rest, opts
            return 0, (frozenset(),)

        return visit(0, Ledger())


def joint(sessions):
    """Exact contingent plan on a pool of records, with no future-specific choices.

    Decisions for identical visible histories must agree. Each recursion consumes
    every ensuing grade up to the next open decision, then partitions records by
    the actual visible history. Ties follow the course order. Training on a
    separate pool yields a deployable table. On an evaluation pool this is an
    optimistic upper bound and the returned table must stay private.
    """
    if not sessions:
        return 0, {}
    book = sessions[0].book
    if any(s.book is not book for s in sessions):
        raise ValueError("Only pool sessions of the same graph")

    @lru_cache(None)
    def solve(rows, initial):
        score = 0
        branches = {}
        for idx, pos in rows:
            ledger = initial
            events = sessions[idx].events
            while pos < len(events):
                ledger, menu, delta = submit(book, ledger, events[pos])
                score += delta["paired"]
                pos += 1
                if menu:
                    branches.setdefault(ledger, []).append((idx, pos))
                    break
        plan = {}
        for ledger, block in branches.items():
            ctx = ledger.context
            best = -1
            for a in book.menu(ctx):
                n, tail = solve(tuple(block), request(book, ledger, a))
                if n > best:
                    best = n
                    next_plan = {ctx: a, **tail}
            score += best
            for ctx, a in next_plan.items():
                if plan.setdefault(ctx, a) != a:
                    raise RuntimeError("Policy depends on unavailable evidence")
        return score, plan

    return solve(tuple((i, 0) for i in range(len(sessions))), Ledger())


def learned_plans(tasks):
    groups = {}
    for t in tasks:
        if all(a.tick < b.tick for a, b in zip(t.env.events, t.env.events[1:])):
            groups.setdefault(t.graph, []).append(Course(t.env))
    return {g: joint(rows)[1] for g, rows in groups.items()}


def contingent(plan, fallback):
    def choose(book, ctx, menu):
        if ctx in plan:
            return plan[ctx]
        return fallback(book, ctx, menu)

    return choose
