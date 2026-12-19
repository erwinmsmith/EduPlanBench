"""Shared interfaces for deployment-style replay and offline audits."""

from collections import defaultdict
from dataclasses import dataclass

from .core import Record, Replay, Syllabus


@dataclass
class Task:
    graph: str
    row: int
    env: Replay
    panel: str


def books(data):
    return {
        k: Syllabus(g, data["materials"], data.get("stems", {}), data["stems_by_key"])
        for k, g in data["graphs"].items()
    }


def courses(data, library, part):
    keys = {
        k: {h: i for i, h in enumerate(g["order"])} for k, g in data["graphs"].items()
    }
    for t in part["tracks"]:
        k = t["graph"]
        events = [
            Record(keys[k][h], y, tick, day, direct)
            for tick, day, items in t["series"]
            for h, (y, direct) in sorted(items.items())
        ]
        yield Task(
            k,
            t["row"],
            Replay(library[k], events, t["plays"]),
            data["graphs"][k]["panel"],
        )


def rank(book, ctx, act, mode):
    """Lexicographic teaching rules, no fitted reward coefficients."""
    target = act.route.chapter == book.end
    pair = act.example != -1
    known = book.role(ctx, act)
    size = len({book.family[j] for j in book.remaining(ctx, act)})
    if mode == "direct":
        return (pair, not target, act)
    if mode == "course":
        return (not pair, act)
    if mode == "destination":
        return (not target, not pair, act)
    if mode == "capacity":
        return (not target, not pair, -size, act)
    if mode == "memory":
        return (
            not target,
            not pair,
            known != "successful",
            known == "new_solution",
            -size,
            act,
        )
    raise ValueError(mode)


def fixed(mode):
    def choose(book, ctx, menu):
        return min(menu, key=lambda a: rank(book, ctx, a, mode))

    return choose


def evidence(level, ctx, a):
    if level == "history":
        return (ctx.history, tuple(sorted(ctx.demonstrated)), a)
    return (ctx.current, ctx.mode, a)


def train(tasks):
    """Development-only action rankings from the availability of a held-out destination."""
    from .core import search

    table = defaultdict(lambda: [0, 0])
    for t in tasks:
        book = t.env.book
        _, branch = search(t.env)
        for rec, state in t.env.roots():
            ctx = state.context
            for a in book.menu(ctx):
                can = branch(state, a)
                for level in ("case", "history"):
                    cell = table[t.graph, level, evidence(level, ctx, a)]
                    cell[0] += int(can.all_paired_target)
                    cell[1] += 1
    return dict(table)


def fitted(table, graph, personal):
    from fractions import Fraction

    def choose(book, ctx, menu):
        paired = [a for a in menu if a.example != -1]
        allowed = paired or menu
        levels = ("history", "case") if personal else ("case",)
        # Only compare alternatives on a level where all actions were supported.
        for level in levels:
            cells = {
                a: table.get((graph, level, evidence(level, ctx, a))) for a in allowed
            }
            if all(cells.values()):
                return min(
                    allowed,
                    key=lambda a: (-Fraction(*cells[a]), rank(book, ctx, a, "memory")),
                )
        return min(allowed, key=lambda a: rank(book, ctx, a, "memory"))

    return choose


def fixed_from_development(table, graph):
    """A single immutable priority per case. Filter only unavailable actions."""
    from fractions import Fraction

    def choose(book, ctx, menu):
        def priority(a):
            cell = table.get((graph, "case", (ctx.current, "repair", a)))
            return (a.example == -1, -Fraction(*cell) if cell else 0, a)

        return min(menu, key=priority)

    return choose
