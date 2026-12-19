"""Action-dependent inspection of graded submissions. No counterfactual responses."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from ..portfolio.source import load
from .audit import csv_file
from .core import Graph


class Inbox:
    """The controller sees the menu and requests individual grades from the evaluator."""

    def __init__(self, topics, history, answers):
        self.topics = topics
        self._hidden = dict(answers)
        self.seen = defaultdict(set)
        self.opened = {}
        for h, y in history.items():
            if h not in answers:
                self._mark(h, y)

    def _mark(self, h, y):
        for x in self.topics[h]:
            self.seen[x].add(y)

    def menu(self):
        return {
            h: {
                x: frozenset(self.seen[x])
                for x in self.topics[h]
                if len(self.seen[x]) < 2
            }
            for h in self._hidden
            if any(len(self.seen[x]) < 2 for x in self.topics[h])
        }

    def inspect(self, h):
        if h not in self.menu():
            raise ValueError("Not an outstanding inspection")
        y = self._hidden.pop(h)
        self.opened[h] = y
        self._mark(h, y)
        return y


def play(topics, history, answers, choose):
    env = Inbox(topics, history, answers)
    while menu := env.menu():
        h = choose(menu)
        env.inspect(h)
    return list(env.opened.items())


def frequencies(part):
    # A row linked to several goals/editions contributes once per submitted item/day.
    seen = set()
    rates = defaultdict(Counter)
    for ep in part["episodes"]:
        for day, delta in ep["series"]:
            for h, (y, o) in delta.items():
                key = ep["row"], day, h
                if key not in seen:
                    rates[h][y] += 1
                    seen.add(key)
    return {h: Fraction(c[0], c.total()) for h, c in rates.items()}


def mixed_cost(rows):
    """Exact retrospective comparison for ONE topic, identical menu and no prior evidence.

    For a non-uniform row the cost through a prefix is its length until the
    first opposite grade. Uniform rows require all items and are removed as
    a constant. A fixed list has one suffix. A branching policy may condition
    its suffix on the first revealed outcome. No lookahead at deployment.
    """
    n = len(rows[0])
    mixed = [v for v in rows if len(set(v)) > 1]
    base = n * (len(rows) - len(mixed))
    if not mixed:
        return base, base
    # Duplicate columns on mixed rows never need to be queried before a distinct one.
    columns = sorted(set(zip(*mixed, strict=True)))
    full = (1 << len(mixed)) - 1
    masks = [sum(y << j for j, y in enumerate(col)) for col in columns]

    @lru_cache(None)
    def best(zeros, ones):
        if not zeros | ones:
            return 0
        return (
            zeros.bit_count()
            + ones.bit_count()
            + min(
                best(zeros & ~m, ones & m) for m in masks if (zeros & m) or (ones & ~m)
            )
        )

    start = base + len(mixed)
    fixed = start + min(best(full ^ m, m) for m in masks)
    branching = start + min(best(full ^ m, 0) + best(0, m) for m in masks)
    return fixed, branching


def policies(rates, initial, course):
    # Preserve the development ordering throughout, skipping resolved items.
    def priority(h):
        return (len(initial[h]), h in rates, rates.get(h, 0), -course[h])

    def conditional(menu):
        def score(item):
            if item not in rates:
                return (len(menu[item]), False, 0, -course[item])
            want = sum(
                (1 - rates[item] if 0 in have else rates[item])
                for have in menu[item].values()
            )
            return (len(menu[item]), True, want, -course[item])

        return max(menu, key=score)

    def fixed(menu):
        return max(menu, key=priority)

    def counter(menu):
        return min(menu, key=course.get)

    return fixed, conditional, counter


def audit(folder):
    data = load(folder, "catalog")
    graphs = {k: Graph(g, data["materials"]) for k, g in data["graphs"].items()}
    rates = frequencies(load(folder, "development"))
    result = []
    for split in ("development", "validation", "fresh"):
        part = load(folder, split)
        for orig in (True, False):
            groups = defaultdict(list)
            total = Counter()
            for e in part["episodes"]:
                graph = graphs[e["graph"]]
                if (graph.spec["panel"] != "course") != orig:
                    continue
                memory = {}
                topics = {h: xs for h, (u, xs) in graph.nodes.items()}
                if graph.skills is not None:
                    topics = {
                        h: [(x, op) for x in xs for op in (graph.skills[h] or [h])]
                        for h, xs in topics.items()
                    }
                for day, batch in e["series"]:
                    delta = {h: y for h, (y, o) in batch.items()}
                    prior = memory.copy()
                    memory.update(delta)
                    keys = graph.active(memory).keys()
                    answers = {h: y for h, y in delta.items() if h in keys}
                    if not answers:
                        continue
                    history = {
                        h: y for h, y in prior.items() if h in keys and h not in answers
                    }
                    menu = Inbox(topics, history, answers).menu()
                    course = {h: i for i, h in enumerate(graph.order)}
                    fixed, conditional, counter = policies(rates, menu, course)
                    a = play(topics, history, answers, fixed)
                    b = play(topics, history, answers, conditional)
                    c = play(topics, history, answers, counter)
                    total.update(
                        states=1,
                        available=len(answers),
                        course_order=len(c),
                        fixed=len(a),
                        adaptive=len(b),
                        better=int(len(b) < len(a)),
                        worse=int(len(b) > len(a)),
                        tied=int(len(a) == len(b)),
                        different=int(a != b),
                    )
                    for x in {x for h in answers for x in topics[h]}:
                        items = tuple(sorted(h for h in answers if x in topics[h]))
                        if any(x in topics[h] for h in history):
                            continue
                        groups[e["graph"], x, items].append(
                            tuple(answers[h] for h in items)
                        )
            for rows in groups.values():
                a, b = mixed_cost(rows)
                total.update(
                    topic_menus=1,
                    shared=int(len(rows) > 1),
                    exact_fixed=a,
                    exact_branch=b,
                    gap=int(a > b),
                )
            result.append(
                dict(split=split, panel="original" if orig else "course", **total)
            )
    csv_file(folder / "inquiry.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
