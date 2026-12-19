"""Optional first-error triage before the full day's work is opened.

An inspection discloses one existing answer. It never simulates what a learner
would have done on an unattempted question. Results are at learner-task-day level.
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from ..portfolio.audit import write
from ..portfolio.source import load
from .audit import observed_delta
from .core import cost, exact


class Desk:
    """Evaluator only. Controllers get the question menu and inspected results."""

    def __init__(self, menu, labels):
        if (
            menu.keys() != labels.keys()
            or not all(menu.values())
            or any(y not in (0, 1) for y in labels.values())
        ):
            raise ValueError("Invalid menu")
        self.menu = menu
        self._labels = labels
        self.inspected = {}
        self.errors = set()

    def remaining(self):
        return {
            q: nodes - self.errors
            for q, nodes in self.menu.items()
            if q not in self.inspected and nodes - self.errors
        }

    def inspect(self, q):
        if q not in self.remaining():
            raise ValueError("Unavailable question")
        y = self._labels[q]
        self.inspected[q] = y
        if not y:
            self.errors.update(self.menu[q])
        return y

    def verify(self):
        # For every node cite an error, or have read all corresponding items.
        return all(
            q in self.inspected or nodes <= self.errors
            for q, nodes in self.menu.items()
        )


def hindsight(menu, labels):
    groups = defaultdict(set)
    for q, nodes in menu.items():
        for x in nodes:
            groups[x].add(q)
    failures = {
        x: frozenset(q for q in qs if not labels[q]) for x, qs in groups.items()
    }
    mandatory = set().union(*(groups[x] for x, qs in failures.items() if not qs))
    prices = dict.fromkeys(menu, 1)
    extra = exact({x: qs for x, qs in failures.items() if qs}, prices)[0]
    return len(mandatory) + cost(extra, prices)


def batches(data, scope):
    for e in data["episodes"]:
        if not all(data["paths"][e["tid"]].values()):
            continue
        history = {}
        for day, observed in e["series"]:
            delta = observed_delta(observed, scope)
            menu = defaultdict(set)
            labels = defaultdict(set)
            tags = defaultdict(set)
            for x, (_, questions) in delta.items():
                for q, y, refs in questions:
                    menu[q].add(x)
                    labels[q].add(y)
                    tags[q].update((v, term) for v, _, _, term in refs)
            if not menu:
                continue
            if any(len(s) != 1 for s in labels.values()):
                raise ValueError("Conflicting item outcomes")
            outcomes = {q: next(iter(s)) for q, s in labels.items()}
            earlier = set().union(*(links for y, links in history.values() if not y))
            yield e["row"], e["tid"], day, dict(menu), outcomes, tags, earlier
            for q, y in outcomes.items():
                history[q] = (y, tags[q])


def train(data, scope):
    # One label per source row, date and item, irrespective of how many T1 paths use it.
    lookup = defaultdict(dict)
    for row, tid, day, menu, labels, tags, earlier in batches(data, scope):
        for q, y in labels.items():
            lookup[q][row, day] = y
    return lookup


def rates(lookup):
    all_labels = [y for obs in lookup.values() for y in obs.values()]
    if not all_labels:
        raise ValueError("No development data")
    base = Fraction(all_labels.count(0), len(all_labels))
    return base, {
        q: Fraction(sum(not y for y in obs.values()), len(obs))
        for q, obs in lookup.items()
    }


def choose(method, menu, open_items, known, lookup, prior, tags, earlier):
    base, frequency = prior

    def rank(q):
        rate = frequency.get(q, base)
        if method == "order":
            return (q,)
        if method == "fixed":
            return (-rate * len(menu[q]), q)
        if method == "adaptive" and known:
            # Condition on already disclosed answers if the development data support it.
            candidates = lookup.get(q, {})
            scores = [
                y
                for key, y in candidates.items()
                if all(lookup.get(k, {}).get(key) == z for k, z in known.items())
            ]
            if scores:
                rate = Fraction(scores.count(0), len(scores))
        if method == "history":
            return (not bool(tags[q] & earlier), -rate * len(open_items[q]), q)
        if method not in ("adaptive", "live"):
            raise ValueError(method)
        return (-rate * len(open_items[q]), q)

    return min(open_items, key=rank)


def evaluate(train_data, data, scope):
    lookup = train(train_data, scope)
    prior = rates(lookup)
    total = Counter()
    rows = []
    for sid, tid, day, menu, labels, tags, earlier in batches(data, scope):
        best = hindsight(menu, labels)
        stats = Counter(
            dates=1,
            all_items=len(menu),
            oracle=best,
            branching=int(len(menu) > 1),
            errors=int(0 in labels.values()),
        )
        selected = {}
        for method in ("order", "fixed", "live", "adaptive", "history"):
            desk = Desk(menu, labels)
            while pending := desk.remaining():
                choice = choose(
                    method, menu, pending, desk.inspected, lookup, prior, tags, earlier
                )
                desk.inspect(choice)
            n = len(desk.inspected)
            if not desk.verify() or n < best:
                raise RuntimeError("Uncertified triage")
            stats[method] = n
            selected[method] = tuple(desk.inspected)
        stats["adaptive_changed"] = int(selected["live"] != selected["adaptive"])
        stats["adaptive_won"] = int(stats["adaptive"] < stats["fixed"])
        stats["adaptive_lost"] = int(stats["adaptive"] > stats["fixed"])
        total.update(stats)
        rows.append(dict(row=sid, tid=tid, day=day, **stats))
    return total, rows


def run(path):
    summary = []
    for route in ("official", "extended"):
        train_data = load(path, "development_" + route)
        data = load(path, "validation_" + route)
        for scope in ("all", "direct"):
            counts, rows = evaluate(train_data, data, scope)
            write(path / f"triage_{route}_{scope}.csv", rows)
            summary.append(dict(route=route, scope=scope, **counts))
    write(path / "triage.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)
