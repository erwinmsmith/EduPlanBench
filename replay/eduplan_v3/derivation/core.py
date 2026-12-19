"""Course-local, one-based item numbers. No grades in the conference specification."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rule:
    parents: tuple
    child: int
    prompt: str


@dataclass(frozen=True)
class Module:
    name: str
    course: str
    past: tuple
    rules: tuple

    @property
    def cases(self):
        return tuple(sorted({r.child for r in self.rules}))


def modules(library, labels):
    courses = {library[g].name: g for g in labels}
    for row in json.loads(Path(__file__).with_name("lessons.json").read_text()):
        g = courses[row["course"]]
        m = Module(
            row["name"],
            g,
            tuple(row["past"]),
            tuple(Rule(tuple(a), b, s) for a, b, s in row["rules"]),
        )
        known = set(m.past)
        if known.intersection(m.cases):
            raise ValueError("Historical case also under review")
        for r in m.rules:
            if (
                not r.prompt
                or not r.parents
                or r.child in r.parents
                or not set(r.parents) <= known
            ):
                raise ValueError("Invalid derivation")
            known.add(r.child)
        if any(i - 1 not in labels[g] for i in known):
            raise ValueError("Missing teaching material")
        yield m


@dataclass(frozen=True)
class Request:
    module: Module
    past: tuple
    cases: tuple


@dataclass(frozen=True)
class Task:
    owner: tuple
    request: Request
    history: tuple
    marks: tuple
    waves: tuple

    @property
    def old(self):
        return tuple(
            (i + 1, y)
            for b in self.history
            for i, y in b.marks
            if i + 1 in self.request.past
        )


def task(rec, m):
    if rec.course != m.course:
        return
    rows = {
        i + 1: (n, y)
        for n, b in enumerate(rec.stream)
        for i, y in b.marks
        if i + 1 in m.cases
    }
    if len({n for n, y in rows.values()}) < 2:
        return
    ids = tuple(sorted(rows))
    first = min(n for n, y in rows.values())
    history = rec.stream[:first]
    past = tuple(sorted(i + 1 for b in history for i, y in b.marks if i + 1 in m.past))
    if past:
        return Task(
            rec.owner,
            Request(m, past, ids),
            history,
            tuple(rows[i][1] for i in ids),
            tuple(rows[i][0] for i in ids),
        )


class Graph:
    """Compiled AND branches, alternative derivations and reverse probes."""

    def __init__(self, request, old, mode="thread"):
        if mode not in ("thread", "bank", "all"):
            raise ValueError(mode)
        self.mode = mode
        self.request = request
        self.ids = request.cases
        self.n = len(self.ids)
        self.full = (1 << self.n) - 1
        self.old = tuple(sorted(i for i, y in old if y))
        self.forward = [[] for _ in self.ids]
        self.backward = [{} for _ in self.ids]
        idx = {i: j for j, i in enumerate(self.ids)}
        for r in request.module.rules:
            if r.child not in idx:
                continue
            j = idx[r.child]
            mask = 0
            for i in r.parents:
                if i in idx:
                    self.backward[j].setdefault(idx[i], r)
                    mask |= 1 << idx[i]
            if all(i in idx or i in self.old for i in r.parents):
                self.forward[j].append((mask, r))

        # Optional, named comparisons can be asked after an error. They
        # are never forward prerequisites or a source of enrollment evidence.
        self.contrasts = [{} for _ in self.ids]
        for r in getattr(request.module, "contrasts", ()):
            if r.child in idx and r.parents[0] in idx:
                self.contrasts[idx[r.child]][idx[r.parents[0]]] = r

    def bridge(self, passed, failed, focus, j):
        for mask, rule in self.forward[j]:
            if mask & passed == mask and (
                not focus or self.mode != "thread" or mask & focus
            ):
                return "apply", rule
        for k, edges in enumerate(self.backward):
            if (failed if self.mode == "all" else focus & failed) & (
                1 << k
            ) and j in edges:
                return "trace", edges[j]
        for k, edges in enumerate(self.contrasts):
            if (failed if self.mode == "all" else focus & failed) & (
                1 << k
            ) and j in edges:
                return "contrast", edges[j]
        return "introduce", None

    def eligible(self, passed, failed, focus):
        return sum(
            1 << j
            for j in range(self.n)
            if not (passed | failed) & (1 << j)
            and self.bridge(passed, failed, focus, j)[1]
        )
