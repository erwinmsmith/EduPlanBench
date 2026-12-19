"""Active review of a returned sequence, with optimal fixed and adaptive controls."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise, permutations

from .core import Goal, routes


@dataclass(frozen=True)
class Series:
    course: str
    operation: str
    cases: tuple[int, ...]
    grades: tuple[int, ...]
    roster: tuple
    first: tuple

    @property
    def menu(self):
        return self.course, self.operation, self.cases


def series(course, book, stream):
    """All starting cases. Do not order concurrent probes or bridge missing links."""
    for n, ret in enumerate(stream):
        for i, h in ret.marks:
            options = defaultdict(dict)
            for m in range(n + 1, len(stream)):
                for j, y in stream[m].marks:
                    for route in routes(book, Goal(i, j)):
                        options[route.skill][m, j] = y
            for skill, pts in options.items():
                if len({m for m, j in pts}) < len(pts):
                    yield "concurrent"
                    continue
                cases = (i, *(j for m, j in pts))
                if any(
                    not any(r.skill == skill for r in routes(book, Goal(a, b)))
                    for a, b in pairwise(cases)
                ):
                    yield "unlinked"
                    continue
                end = max(pts)[0]
                yield Series(
                    course,
                    skill,
                    cases,
                    (h, *pts.values()),
                    tuple(b.shape for b in stream[n : end + 1]),
                    stream[: n + 1],
                )


def change(seen):
    """Only a neighboring observed change can close a review early."""
    return next(
        (
            (j, j + 1)
            for j, (a, b) in enumerate(pairwise(seen))
            if a is not None and b is not None and a != b
        ),
        None,
    )


def opened(seen, i, value):
    if not 0 <= i < len(seen) or seen[i] is not None or value not in (0, 1):
        raise ValueError("Invalid inspection")
    return seen[:i] + (value,) + seen[i + 1 :]


@dataclass(frozen=True)
class Report:
    inspections: tuple
    contrast: tuple | None
    explain: tuple
    repair: tuple


def inspect(s, choose):
    """A strategy sees the syllabus menu, earlier grade and requested marks only."""
    state = (s.grades[0],) + (None,) * (len(s.grades) - 1)
    log = []
    while None in state and change(state) is None:
        j = choose(s.menu, state)
        if type(j) is not int or not 0 <= j < len(state) or state[j] is not None:
            raise ValueError("Select an unopened assessment")
        log.append(j)
        state = opened(state, j, s.grades[j])
    witness = change(state)
    use = witness or range(len(state))
    return Report(
        tuple(log),
        witness,
        tuple(s.cases[j] for j in use if state[j]),
        tuple(s.cases[j] for j in use if not state[j]),
    )


def priority(order):
    return lambda menu, state: next(i for i in order if state[i] is None)


def cost(group, choose):
    return sum(len(inspect(s, choose).inspections) for s in group)


def order(group):
    """Hindsight lower bound for any single priority. Early stopping is free."""
    positions = range(1, len(group[0].cases))
    return min((cost(group, priority(p)), p) for p in permutations(positions))


def planner(group):
    """Exact deterministic decision tree on empirical training support only."""
    counts = Counter(s.grades for s in group)

    @lru_cache(None)
    def best(state):
        if None not in state or change(state) is not None:
            return 0, None
        weight = sum(
            n
            for g, n in counts.items()
            if all(x is None or x == y for x, y in zip(state, g, strict=True))
        )
        if not weight:
            return 0, state.index(None)
        return min(
            (weight + sum(best(opened(state, j, v))[0] for v in (0, 1)), j)
            for j, x in enumerate(state)
            if x is None
        )

    return lambda menu, state: best(state)[1]


def groups(rows, view):
    result = defaultdict(list)
    for r in rows:
        key = r.menu
        if view in ("roster", "history"):
            key = (*key, r.roster)
        if view == "history":
            key = (*key, r.first)
        result[key].append(r)
    return result


def bounds(rows, view):
    counts = Counter(
        series=len(rows),
        multiple=sum(len(s.cases) > 2 for s in rows),
        available=sum(len(s.cases) - 1 for s in rows),
        changes=sum(len(set(s.grades)) > 1 for s in rows),
        chronological=cost(rows, lambda menu, state: state.index(None)),
        fixed=0,
        initial=0,
        adaptive=0,
        strict_groups=0,
    )
    branches = []
    for group in groups(rows, view).values():
        f, sequence = order(group)
        initial = sum(
            order(q)[0] for h in (0, 1) if (q := [r for r in group if r.grades[0] == h])
        )
        search = planner(group)
        d = cost(group, search)
        if not d <= initial <= f:
            raise RuntimeError("Inconsistent search bounds")
        counts.update(
            fixed=f, initial=initial, adaptive=d, strict_groups=int(d < initial)
        )
        if d < initial:
            branches.append(
                {
                    "course": group[0].course,
                    "operation": group[0].operation,
                    "items": [i + 1 for i in group[0].cases],
                    "priority": sequence,
                    "fixed": f,
                    "initial": initial,
                    "adaptive": d,
                    "trials": [
                        {"grades": s.grades, "lookups": inspect(s, search).inspections}
                        for s in group
                    ],
                }
            )
    return dict(counts), branches


def held_out(train, test):
    prior = groups(train, "menu")
    out = Counter(
        total=len(test), known=0, fixed=0, initial=0, adaptive=0, chronological=0
    )
    for menu, group in groups(test, "menu").items():
        rows = prior.get(menu, [])
        default = tuple(range(1, len(group[0].cases)))
        common = order(rows)[1] if rows else default
        first = {
            h: order(sub)[1]
            if (sub := [s for s in rows if s.grades[0] == h])
            else common
            for h in (0, 1)
        }

        def initial(menu, state, first=first):
            return priority(first[state[0]])(menu, state)

        out.update(
            known=len(group) if rows else 0,
            fixed=cost(group, priority(common)),
            initial=cost(group, initial),
            adaptive=cost(group, planner(rows)),
            chronological=cost(group, priority(default)),
        )
    return dict(out)
