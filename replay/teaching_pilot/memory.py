"""Information needed to reconstruct a two-way contrast menu with no prior reservations."""

from collections import Counter, defaultdict
from math import prod
from statistics import fmean, median


def configurations(edges, visible):
    """Count distinct directed cuts as unseen binary marks vary, with visible grades held fixed."""
    graph = defaultdict(set)
    for i, j in edges:
        graph[i].add(j)
        graph[j].add(i)
    factors = []
    unseen = set(graph)
    while unseen:
        root = unseen.pop()
        component = {root}
        todo = [root]
        while todo:
            more = graph[todo.pop()] & unseen
            unseen -= more
            component.update(more)
            todo.extend(more)
        n = len(component - visible)
        factors.append(2**n - int(component.isdisjoint(visible)))
    return prod(factors)


def sizes(c):
    dates = {i: w for w, b in enumerate(c.calendar) for i in b}
    active = defaultdict(set)
    routes = set(c.routes)
    for r in routes:
        a, b, q = r.problem, r.example, r.check
        if type(r)(b, a, q) not in routes:
            raise ValueError("Two-way comparisons required")
        if dates[a] < dates[b]:
            for w in range(dates[b] + 1, dates[q] + 1):
                active[w].add((a, b))
    for w, b in enumerate(c.calendar):
        if any(r.check in b for r in routes):
            visible = set(c.landmarks) | set(c.calendar[w - 1])
            count = configurations(active[w], visible)
            yield (count - 1).bit_length()


def describe(label, x):
    return {
        "unit": label,
        "n": len(x),
        "mean_bits": fmean(x),
        "median_bits": median(x),
        "above_two": sum(i > 2 for i in x),
        "zero": sum(i == 0 for i in x),
        "maximum": max(x),
    }


def max_cover(sets, choices):
    """Best coverage possible if an encoder may transmit one of choices messages."""
    if len(sets) <= choices:
        return len(sets)
    masks = defaultdict(int)
    for i, options in enumerate(sets):
        for action in options:
            masks[action] |= 1 << i
    unions = {0}
    for _ in range(choices):
        unions = {x | m for x in unions for m in masks.values()}
        if (1 << len(sets)) - 1 in unions:
            return len(sets)
    return max(map(int.bit_count, unions))


def menus(c, history):
    seen = {}
    latest = {}
    future = defaultdict(set)
    index = {i: w for w, b in enumerate(c.calendar) for i in b}
    for r in c.routes:
        for w in range(max(index[r.problem], index[r.example]) + 1, index[r.check] + 1):
            future[w].add(r)
    for w, b in enumerate(history):
        if any(r.check in c.calendar[w] for r in future[w]):
            key = (
                c.calendar,
                w,
                tuple((i, seen[i]) for i in c.landmarks if i in seen),
                tuple(latest.items()),
            )
            yield (
                key,
                frozenset(
                    r for r in future[w] if not seen[r.problem] and seen[r.example]
                ),
            )
        latest = dict(b)
        seen.update(latest)


def memory_checks(structure, actions):
    rows = []
    for n in (0, 1, 2, 3):
        capacity = 2**n
        missed = sum(
            len(options) - sum(v for _, v in Counter(options).most_common(capacity))
            for options in structure.values()
        )
        failures = sum(
            len(sets) - max_cover(sets, capacity) for sets in actions.values()
        )
        rows.append(
            {
                "extra_bits": n,
                "max_menus_observed": max(len(set(g)) for g in structure.values()),
                "states": sum(map(len, structure.values())),
                "menu_losses": missed,
                "probes": sum(map(len, actions.values())),
                "action_losses": failures,
            }
        )
    return rows


def slots(c, capacity, rates, mode):
    """Public eviction schedule. Slot addresses cannot encode any private observation."""
    pending = Counter()
    remove = defaultdict(Counter)
    for r in c.routes:
        for i in (r.problem, r.example):
            pending[i] += 1
            remove[r.check][i] += 1
    keep = set()
    for w, now in enumerate(c.calendar):
        if w >= 2:
            keep.update(c.calendar[w - 2])
        candidates = {i for i in keep if i not in c.landmarks and pending[i] > 0}

        def rank(i):
            importance = pending[i]
            if mode == "uncertainty":
                importance *= min(rates[i, 1], rates[i, 0])
            return -importance, i

        keep = set(sorted(candidates, key=rank)[:capacity])
        yield frozenset(keep)
        for k in now:
            pending.subtract(remove[k])
