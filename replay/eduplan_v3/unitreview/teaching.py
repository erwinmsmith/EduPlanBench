"""Deploy a fitted one-pass filter and audit actual corrections, including unseen rows."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import chain, permutations
from math import inf

from ..conference.core import Teacher, lesson, play, valid
from ..conference.orders import optimum


def fitted_filter(rows, need, n):
    """Conditional deletion from a single priority. No returning to skipped items.

    Move the first actual inspection to the front. After seeing y, every
    unfinished path has seen only y. One subsequence per y therefore suffices.
    """
    f, d, order, tree = optimum(rows, need, n)
    best = (f, order, (order[1:], order[1:]))
    if f == d or all((y,) * n in rows for y in (0, 1)):
        return best
    root = tree[0][0]
    for first in (root, *[i for i in range(n) if i != root]):
        pools = tuple(tuple(r for r in rows if r[first] == y) for y in (0, 1))
        force = tuple((y,) * n in pools[y] for y in (0, 1))

        @lru_cache(None)
        def tail(left, y, pool, force=force):
            if not pool:
                return 0, left
            if not left:
                return (0, ()) if force[y] else (inf, ())
            j, *rest = left
            remaining = tuple(rest)
            cost, follow = tail(remaining, y, tuple(r for r in pool if r[j] == y))
            keep = (cost + len(pool), (j, *follow))
            if force[y]:
                return keep
            skip = tail(remaining, y, pool)
            return skip if skip[0] < keep[0] else keep

        choices = permutations(i for i in range(n) if i != first)
        for rest in chain(tree[1:] if first == root else (), choices):
            a, b = (tail(rest, y, pools[y]) for y in (0, 1))
            total = len(rows) + a[0] + b[0]
            if total < best[0]:
                best = (total, (first, *rest), (a[1], b[1]))
                if total == d:
                    return best
    return best


def filtered(book, e, policy):
    _, order, tails = policy
    root = order[0]
    remaining = e.need
    opened = []
    for i in (root, *tails[e.answers[root]]):
        if not remaining:
            break
        y = e.answers[i]
        opened.append((e.menu.cases[i], y))
        remaining = remaining - {y}
    notes = {i: y for b in e.history for i, y in b.marks}
    links = lesson(book, e.menu, notes, opened)
    return len(opened), valid(book, e, opened, links)


def impact(library, rows, p, expected):
    totals = Counter(
        tasks=len(rows),
        wrong=0,
        fixed_corrections=0,
        adaptive_corrections=0,
        replaced=0,
        filter_cost=0,
        filter_invalid=0,
        filter_missing=0,
        all_items=0,
    )
    cache = {}
    reference = 0
    for e in rows:
        b = library[e.menu.course]
        key = e.bank, e.need
        if key not in cache:
            cache[key] = fitted_filter(p.rows.get(e.bank, ()), e.need, len(e.answers))
        reference += cache[key][0]
        cost, ok = filtered(b, e, cache[key])
        bad = {j for j, h in zip(e.menu.cases, e.answers, strict=True) if not h}
        totals.update(
            wrong=len(bad),
            filter_cost=cost,
            filter_invalid=int(not ok),
            filter_missing=0 if ok else len(e.answers) - cost,
            all_items=len(e.answers),
        )
        targets = []
        for method in ("fixed", "adaptive"):
            result = play(b, e, Teacher(b, p.choose(method)))
            corrected = {a.returned for a in result.links if a.returned in bad}
            targets.append(corrected)
            totals[method + "_corrections"] += len(corrected)
        totals["replaced"] += int(targets[0] != targets[1])
    if reference != expected:
        raise RuntimeError("Filter did not reproduce the exact archive bound")
    return totals


def course_replay(book, record, lessons, teacher):
    """Release each batch once. Only the selected marks are public before closure."""
    pending = {len(e.history): e for e in lessons}
    if len(pending) != len(lessons):
        raise ValueError("Need one rolling review per return")
    for n, batch in enumerate(record.stream):
        if n in pending:
            e = pending[n]
            if (
                e.history != record.stream[:n]
                or e.current != batch
                or any(
                    dict(batch.marks).get(i) != y
                    for i, y in zip(e.menu.cases, e.answers, strict=True)
                )
            ):
                raise ValueError("Review does not match this return")

            result = play(book, replace(e, history=()), teacher)
            if not result.passed:
                raise ValueError("Invalid lesson")
            yield result
        teacher.receive(batch)


def direction_ceiling(rows, k):
    """Can a short history recover only which directions to seek, ignoring old roles?"""
    seen = defaultdict(Counter)
    for e in rows:
        key = (
            e.menu,
            tuple(b.shape for b in e.history),
            e.history[-k:] if k else (),
            e.current.shape,
        )
        seen[key][e.need] += 1
    return sum(max(counts.values()) for counts in seen.values())
