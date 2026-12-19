"""Integrated lesson. Find exact shortest jointly reusable excerpts, in source milliseconds."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import ulp


def ms(value):
    integer = round(value * 1000)
    if abs(integer / 1000 - value) > ulp(value):
        raise ValueError("Non-millisecond subtitle")
    return integer


def windows(spans, goal, topics):
    """Every useful interval can be trimmed to two subtitle boundaries."""
    events = sorted(
        (ms(a), ms(b), name) for name in (*sorted(topics), goal) for a, b in spans[name]
    )
    winners = {}
    for lo in sorted({a for a, b, name in events}):
        current = set()
        for hi, a, name in sorted((b, a, name) for a, b, name in events if a >= lo):
            current.add(name)
            if goal in current and len(current) > 1:
                mask = frozenset(current - {goal})
                row = hi - lo, lo, hi
                if mask not in winners or row < winners[mask]:
                    winners[mask] = row
    # Equal endpoints can add several cues. A full mask must reflect ALL contained lines.
    return {
        (lo, hi): frozenset(
            name for a, b, name in events if lo <= a and b <= hi and name != goal
        )
        for cost, lo, hi in winners.values()
    }


def merge_segments(plan):
    merged = []
    for b, lo, hi in sorted(plan):
        if merged and merged[-1][0] == b and lo <= merged[-1][2]:
            merged[-1] = (b, merged[-1][1], max(merged[-1][2], hi))
        else:
            merged.append((b, lo, hi))
    return tuple(merged)


def duration(plan):
    return sum(hi - lo for b, lo, hi in merge_segments(plan))


@dataclass
class Edit:
    clips: tuple
    assignment: dict
    possible: dict


class Editor:
    def __init__(self, library, goal, *, whole=False):
        self.whole = whole
        self.library = library
        self.goal = goal
        self.intervals = cache(self._intervals)
        self.compute = cache(self._compute)

    def _intervals(self, b, topics):
        if self.whole:
            return {tuple(map(ms, self.library.items[b]["bounds"])): topics}
        return windows(self.library.items[b]["spans"], self.goal, topics)

    def solve(self, choices, *, keep=None, strategy="exact"):
        pairs = frozenset((x, b) for x, a, b in choices)
        fixed = {x: b for x, b in (keep or {}).items() if (x, b) in pairs}
        return self.compute(
            frozenset((x, b) for x, b in pairs if x not in fixed or fixed[x] == b),
            strategy,
        )

    def _compute(self, pairs, strategy):
        topics = sorted({x for x, b in pairs})
        masks = {x: 1 << i for i, x in enumerate(topics)}
        groups = defaultdict(set)
        for x, b in pairs:
            groups[b].add(x)
        candidates = []
        for b in sorted(groups):
            for (lo, hi), xs in sorted(self.intervals(b, frozenset(groups[b])).items()):
                candidates.append((b, lo, hi, sum(masks[x] for x in xs)))
        full = (1 << len(topics)) - 1
        per_topic = {x: [r for r in candidates if r[3] & masks[x]] for x in topics}
        if strategy == "nearest":
            # Independent fixed case priorities, then jointly optimize all cuts within these assignments.
            fixed = frozenset(
                (x, min(rows, key=lambda r: (r[2] - r[1], r[0], r[1]))[0])
                for x, rows in per_topic.items()
            )
            return self.compute(fixed, "exact")
        if strategy == "greedy":
            left = full
            picks = []
            while left:
                clip = min(
                    (r for r in candidates if r[3] & left),
                    key=lambda r: (Fraction(r[2] - r[1], (r[3] & left).bit_count()), r),
                )
                picks.append(clip)
                left &= ~clip[3]
            # Refit timing using all selected lectures, allowing reassignment.
            allowed = {r[0] for r in picks}
            return self.compute(
                frozenset((x, b) for x, b in pairs if b in allowed), "exact"
            )
        if strategy != "exact":
            raise ValueError(strategy)

        @cache
        def solve(mask):
            if not mask:
                return 0, (), frozenset()
            pivot = min(
                (x for x in topics if masks[x] & mask), key=lambda x: len(per_topic[x])
            )
            best = None
            possible = set()
            chosen = ()
            for b, lo, hi, covered in per_topic[pivot]:
                tail, rest, support = solve(mask & ~covered)
                cost = hi - lo + tail
                if best is None or cost < best:
                    best = cost
                    chosen = ((b, lo, hi, covered),) + rest
                    possible = set()
                if cost == best:
                    possible.update(support)
                    possible.update((x, b) for x in topics if masks[x] & covered)
            return best, chosen, frozenset(possible)

        cost, rows, options = solve(full)
        plan = merge_segments(row[:3] for row in rows)
        if cost != duration(plan):
            raise RuntimeError("A cheaper merged interval exists")
        assignment = {
            x: next(b for b, lo, hi, m in rows if m & masks[x]) for x in topics
        }
        possible = {x: frozenset(b for y, b in options if y == x) for x in topics}
        return Edit(plan, assignment, possible)


def contains(span_list, lo, hi):
    return any(lo <= ms(a) and ms(b) <= hi for a, b in span_list)


def verify(library, goal, legal, clips, claims, *, whole=False):
    """Check explicit (topic, played anchor, case) claims against an independent ledger."""
    if not isinstance(clips, (list, tuple)) or not isinstance(claims, (list, tuple)):
        return False
    if not legal or not clips or not claims:
        return False
    supported = defaultdict(set)
    for clip in clips:
        if (
            not isinstance(clip, (list, tuple))
            or len(clip) != 3
            or any(type(i) is not int for i in clip)
        ):
            return False
        b, lo, hi = clip
        if b not in library.cases or not 0 <= lo < hi:
            return False
        start, end = map(ms, library.items[b]["bounds"])
        if not start <= lo < hi <= end or (whole and (lo, hi) != (start, end)):
            return False
        spans = library.items[b]["spans"]
        if not contains(spans[goal], lo, hi):
            return False
        covered = {x for x, a, v in legal if v == b and contains(spans[x], lo, hi)}
        if not covered:
            return False
        supported[b].update(covered)
    seen = set()
    for claim in claims:
        if (
            not isinstance(claim, (list, tuple))
            or len(claim) != 3
            or type(claim[0]) is not str
            or any(type(i) is not int for i in claim[1:])
            or tuple(claim) not in legal
        ):
            return False
        x, _a, b = claim
        if x in seen or x not in supported[b]:
            return False
        seen.add(x)
    return seen == {x for x, a, b in legal}


def references(choices, edit):
    return sorted(
        (x, min(a for y, a, v in choices if y == x and v == b), b)
        for x, b in edit.assignment.items()
    )
