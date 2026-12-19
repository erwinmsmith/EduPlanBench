"""Retrospective controls only. A controller never has access to these groups."""

from collections import Counter, defaultdict

from .core import cost, exact


class Inventory:
    """Minimum universal repertoire, allowing unlimited reuse and deletion."""

    def __init__(self):
        self.obligations = set()
        self.peak_count = 0
        self.peak_duration = 0
        self.days = 0

    def add(self, reqs, count, duration):
        self.obligations.update(reqs.values())
        self.peak_count = max(self.peak_count, count)
        self.peak_duration = max(self.peak_duration, duration)
        self.days += 1

    def assess(self, prices, units, prefix):
        if self.days < 2:
            return Counter()
        # Any superset of an existing requirement is automatically satisfied.
        rows = {}
        for vs in sorted(self.obligations, key=len):
            if not any(other <= vs for other in rows.values()):
                rows[len(rows)] = vs
        count = cost(exact(rows, units)[0], units)
        duration = cost(exact(rows, prices)[0], prices)
        if count < self.peak_count or duration < self.peak_duration:
            raise RuntimeError("Invalid repertoire")
        return Counter(
            {
                prefix + "_groups": 1,
                prefix + "_larger": int(count > self.peak_count),
                prefix + "_longer": int(duration > self.peak_duration),
                prefix + "_count": count,
                prefix + "_peak_count": self.peak_count,
                prefix + "_ms": duration,
                prefix + "_peak_ms": self.peak_duration,
            }
        )


def observation(delta, *, sealed):
    return tuple(
        (
            x,
            tuple(sorted(vs)),
            tuple(
                (q, None if sealed else y, tuple(sorted(tuple(r) for r in links)))
                for q, y, links in sorted(items)
            ),
        )
        for x, (vs, items) in sorted(delta.items())
    )


class Contrast:
    """Hold the complete visible prefix fixed before results of today's work arrive."""

    def __init__(self):
        self.groups = defaultdict(Counter)

    def add(self, past, day, view, reqs):
        if any(qs for vs, qs in view.values()):
            key = tuple(past), day, observation(view, sealed=True)
            # Distinct sets of required correction claims cannot share a valid complete action.
            errors = frozenset((r.node, r.key) for r in reqs if r.mode == "correct")
            self.groups[key][errors] += 1

    def assess(self):
        c = Counter()
        for histogram in self.groups.values():
            n = sum(histogram.values())
            c["pregrade_max"] += max(histogram.values())
            if n > 1:
                c["repeated_prefix"] += 1
                c["repeated_examples"] += n
                if len(histogram) > 1:
                    c["feedback_conflict"] += 1
                    c["conflicting_examples"] += n
        return c
