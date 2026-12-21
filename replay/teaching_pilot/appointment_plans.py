"""Exact value of a second scheduling decision under independent archive draws."""

import heapq
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache

from .consult_study import courses
from .workshop_actor import dump


def histories(records, outcomes):
    """Only public feedback may split a belief. Credits are never observations."""
    data = []
    for row, grades in zip(records, outcomes, strict=True):
        stream = []
        for k, (r, g) in enumerate(zip(row, grades, strict=True)):
            next_card = row[k + 1]["preview"] if k + 1 < len(row) else None
            stream.append(
                (
                    dump([r["reply"], r["finished"], next_card]),
                    int(g["status"] == "accepted"),
                )
            )
        data.append(stream)
    return data


def scaled(numerator, denominator):
    value, rest = divmod(numerator, denominator)
    if rest:
        raise ArithmeticError("Incomplete posterior denominator")
    return value


class Calendar:
    """One independent hidden dialogue per pupil. A visit advances only that pupil."""

    def __init__(self, pupils):
        self.h = max(len(row) for variants in pupils for row in variants)
        self.worlds = math.prod(len(variants) for variants in pupils)
        # Every local posterior is uniform on a subset of one learner's records.
        self.scale = math.prod(math.lcm(*range(1, len(v) + 1)) for v in pupils)
        self.pool = [(0, ((0, 1, 1),))]
        self.last = [0]
        self.first = [self.h + 1]
        self.codes = {}
        self.root = tuple(self._belief(tuple(variants), 0) for variants in pupils)
        self.expected = cache(self._expected)
        self.booked = cache(self._booked)
        self.dynamic = cache(self._dynamic)
        self.duration = cache(self._duration)
        self.reserve = cache(self._reserve)
        self.once = cache(lambda s, h: self.optimize(s, h, False))
        self.contingent = cache(self._contingent)

    def _belief(self, group, k):
        if any(k == len(r) for r in group):
            if any(k != len(r) for r in group):
                raise ValueError("Unobserved departures")
            return 0
        branches = defaultdict(list)
        gains = 0
        for row in group:
            obs, value = row[k]
            branches[obs].append(row)
            gains += value
        masses = Counter()
        for subset in branches.values():
            masses[self._belief(tuple(subset), k + 1)] += Fraction(
                len(subset), len(group)
            )
        transitions = tuple(
            (z, p.numerator, p.denominator) for z, p in sorted(masses.items())
        )
        key = (scaled(self.scale * gains, len(group)), transitions)
        if key not in self.codes:
            self.codes[key] = len(self.pool)
            self.pool.append(key)
            last = max(self.last[z] for z in masses)
            self.last.append(1 + last if gains or last else 0)
            self.first.append(1 if gains else 1 + min(self.first[z] for z in masses))
        return self.codes[key]

    def normalize(self, state):
        return tuple(sorted(x for x in state if self.last[x]))

    def _expected(self, x, h):
        if h == 0 or not self.last[x]:
            return 0
        r, d = self.pool[x]
        return r + sum(scaled(self.expected(y, h - 1) * p, q) for y, p, q in d)

    def _booked(self, s, h):
        if not s or not h:
            return 0
        return max(
            self.expected(s[0], k) + self.booked(s[1:], h - k)
            for k in range(min(h, self.last[s[0]]) + 1)
        )

    def _dynamic(self, s, h):
        if not s or not h:
            return 0
        if h == 1:
            return max(self.pool[x][0] for x in s)
        if any(self.first[x] > h for x in s):
            return self.dynamic(tuple(x for x in s if self.first[x] <= h), h)
        best = 0
        for i, x in enumerate(s):
            if i and x == s[i - 1]:
                continue
            rest = tuple(j for j in s[:i] + s[i + 1 :] if self.first[j] < h)
            r, d = self.pool[x]
            value = r
            for y, p, q in d:
                nxt = tuple(sorted(rest + (y,))) if self.first[y] < h else rest
                value += scaled(self.dynamic(nxt, h - 1) * p, q)
            best = max(best, value)
        return best

    def _duration(self, x, quota):
        """Distribution of paid periods consumed by a learner's first quota bookings."""
        if not x or not quota:
            return ((0, Fraction(1)),)
        masses = Counter()
        for y, p, q in self.pool[x][1]:
            for paid, prob in self.duration(y, quota - 1):
                masses[1 + paid] += prob * Fraction(p, q)
        return tuple(sorted(masses.items()))

    def _reserve(self, s, h):
        """Fixed calendar with free skips. A prefix only needs its booking counts.

        The next booking of j can earn its marginal reward if the other learners
        used at most h-1-quota[j] periods. Their durations are independent of j.
        There is no conditioning on hidden grades or on a future departure.
        """
        baseline = self.booked(s, h)
        if baseline == self.dynamic(s, h):
            return baseline
        people = tuple(x for x in s if self.first[x] <= h)
        if all(
            self.duration(x, min(self.last[x], h))[0][0] == min(self.last[x], h)
            for x in s
        ):
            return baseline
        limits = tuple(min(self.last[x], h) for x in people)
        costs = [
            [self.duration(x, n) for n in range(k + 1)] for x, k in zip(people, limits)
        ]
        gains = [
            [self.expected(x, n + 1) - self.expected(x, n) for n in range(k)]
            for x, k in zip(people, limits)
        ]

        @cache
        def spare(counts, own):
            left = h - sum(counts) - own
            if left > 0:
                return Fraction(1)
            dist = {0: Fraction(1)}
            for i, n in enumerate(counts):
                if len(costs[i][n]) == 1:
                    left += n - costs[i][n][0][0]
                    continue
                temp = Counter()
                for k, pr in costs[i][n]:
                    for a, b in dist.items():
                        temp[n - k + a] += pr * b
                dist = temp
            return sum((v for n, v in dist.items() if n + left > 0), Fraction(0))

        @cache
        def best(counts):
            if sum(costs[i][n][0][0] for i, n in enumerate(counts)) >= h:
                return 0
            value = 0
            for i, n in enumerate(counts):
                if n == limits[i]:
                    continue
                head, tail = counts[:i], counts[i + 1 :]
                gain = gains[i][n]
                if gain and sum(counts) >= h:
                    # Ignore j's own departures. Its marginal gain is already
                    # zero when that visit cannot be served.
                    prob = spare(head + (0,) + tail, n)
                    gain = scaled(gain * prob.numerator, prob.denominator)
                value = max(value, gain + best(head + (n + 1,) + tail))
            return value

        result = best((0,) * len(people))
        best.cache_clear()
        spare.cache_clear()
        return result

    def _contingent(self, s, h):
        return self.optimize(s, h, True)

    def optimize(self, initial, horizon, skip):
        """Branch and bound over default calendars. Do not preselect the switch time.

        With a partial calendar, give an unrestricted scheduler every remaining
        slot at its end. This is an upper bound for every completion. With one
        revision left, allow a switch to the best fixed suffix after every
        observed prefix. Once switched, the suffix has no more revisions.
        """
        state = self.normalize(initial)
        if not horizon or not state:
            return 0
        lower = self.booked(state, horizon)
        if skip:
            lower = max(self.reserve(state, horizon), self.once(state, horizon))
        ceiling = self.dynamic(state, horizon)
        if lower == ceiling:
            return lower

        # zero means a departed learner. A live pupil with no further credit
        # can still consume a booked period until the archived dialogue ends.
        @cache
        def value(s, h, prefix):
            active = self.normalize(s)
            if h == 0 or not active:
                return 0, True
            if not prefix:
                return self.dynamic(active, h), False
            j = prefix[0]
            x = s[j]
            if not x and skip:
                return value(s, h, prefix[1:])
            today, transitions = self.pool[x]
            covered = True
            for y, p, q in transitions:
                future, complete = value(s[:j] + (y,) + s[j + 1 :], h - 1, prefix[1:])
                today += scaled(future * p, q)
                covered &= complete
            switch = self.reserve(active, h) if skip else self.booked(active, h)
            if switch >= today:
                return switch, True
            return today, covered

        queue = [(-ceiling, ())]
        while queue:
            bound, prefix = heapq.heappop(queue)
            if -bound <= lower:
                break
            used = Counter(prefix)
            symmetric = set()
            for j, x in enumerate(state):
                if used[j] >= self.last[x]:
                    continue
                if not used[j]:
                    if x in symmetric:
                        continue
                    symmetric.add(x)
                longer = prefix + (j,)
                score, complete = value(state, horizon, longer)
                if score <= lower:
                    continue
                if (
                    complete
                    or (not skip and len(longer) == horizon)
                    or len(longer) == sum(self.last[v] for v in state)
                ):
                    lower = score
                else:
                    heapq.heappush(queue, (-score, longer))
            value.cache_clear()
        return lower

    def report(self):
        state = self.normalize(self.root)
        h = self.h
        raw = {"fixed": self.booked(state, h), "ongoing": self.dynamic(state, h)}
        raw["once"] = self.once(state, h)
        raw["skip"] = self.reserve(state, h)
        raw["skip_once"] = self.contingent(state, h)
        if not (
            raw["fixed"] <= raw["once"] <= raw["skip_once"] <= raw["ongoing"]
            and raw["fixed"] <= raw["skip"] <= raw["skip_once"]
        ):
            raise AssertionError("Invalid nesting of scheduling policies")
        counts = {}
        for k, v in raw.items():
            total, rem = divmod(v * self.worlds, self.scale)
            if rem:
                raise AssertionError("Nonintegral count over the archive product")
            counts[k] = total
        return {
            "combinations": self.worlds,
            "periods": h,
            "counts": counts,
            "expected": {k: v / self.scale for k, v in raw.items()},
        }


def study(topics, records, outcomes, out):
    summary = {}
    for op, ids, _ in courses(topics):
        data = [histories(records[j], outcomes[j]) for j in ids]
        solver = Calendar(data)
        summary[op] = {"questions": ids, **solver.report()}
        print(op, summary[op], flush=True)
        (out / "plans.json").write_text(json.dumps(summary, indent=2) + "\n")
        solver.dynamic.cache_clear()
    return summary
