"""Compare all review dates on a common initial recommendation schedule."""

import numpy as np
from numba import njit


def projected(c, t, p, q):
    """Three coefficients per two-skill test. A fixed suffix attenuates the
    centered skill means and their cross moment by powers of the transition slope.
    """
    pending = [g for g in c.goals if g.date > c.days[t]]
    keys = []
    columns = []
    for g in pending:
        a, b = g.coordinates
        i = g.unit
        learn, retain = c.units[i].move
        slope = retain - learn
        center = learn / (1 - slope) if slope != 1 else 0.0
        x, y = a + c.offsets[i], b + c.offsets[i]
        keys.append((g.date, x, y))
        left, right = c.bits[x] - center, c.bits[y] - center
        moments = np.stack((left, right, left * right))

        def effect(beliefs, f, moments=moments, a=a, b=b, center=center):
            lo, hi_a, hi_b, both = f[[0, 1 << a, 1 << b, (1 << a) + (1 << b)]]
            cross = both - hi_a - hi_b + lo
            linear = np.array(
                [hi_a - lo + cross * center, hi_b - lo + cross * center, cross]
            )
            return np.einsum("ij,kj->ik", beliefs, moments) * linear

        columns.append(
            np.stack([effect(p[i], g.public), effect(q[i], g.sealed)], axis=1)
        )
    return np.array(keys), np.stack(columns, axis=1)


@njit
def compare(dates, keys, columns, capacity, deadline, decay, default):
    """For every possible review record choose a new non-adaptive suffix.
    Integrate both suffixes exactly, conditional on all reports to that date.
    """
    n = len(capacity)
    changes = np.zeros(len(columns))
    for r in range(len(columns)):
        stock = capacity.copy()
        revised = np.ones(n)
        original = np.ones(n)
        scores = np.zeros(n)
        for t, day in enumerate(dates):
            # At a tight deadline an action cannot consume a later topic.
            cutoff = deadline.max() + 1
            for u in range(t + 1, len(dates)):
                if dates[u] == day or dates[u] == dates[u - 1]:
                    continue
                remaining = 0
                for j in range(n):
                    if deadline[j] > dates[u]:
                        remaining += stock[j]
                if remaining == len(dates) - u:
                    cutoff = dates[u] + 1
                    break
            scores.fill(0.0)
            for j in range(len(keys)):
                date, x, y = keys[j]
                if date <= day:
                    continue
                f = columns[r, j, 0]
                scores[x] += (decay[x] - 1) * revised[x] * (f[0] + f[2] * revised[y])
                scores[y] += (decay[y] - 1) * revised[y] * (f[1] + f[2] * revised[x])
            k = -1
            for j in range(n):
                if (
                    stock[j]
                    and day < deadline[j] < cutoff
                    and (k < 0 or scores[j] > scores[k])
                ):
                    k = j
            if k < 0:
                raise ValueError("No feasible remainder")
            stock[k] -= 1
            revised[k] *= decay[k]
            original[default[t]] *= decay[default[t]]
            next_date = dates[t + 1] if t + 1 < len(dates) else -1
            for j in range(len(keys)):
                date, x, y = keys[j]
                if day < date and (next_date < 0 or date <= next_date):
                    f = columns[r, j, 1]
                    changes[r] += (
                        f[0] * (revised[x] - original[x])
                        + f[1] * (revised[y] - original[y])
                        + f[2] * (revised[x] * revised[y] - original[x] * original[y])
                    )
    return changes


def review(c, t, p, q, stock, default):
    if not (stock == stock[0]).all():
        raise ValueError("Expected a common default")
    keys, columns = projected(c, t, p, q)
    decay = np.array([c.units[i].move[1] - c.units[i].move[0] for i, _ in c.skills])
    dates = np.repeat(c.days[t:], [c.slots[d] for d in c.days[t:]])
    return compare(dates, keys, columns, stock[0], c.deadline, decay, default)
