"""Allocate one learner's existing appointments across outstanding course goals."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .course_kt import Course, mask, update_axis
from .single_review import review


@dataclass(frozen=True)
class Goal:
    date: int
    unit: int
    axes: tuple
    public: np.ndarray
    sealed: np.ndarray

    @property
    def coordinates(self):
        """Represent a solo check by a two-bit function constant in the other bit."""
        if len(self.axes) == 2:
            return tuple(sorted(self.axes))
        if len(self.axes) != 1:
            raise ValueError("Expected a solo or paired target")
        k = self.axes[0]
        return (k, int(k == 0))


class Syllabus:
    """Factor by connected knowledge component, with a common practice budget."""

    def __init__(self, units, *, include_inactive=False, terminal_only=False):
        self.units = tuple(u for u in units if u.slots or include_inactive)
        if not any(u.slots for u in self.units):
            raise ValueError("No appointments")
        self.slots = Counter()
        self.local = defaultdict(list)
        self.local_courses = [Course(u) for u in self.units]
        self.local_options = {}
        self.tests = defaultdict(list)
        self.goals = []
        self.offsets = []
        self.skills = []
        self.bits = []
        self.inventory = []
        self.deadline = []
        # Each component's placeholder for the artificial exit is local.
        # Rejoin these at the end of the learner's entire course.
        last = max(
            v.date
            for u in self.units
            for v in u.visits
            if not v.tests or any(y is not None for *_, y in v.tests)
        )
        for i, u in enumerate(self.units):
            self.offsets.append(len(self.skills))
            for k, items in enumerate(u.tools):
                self.skills.append((i, k))
                self.inventory.append(len(items))
                self.deadline.append(-1)
                self.bits.append(mask(len(u.tools), k))
            for v in u.visits:
                if v.choices:
                    self.slots[v.date] += 1
                    self.local[v.date].append(i)
                for axes, p, q, y in v.tests:
                    date = v.date if y is not None else last + 1
                    goal = Goal(date, i, axes, p, q)
                    self.tests[date].append(goal)
                    if terminal_only and y is not None:
                        continue
                    self.goals.append(goal)
                    for k in axes:
                        key = self.offsets[i] + k
                        self.deadline[key] = max(self.deadline[key], date)
        self.deadline = np.array(self.deadline)
        self.inventory = np.array(self.inventory)
        self.days = sorted(self.slots)
        self.timeline = sorted(set(self.slots) | set(self.tests))
        self.remain = np.array(
            [sum(self.slots[t] for t in self.days if t >= d) for d in self.days]
        )
        self.live = self.deadline[None, :] > np.array(self.days)[:, None]
        if np.any(self.live @ self.inventory < self.remain):
            raise ValueError("No feasible full course")
        self.gains = {}
        self.terminal_only = terminal_only
        for t, day in enumerate(self.days):
            for k in np.flatnonzero(self.live[t] & (self.inventory > 0)):
                if terminal_only and t:
                    self.gains[t, k] = self.gains[0, k]
                    continue
                i, axis = self.skills[k]
                u = self.units[i]
                pending = [
                    g
                    for g in self.goals
                    if g.unit == i and g.date > day and axis in g.axes
                ]
                reward = np.stack(
                    [sum(g.public for g in pending), sum(g.sealed for g in pending)]
                )
                self.gains[t, k] = update_axis(reward, axis, u.move, False) - reward

    def local_choices(self, i, used):
        """Original dated menu with a feasible suffix, even for rare items."""
        key = (i, used)
        if key not in self.local_options:
            course = self.local_courses[i]
            self.local_options[key] = tuple(
                self.offsets[i] + k
                for k, nxt in course.actions(used)
                if sum(nxt) == course.h or self.local_choices(i, nxt)
            )
        return self.local_options[key]

    def restricted(self, day, slot, stock):
        i = self.local[day][slot]
        start = self.offsets[i]
        sl = slice(start, start + len(self.units[i].tools))
        used = self.inventory[sl] - stock[:, sl]
        result = np.zeros_like(stock, dtype=bool)
        for key in set(map(tuple, used)):
            which = self.local_choices(i, key)
            if not which:
                raise ValueError("No feasible local suffix")
            result[np.ix_(np.all(used == key, axis=1), which)] = True
        return result

    def eligible(self, t, capacity):
        """Nested future menus. Reserve sufficient inventory at every later deadline."""
        viable = (capacity > 0) & self.live[t]
        if not self.terminal_only and t + 1 < len(self.days):
            slack = capacity @ self.live[t + 1 :].T - self.remain[t + 1 :]
            if (slack < 0).any():
                raise ValueError("Expired schedule")
            blocked = (slack == 0).astype(int) @ self.live[t + 1 :]
            viable &= blocked == 0
        if not viable.any(axis=1).all():
            raise ValueError("No available appointment")
        return viable


def fixed_bound(c, *, sealed=True):
    """Upper bound for any open-loop schedule by fractional item counts.

    Each of four expected mastery-cell likelihoods after practice is determined
    by the two skill counts. For each assessment allow an arbitrary distribution
    over such counts, tying only its means to the fractional schedule.
    """
    weights = []
    constraints = []
    upper = []
    bounds = []

    def var(cost=0.0, limit=None):
        weights.append(-cost)
        bounds.append((0, limit))
        return len(weights) - 1

    x = {}
    for t, day in enumerate(c.days):
        for k in np.flatnonzero(c.live[t] & (c.inventory > 0)):
            x[day, k] = var()
        constraints.append(({x[d, k]: 1 for d, k in x if d == day}, c.slots[day]))
    for k, size in enumerate(c.inventory):
        if size:
            upper.append(
                ({idx: 1 for (d, skill), idx in x.items() if skill == k}, size)
            )
    groups = defaultdict(list)
    for g in c.goals:
        # Only the number of earlier appointments matters to this target.
        time = tuple(d for d in c.days if d < g.date)
        if time:
            groups[g.unit, g.coordinates, time].append(g)
    for (i, axes, dates), goals in groups.items():
        u = c.units[i]
        f = sum(g.sealed if sealed else g.public for g in goals)
        capacity = sum(c.slots[d] for d in dates)
        sums = {}
        counts = []
        for k in axes:
            key = c.offsets[i] + k
            counts.append(({x[d, key]: -1 for d in dates if (d, key) in x}, 0))
        mx, my = [min(c.inventory[c.offsets[i] + k], capacity) for k in axes]
        # Compress to a local two-skill chain. The other skills are marginalized.
        a, b = axes
        state = mask(len(u.tools), a) + 2 * mask(len(u.tools), b)
        init = np.bincount(state, weights=u.prior, minlength=4)
        reward = f[[0, 1 << a, 1 << b, (1 << a) + (1 << b)]]
        if not np.allclose(reward[state], f):
            raise ValueError("Nonlocal test likelihood")
        base = init @ reward
        px = init
        for sx in range(mx + 1):
            py = px
            for sy in range(min(my, capacity - sx) + 1):
                v = var(py @ reward - base)
                sums[v] = 1
                if sx:
                    counts[0][0][v] = sx
                if sy:
                    counts[1][0][v] = sy
                py = update_axis(py, 1, u.move)
            px = update_axis(px, 0, u.move)
        constraints.extend([*counts, (sums, 1)])

    def matrix(cons):
        rows, cols, values = [], [], []
        for row, (terms, _) in enumerate(cons):
            for col, value in terms.items():
                rows.append(row)
                cols.append(col)
                values.append(value)
        return coo_matrix(
            (values, (rows, cols)), shape=(len(cons), len(weights))
        ).tocsr(), [rhs for _, rhs in cons]

    a, b = matrix(upper)
    e, f = matrix(constraints)
    res = linprog(weights, a, b, e, f, bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return -res.fun


def dot(p, e):
    return np.einsum("ij,j->i", p, e)


def report(p, e, y):
    q = p * np.where(y[:, None], e, 1 - e)
    return q / q.sum(axis=1, keepdims=True)


def simulate(
    c,
    reps,
    seed,
    mode,
    default=None,
    *,
    shared=True,
    record=None,
    initial=None,
    selector=None,
):
    """All tests and assigned exercises on a date are reported together.
    Condition on generated reports, never the answers in the source file.
    """
    if mode not in (
        "fixed",
        "rolling",
        "without_pairs",
        "without_practice",
        "recent",
        "review",
        "returned",
    ):
        raise ValueError(mode)
    if selector is not None and mode == "review":
        raise ValueError("The review bound requires the default greedy planner")
    if mode == "review" and not shared:
        raise ValueError("Review is only defined on the shared syllabus")
    rng = np.random.default_rng(seed)

    def prior():
        return [np.tile(u.prior, (reps, 1)) for u in c.units]

    p = prior() if initial is None else [np.tile(v, (reps, 1)) for v in initial]
    q = prior()
    history = prior() if mode == "recent" else None
    stock = np.tile(c.inventory, (reps, 1))
    if mode == "review" and (default is None or len(default) != sum(c.slots.values())):
        raise ValueError("Supply a full default plan")
    total = np.zeros(reps)
    actions = []
    t = 0
    for day in c.timeline:
        if day > c.days[-1]:
            break
        jobs = []
        if c.slots[day]:
            if mode == "review":
                # Take the largest conditional value across all possible stopping
                # dates for this tape. A controller cannot see these future values.
                delta = review(c, t, p, q, stock, default[len(actions) :])
                total = np.maximum(total, delta)
            # Project expected transitions while allocating a simultaneous batch.
            # No same-day reports can enter this decision.
            forecast = p.copy()
            grade = q.copy()
            for slot in range(c.slots[day]):
                feasible = (
                    c.eligible(t, stock) if shared else c.restricted(day, slot, stock)
                )
                if mode == "review":
                    chosen = np.full(reps, default[len(actions)])
                    if not feasible[:, chosen[0]].all():
                        raise ValueError("Infeasible default")
                elif selector is not None:
                    chosen = selector(t, forecast, feasible)
                    if (
                        chosen.shape != (reps,)
                        or not np.issubdtype(chosen.dtype, np.integer)
                        or (chosen < 0).any()
                        or (chosen >= feasible.shape[1]).any()
                        or not feasible[np.arange(reps), chosen].all()
                    ):
                        raise ValueError("Infeasible selection")
                else:
                    value = np.full(feasible.shape, -np.inf)
                    for k in np.flatnonzero(feasible.any(axis=0)):
                        i, _ = c.skills[k]
                        value[:, k] = dot(forecast[i], c.gains[t, k][0])
                    value[~feasible] = -np.inf
                    chosen = value.argmax(axis=1)
                actions.append(chosen)
                for k in np.unique(chosen):
                    i, axis = c.skills[k]
                    loc = np.flatnonzero(chosen == k)
                    u = c.units[i]
                    used = c.inventory[k] - stock[loc, k]
                    emission = np.asarray(u.tools[axis])[used][:, c.bits[k]]
                    stock[loc, k] -= 1
                    if mode != "review":
                        total[loc] += dot(grade[i][loc], c.gains[t, k][1])
                        if record is not None:
                            record(day, k, loc, grade[i][loc])
                    for projected, original in ((forecast, p), (grade, q)):
                        if projected[i] is original[i]:
                            projected[i] = projected[i].copy()
                        projected[i][loc] = update_axis(projected[i][loc], axis, u.move)
                    jobs.append((loc, i, axis, emission))
            t += 1
        if mode == "recent":
            p = [v.copy() for v in history]
        # The same uniform draw is used by every policy for each dated test.
        for g in c.tests.get(day, ()):
            i = g.unit
            y = rng.random(reps) < dot(q[i], g.sealed)
            if mode != "fixed":
                q[i] = report(q[i], g.sealed, y)
            if mode != "fixed" and (mode != "without_pairs" or len(g.axes) == 1):
                p[i] = report(p[i], g.sealed if mode == "returned" else g.public, y)
        draws = rng.random((c.slots[day], reps))
        cursor = np.zeros(reps, dtype=int)
        for loc, i, axis, emission in jobs:
            y = draws[cursor[loc], loc] < np.einsum("ij,ij->i", q[i][loc], emission)
            cursor[loc] += 1
            if mode != "fixed":
                q[i][loc] = report(q[i][loc], emission, y)
            if mode not in ("fixed", "without_practice"):
                p[i][loc] = report(p[i][loc], emission, y)
        for loc, i, axis, _ in jobs:
            for state in (p, q, history) if history is not None else (p, q):
                state[i][loc] = update_axis(state[i][loc], axis, c.units[i].move)
    return total, np.array(actions)
