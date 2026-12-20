"""Finite-horizon KT on both sides of an integrated test, with an optimized
single review date. Use the public belief to choose, the sealed one to grade.
"""

from dataclasses import dataclass
from functools import cache
from itertools import accumulate, combinations_with_replacement, product
from math import fsum, isclose


def expectation(x, y, form):
    return (1 - y) * ((1 - x) * form[0] + x * form[1]) + y * (
        (1 - x) * form[2] + x * form[3]
    )


def totals(forms):
    """Count likelihoods conditional on each joint mastery state. No independence
    shortcut across items after integrating out the shared latent skills.
    """
    p = [(1.0,) * 4]
    for form in forms:
        z = (0.0,) * 4
        p = [
            tuple(a * (1 - e) + b * e for a, b, e in zip(u, v, form, strict=True))
            for u, v in zip([*p, z], [z, *p], strict=True)
        ]
    return p


def posterior(a, b, form):
    mass = expectation(a, b, form)
    return mass, a * ((1 - b) * form[1] + b * form[3]) / mass


def practice(p, item, move, mark):
    if mark is None:
        mass = 1.0
    else:
        u, v = item if mark else (1 - item[0], 1 - item[1])
        mass = (1 - p) * u + p * v
        p = p * v / mass
    return mass, move[0] + (move[1] - move[0]) * p


def packet(p, items, move, blind=False):
    """Exact joint distribution of total successes and post-block mastery.
    Apply each calibrated transition, withholding every mark until the block ends.
    """
    if blind:
        for item in items:
            p = practice(p, item, move, None)[1]
        return ((1.0, p),)
    if len(items) == 1:
        return tuple(practice(p, items[0], move, y) for y in (0, 1))
    dist = [(1 - p, p)]
    for e in items:
        layer = [[0.0, 0.0] for _ in range(len(dist) + 1)]
        for n, weights in enumerate(dist):
            for z, mass in enumerate(weights):
                for y, r in enumerate((1 - e[z], e[z])):
                    layer[n + y][0] += mass * r * (1 - move[z])
                    layer[n + y][1] += mass * r * move[z]
        dist = layer
    return tuple((a + b, b / (a + b)) for a, b in dist)


def prefixes(start, end, n):
    """One representative per timing and exposure count. Practice on separate
    skills commutes until a mark is allowed to change the chosen sequence.
    """
    if not 0 < n < start + end:
        raise ValueError("Review must precede a pending exercise")
    for a, b in product(
        combinations_with_replacement((0, 1, 2), min(n, start)),
        combinations_with_replacement((0, 2), max(0, n - start)),
    ):
        yield a + b


@dataclass(frozen=True)
class Plan:
    public: float
    first: float
    second: float
    action: int = -1
    # All reachable opportunities at which changing an
    # observed mark changes the next selected exercise, across reachable paths.
    changes: frozenset = frozenset()
    any_change: float = 0.0
    repeated: float = 0.0


def solve(start, public, sealed, tools, move, before, after, *, sizes=None):
    """Compute feedback policies by exact integration. No simulated answers,
    reward adjustments or information about future test forms enter selection.
    """
    if min(before, after, len(sealed[0]), len(sealed[1])) < 1:
        raise ValueError("Empty teaching stage or assessment")
    horizon = before + after
    size = tuple(map(len, sealed))
    visible = tuple(tuple(map(float, e)) for e in public)
    actual = tuple(tuple(tuple(map(float, e)) for e in f) for f in sealed)
    mean = tuple(tuple(fsum(v) / len(f) for v in zip(*f, strict=True)) for f in actual)
    reports = tuple(zip(totals([visible[0]] * size[0]), totals(actual[0]), strict=True))
    supply = tuple(map(len, tools))
    sizes = (1,) * horizon if sizes is None else tuple(sizes)
    if len(sizes) != horizon or min(sizes) < 1:
        raise ValueError("Invalid calendar")
    dates = {count: t for t, count in enumerate(accumulate(sizes, initial=0))}

    def replace(p, k, value):
        return p[:k] + (value,) + p[k + 1 :]

    @cache
    def available_actions(depth):
        t = dates[sum(depth)]
        if t == horizon:
            return ()
        choices = []
        for k in (0, 1, 2) if t < before else (0, 2):
            z = depth[k] + sizes[t]
            if z <= supply[k] and (
                t + 1 == horizon or available_actions(replace(depth, k, z))
            ):
                choices.append(k)
        return tuple(choices)

    if not available_actions((0, 0, 0)):
        raise ValueError("Insufficient available exercises")

    def feasible(plan):
        depth = (0, 0, 0)
        for t, k in enumerate(plan):
            if k not in available_actions(depth):
                return False
            depth = replace(depth, k, depth[k] + sizes[t])
        return True

    allowed = [(0, 1, 2)] * before + [(0, 2)] * after

    projected = []
    for initial in start:
        steps = [initial]
        for _ in range(sum(sizes)):
            steps.append(practice(steps[-1], None, move, None)[1])
        projected.append(steps)

    @cache
    def tree(depth, p, q, policy):
        t = dates[sum(depth)]
        if t == horizon:
            return Plan(
                size[1] * expectation(p[0], p[2], visible[1]),
                0.0,
                size[1] * expectation(q[0], q[2], mean[1]),
            )
        blind = policy == "locked"
        next_policy = policy
        latest = isinstance(policy, tuple) and policy[0] == "latest"
        reserve = isinstance(policy, tuple) and policy[0] == "reserve"
        if reserve:
            # Follow a committed sequence until one optional revision. Decide
            # whether to spend it using only the marks revealed so far.
            available = (policy[1][0],)
            next_policy = ("reserve", policy[1][1:]) if len(policy[1]) > 1 else "locked"
        elif latest:
            available = (tree(depth, policy[1], q, "locked").action,)
        elif policy == "rolling":
            # Recompute the best fixed sequence, then take only its first action.
            available = (tree(depth, p, q, "locked").action,)
        elif isinstance(policy, tuple):
            available = (policy[0],)
            next_policy = policy[1:] or "locked"
        else:
            available = available_actions(depth)
        best = None
        for k in available:
            nxt = replace(depth, k, depth[k] + sizes[t])
            batch = tools[k][depth[k] : nxt[k]]
            forecast = first = second = 0.0
            any_change = repeated = mass = 0.0
            children = set()
            changes = set()
            events = packet(p[k], batch, move, blind)
            actual_events = packet(q[k], batch, move, blind)
            if latest:
                forgetting = packet(projected[k][depth[k]], batch, move)
            for mark, ((u, a), (v, b)) in enumerate(
                zip(events, actual_events, strict=True)
            ):
                x, y = replace(p, k, a), replace(q, k, b)
                if t + 1 == before:
                    forecast += u * size[0] * expectation(x[0], x[1], visible[0])
                    first += v * size[0] * expectation(y[0], y[1], mean[0])
                if t + 1 == before and not blind:
                    signals = [
                        (posterior(x[0], x[1], f), posterior(y[0], y[1], g))
                        for f, g in reports
                    ]
                else:
                    signals = [((1.0, x[0]), (1.0, y[0]))]
                for idx, ((r, xa), (s, ya)) in enumerate(signals):
                    if latest:
                        z = tuple(projected[h][d] for h, d in enumerate(depth))
                        z = replace(z, k, forgetting[mark][1])
                        if t + 1 == before:
                            z = replace(z, 0, posterior(z[0], z[1], reports[idx][0])[1])
                        next_policy = ("latest", z)
                    plan = tree(nxt, replace(x, 0, xa), replace(y, 0, ya), next_policy)
                    any_change += v * s * plan.any_change
                    repeated += v * s * plan.repeated
                    mass += v * s
                    forecast += u * r * plan.public
                    first += v * s * plan.first
                    second += v * s * plan.second
                    changes.update(plan.changes)
                    children.add(plan.action)
            if not isclose(mass, 1.0):
                raise ArithmeticError("Lost observation mass")
            if len(children) > 1:
                changes.add(t + 1)
                repeated, any_change = any_change, 1.0
            # Commuting sequences can tie to floating precision. Keep the
            # first feasible action on machine-scale ties.
            if (
                best is None
                or forecast > best.public
                and not isclose(forecast, best.public, rel_tol=1e-14)
            ):
                best = Plan(
                    forecast, first, second, k, frozenset(changes), any_change, repeated
                )
        if best is None:
            raise ValueError("No legal continuation")
        if reserve and t:
            stop = tree(depth, p, q, "locked")
            if stop.public > best.public and not isclose(
                stop.public, best.public, rel_tol=1e-14
            ):
                return stop
        return best

    def run(policy):
        return tree((0, 0, 0), tuple(start), tuple(start), policy)

    def key(x):
        return x[1].public

    try:
        schedules = {
            name: (-1, run(name)) for name in ("adaptive", "locked", "rolling")
        }
        schedules["latest"] = (-1, run(("latest", tuple(start))))
        candidates = {}
        for n in range(1, horizon):
            orders = (
                prefixes(before, after, n) if max(sizes) == 1 else product(*allowed[:n])
            )
            candidates[n] = max(
                ((n, run(plan)) for plan in orders if feasible(plan)),
                key=key,
            )
        schedules["after_test"] = candidates[before]
        schedules["best_once"] = max(candidates.values(), key=key)
        # At the final exercise spending a remaining revision is always
        # weakly optimal. Earlier feedback can affect its timing, so enumerate
        # orders here, not just counts.
        defaults = product(*([(0, 1, 2)] * before + [(0, 2)] * (after - 1)))
        schedules["trigger_once"] = max(
            ((-1, run(("reserve", plan))) for plan in defaults if feasible(plan)),
            key=key,
        )
        if (
            schedules["trigger_once"][1].public + 1e-12
            < schedules["best_once"][1].public
        ):
            raise ArithmeticError("Optional review lost a fixed date")
        if any(
            v.public > schedules["adaptive"][1].public + 1e-12
            for _, v in schedules.values()
        ):
            raise ArithmeticError("Adaptive policy lost a feasible plan")
        if schedules["locked"][1].public > schedules["best_once"][1].public + 1e-12:
            raise ArithmeticError("Single review lost the fixed plan")
        reference = [
            n * expectation(start[0], start[i], e)
            for i, (n, e) in enumerate(zip(size, mean, strict=True), 1)
        ]
        gain = {}
        for name, (moment, solution) in schedules.items():
            e = solution.first - reference[0]
            l = solution.second - reference[1]
            gain[name] = {
                "opening": solution.action,
                "review": moment,
                "responsive_dates": len(solution.changes),
                "feedback": solution.any_change,
                "repeat": solution.repeated,
                "early": 100 * e / size[0],
                "late": 100 * l / size[1],
                "total": 100 * (e + l) / sum(size),
                "public_gap": 100
                * (schedules["adaptive"][1].public - solution.public)
                / sum(size),
            }
        return gain
    finally:
        tree.cache_clear()
        available_actions.cache_clear()
