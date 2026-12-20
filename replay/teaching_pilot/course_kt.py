"""A continuous XES learner calendar. Mark all tied items before any transition."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np

from construct_audit.milestones import update
from construct_audit.signals import boundary

from .crossover import oriented
from .joint_kt import prefix, table


@dataclass(frozen=True)
class Visit:
    date: int
    tests: (
        tuple  # (skill indices, public and sealed probability vectors, recorded answer)
    )
    choices: tuple
    observed: tuple  # recorded solo exposures for separate predictive checks only


@dataclass(frozen=True)
class Unit:
    prior: np.ndarray
    visits: tuple
    tools: tuple
    move: tuple
    solo_start: np.ndarray | None = None
    skills: tuple = ()

    @property
    def questions(self):
        return sum(len(v.tests) for v in self.visits)

    @property
    def slots(self):
        return sum(bool(v.choices) for v in self.visits)


def components(rows, pairs):
    """Each integrated item belongs to exactly one skill component for this student."""
    linked = defaultdict(set)
    for _, q, _, _ in rows:
        if q in pairs:
            a, b = pairs[q]
            linked[a].add(b)
            linked[b].add(a)
    seen = set()
    for k in sorted(linked):
        if k in seen:
            continue
        todo = [k]
        seen.add(k)
        group = []
        while todo:
            x = todo.pop()
            group.append(x)
            for v in sorted(linked[x] - seen):
                todo.append(v)
                seen.add(v)
        yield tuple(sorted(group))


def joint(marginals):
    z = np.ones(1)
    for p in marginals:
        z = np.concatenate((z * (1 - p), z * p))
    return z


def mask(n, k):
    return (np.arange(2**n) >> k) & 1


def calendar(
    records, items, model, index, pairs, pool, bank, solo, params, *, history=True
):
    """An appointment concerns the next paired use of the day's solo topic.
    Multiple connected topics at a timestamp share a single recommendation.
    Different components run in parallel, with no intermediate marks.
    """
    start = boundary(records, 150)
    p, ability, seed = prefix(records, model, items)
    origin = p.copy()
    for _, batch in groupby(records[seed:start], lambda r: r[0]):
        moves = []
        for _, q, k, y in batch:
            if q in solo:
                if not history:
                    p[k] = update(model, index[q], p[k], y)
                    continue
                e0, e1 = model["E"][index[q]]
                if not y:
                    e0, e1 = 1 - e0, 1 - e1
                p[k] = p[k] * e1 / ((1 - p[k]) * e0 + p[k] * e1)
                moves.append(k)
        a, b = model["T"][0]
        for k in moves:
            p[k] = a + (b - a) * p[k]
    used = {q for _, q, _, _ in records}
    rows = records[start:]
    groups = [tuple(g) for _, g in groupby(rows, lambda r: r[0])]
    future_keys = {k for _, q, _, _ in rows if q in pairs for k in pairs[q]}
    for skills in components(records[seed:] if history else rows, pairs):
        if not future_keys.intersection(skills):
            continue
        ids = {k: i for i, k in enumerate(skills)}
        bits = [mask(len(skills), k) for k in range(len(skills))]
        solo_start = joint(p[k] for k in skills)
        prior = solo_start
        emit = {}
        means = {}

        def prob(q, emit=emit):
            if q not in emit:
                emit[q] = table(np.asarray(params), items["rate"][index[q]], ability)
            return emit[q]

        if history:
            # Retain correlations induced by earlier integrated work, even
            # when its partner will never be assessed again.
            prior = joint(origin[k] for k in skills)
            for _, batch in groupby(records[seed:start], lambda r: r[0]):
                changes = []
                for _, q, k, y in batch:
                    if q in pairs and pairs[q][0] in ids:
                        a, b = (ids[x] for x in pairs[q])
                        e = prob(q)[bits[a] + 2 * bits[b]]
                    elif q in solo and k in ids:
                        e = np.asarray(model["E"][index[q]])[bits[ids[k]]]
                        changes.append(ids[k])
                    else:
                        continue
                    prior *= e if y else 1 - e
                prior /= prior.sum()
                for k in changes:
                    prior = update_axis(prior, k, model["T"][0])
        unused = tuple(
            tuple(model["E"][index[q]] for q in pool[k] if q not in used)
            for k in skills
        )
        visits = []
        future = {}
        for t in reversed(range(len(groups))):
            batch = groups[t]
            logged = tuple(
                (ids[k], model["E"][index[q]], y)
                for _, q, k, y in batch
                if q in solo and k in ids
            )
            options = set()
            for k, _, _ in logged:
                options.update(future.get(k, ()))
            tests = []
            same = defaultdict(set)
            for _, q, _, y in batch:
                if q not in pairs or pairs[q][0] not in ids:
                    continue
                key = pairs[q]
                x, z = (ids[k] for k in key)
                if key not in means:
                    means[key] = np.mean(
                        [
                            oriented(pairs[v], key, prob(v))
                            for v in bank[tuple(sorted(key))]
                        ],
                        axis=0,
                    )
                selectors = bits[x] + 2 * bits[z]
                tests.append(((x, z), means[key][selectors], prob(q)[selectors], y))
                same[x].update((x, z))
                same[z].update((x, z))
            future.update(same)
            if tests or logged:
                visits.append(Visit(t, tuple(tests), tuple(sorted(options)), logged))
        yield Unit(
            prior,
            tuple(reversed(visits)),
            unused,
            tuple(model["T"][0]),
            solo_start,
            skills,
        )


def update_axis(array, k, move, forward=True):
    """Apply a one-skill transition to row beliefs or pull back a value vector."""
    a, b = move
    x = array.reshape(-1, 2, 1 << k)
    out = np.empty_like(x)
    if forward:
        out[:, 0] = x[:, 0] * (1 - a) + x[:, 1] * (1 - b)
        out[:, 1] = x[:, 0] * a + x[:, 1] * b
    else:
        out[:, 0] = x[:, 0] * (1 - a) + x[:, 1] * a
        out[:, 1] = x[:, 0] * (1 - b) + x[:, 1] * b
    return out.reshape(array.shape)


def predictive(unit):
    """Independent held-out check. Never use these answers for control."""
    solo = unit.prior if unit.solo_start is None else unit.solo_start
    beliefs = [solo.copy(), solo.copy(), unit.prior.copy(), unit.prior.copy()]
    bits = [mask(len(unit.tools), k) for k in range(len(unit.tools))]
    losses = []
    for v in unit.visits:
        test_lik = np.ones_like(unit.prior)
        for _, _, e, y in v.tests:
            losses.append([(np.dot(p, e) - y) ** 2 for p in beliefs])
            test_lik *= e if y else 1 - e
        for i, p in enumerate(beliefs):
            if i == 0:
                continue
            if i == 2:
                p *= test_lik
            for k, item, y in v.observed:
                e = np.asarray(item)[bits[k]]
                p *= e if y else 1 - e
            p /= p.sum()
            for k, _, _ in v.observed:
                p = update_axis(p, k, unit.move)
            beliefs[i] = p
    return np.asarray(losses)


class Course:
    """Compile admissible dated actions, a joint state filter and static schedules."""

    def __init__(self, unit):
        self.unit = unit
        self.initial = (0,) * len(unit.tools)
        self.bits = tuple(mask(len(unit.tools), k) for k in range(len(unit.tools)))
        self.days = []
        self.early = []
        self.memo = {}
        self.legal = {}
        for v in unit.visits:
            if v.choices:
                self.days.append([v.date, v.choices, [], len(v.tests)])
            bucket = self.days[-1][2] if self.days else self.early
            bucket.extend((a, b) for _, a, b, _ in v.tests)
        self.h = len(self.days)
        self.supply = tuple(map(len, unit.tools))
        self.zero = np.zeros_like(unit.prior)
        self.reward = [
            np.stack([sum((e[i] for e in tests), self.zero) for i in range(2)])
            for _, _, tests, _ in self.days
        ]

    def actions(self, d):
        """A recommendation requires an unused item for that skill."""
        if d in self.legal:
            return self.legal[d]
        t = sum(d)
        if t == self.h:
            return ()
        options = [k for k in self.days[t][1] if d[k] < self.supply[k]]
        result = []
        for k in options:
            step = list(d)
            step[k] += 1
            result.append((k, tuple(step)))
        self.legal[d] = result
        return result

    def item(self, d, k):
        return np.asarray(self.unit.tools[k][d[k]])[self.bits[k]]

    def pull(self, t, k, values):
        # A same-date passive test precedes practice. Other tests follow it.
        _, _, tests, n = self.days[t]
        now = np.stack([sum((e[i] for e in tests[:n]), self.zero) for i in range(2)])
        return now + update_axis(
            values + self.reward[t] - now, k, self.unit.move, False
        )

    def schedules(self, d):
        """Exactly one representative per feasible exposure vector at each test.
        Identical practice counts between tests give identical blind values.
        """
        if d in self.memo:
            return self.memo[d]
        t = sum(d)
        if t == self.h:
            return [()], np.stack([self.zero, self.zero])[None, :]
        found = {}
        for k, nxt in self.actions(d):
            plans, v = self.schedules(nxt)
            if not plans:
                continue
            values = self.pull(t, k, v)
            for j, plan in enumerate(plans):
                seq = (k,) + plan
                # All keys are exact integer counts. Keep order across tests.
                key = self.signature(t, seq)
                if key not in found:
                    found[key] = (seq, values[j])
        names = [p for p, _ in found.values()]
        entries = np.stack([v for _, v in found.values()]) if found else None
        self.memo[d] = (names, entries)
        return self.memo[d]

    def signature(self, t, seq):
        seen = Counter()
        counts = []
        for i, k in enumerate(seq, t):
            _, _, tests, n = self.days[i]
            if n:
                counts.append(tuple(sorted(seen.items())))
            seen[k] += 1
            if len(tests) > n:
                counts.append(tuple(sorted(seen.items())))
        counts.append(tuple(sorted(seen.items())))
        return tuple(counts)


def likelihood(rows, tests, form):
    for e in tests:
        yes = rows * e[form]
        rows = np.stack((rows - yes, yes), axis=1).reshape(-1, rows.shape[1])
    return rows


def split(c, d, k, rows, form):
    _, _, tests, n = c.days[sum(d)]
    rows = likelihood(rows, tests[:n], form)
    yes = rows * c.item(d, k)
    rows = np.stack((rows - yes, yes), axis=1).reshape(-1, rows.shape[1])
    return likelihood(update_axis(rows, k, c.unit.move), tests[n:], form)


def work(c):
    """Number of terminal action/observation leaves in an exact comparison."""
    from functools import cache

    @cache
    def size(d):
        t = sum(d)
        if t == c.h:
            return 1
        branching = 1 if t == c.h - 1 else 2 ** (1 + len(c.days[t][2]))
        return branching * sum(size(n) for k, n in c.actions(d))

    return 2 ** len(c.early) * size(c.initial)


def exact(c, carry=0.0, form=1):
    """Return optimal feedback, optimal one optional review with continuation
    credit, and static values. All use the *same* known test likelihoods.

    Rows are unnormalized beliefs along observed branches. Each column of
    waiting is one entire default sequence, shared across all branches.
    Stopping commits a fresh static suffix. Waiting through the last choice
    preserves the right to revise in the next independent unit.
    """

    def solve(d, p):
        _, v = c.schedules(d)
        locked = (np.einsum("ik,jk->ij", p, v[:, form])).max(axis=1)
        t = sum(d)
        opts = []
        waiting = []
        for k, nxt in c.actions(d):
            if sum(nxt) < c.h and not c.schedules(nxt)[0]:
                continue
            earned = np.einsum(
                "ik,k->i", p, c.pull(t, k, np.stack((c.zero, c.zero)))[form]
            )
            if t == c.h - 1:
                opts.append(earned)
                waiting.append((earned + carry * p.sum(axis=1))[:, None])
            else:
                obs = split(c, d, k, p, form)
                a, b = solve(nxt, obs)
                opts.append(earned + a.reshape(len(p), -1).sum(axis=1))
                waiting.append(
                    earned[:, None] + b.reshape(len(p), -1, b.shape[1]).sum(axis=1)
                )
        return np.maximum.reduce(opts), np.maximum(
            np.concatenate(waiting, axis=1), locked[:, None]
        )

    full, once = solve(c.initial, likelihood(c.unit.prior[None, :], c.early, form))
    static = (
        np.einsum("ik,k->i", c.schedules(c.initial)[1][:, form], c.unit.prior)
    ).max()
    best = once.sum(axis=0).max()
    if best > full.sum() + carry + 1e-10 or best + 1e-10 < static + carry:
        raise ArithmeticError("Broken review nesting")
    return full.sum(), best, static


def certificate(components, form):
    """Relax a single course-wide review to one per non-overlapping chain.
    Overlap splits chains. An omitted component contributes zero to the bound.
    """
    chains = []
    for c in sorted(components, key=lambda x: x.days[-1][0]):
        start = next(v.date for v in c.unit.visits if v.choices or v.tests)
        available = [g for g in chains if g[-1].days[-1][0] < start]
        if not available:
            chains.append([c])
        else:
            max(available, key=lambda g: g[-1].days[-1][0]).append(c)
    gap = local = total = 0.0
    for chain in chains:
        carry = 0.0
        potential = 0.0
        for c in reversed(chain):
            optimum, once, locked = exact(c, carry, form)
            independent = exact(c, 0.0, form)[1] if carry else once
            local += optimum - independent
            potential += optimum - locked
            carry = once - locked
        gap += potential - carry
        total += potential
    if gap + 1e-9 < local or gap > total + 1e-9:
        raise ArithmeticError("Inconsistent chain relaxation")
    return {
        "chains": len(chains),
        "static_gap": total,
        "local_gap": local,
        "bound": gap,
    }


def transfer(c, *, observe_tests=True, hide_pairs=False):
    """Optimize both policy classes on public forms. Grade those same branches
    on the hidden item distribution without feeding back its parameters.
    """

    # This secondary calendar only supplies observations, never rewards.
    signals = c
    if hide_pairs:
        visits = tuple(
            replace(v, tests=tuple(test for test in v.tests if len(test[0]) == 1))
            for v in c.unit.visits
        )
        signals = Course(replace(c.unit, visits=visits))

    def solve(d, p, q):
        _, v = c.schedules(d)
        public = np.einsum("ik,jk->ij", p, v[:, 0])
        hidden = np.einsum("ik,jk->ij", q, v[:, 1])
        rows = np.arange(len(p))
        chosen = public.argmax(axis=1)
        stop = np.stack((public[rows, chosen], hidden[rows, chosen]), axis=1)
        opts = []
        wait = []
        t = sum(d)
        for k, nxt in c.actions(d):
            if not c.schedules(nxt)[0]:
                continue
            earned = np.einsum(
                "ijk,jk->ij",
                np.stack((p, q), axis=1),
                c.pull(t, k, np.stack((c.zero, c.zero))),
            )
            if t == c.h - 1:
                opts.append(earned)
                wait.append(earned[:, None, :])
            else:
                if observe_tests:
                    left = split(signals, d, k, p, 0)
                    right = split(signals, d, k, q, 1)
                else:

                    def only_practice(rows, skill=k):
                        item = c.item(d, skill)
                        yes = rows * item
                        obs = np.stack((rows - yes, yes), axis=1).reshape(
                            -1, rows.shape[1]
                        )
                        return update_axis(obs, skill, c.unit.move)

                    left = only_practice(p)
                    right = only_practice(q)
                a, b = solve(nxt, left, right)
                opts.append(earned + a.reshape(len(p), -1, 2).sum(axis=1))
                wait.append(
                    earned[:, None, :]
                    + b.reshape(len(p), -1, b.shape[1], 2).sum(axis=1)
                )
        full = np.stack(opts, axis=1)
        default = np.concatenate(wait, axis=1)
        replace = stop[:, None, 0] > default[:, :, 0]
        return full[rows, full[:, :, 0].argmax(axis=1)], np.where(
            replace[:, :, None], stop[:, None, :], default
        )

    p0 = c.unit.prior[None, :]
    prior_tests = signals.early if observe_tests else ()
    a, b = solve(
        c.initial, likelihood(p0, prior_tests, 0), likelihood(p0, prior_tests, 1)
    )
    sums = b.sum(axis=0)
    return a.sum(axis=0), sums[sums[:, 0].argmax()]
