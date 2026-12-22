"""Each practice decision can now teach one skill or a pair in the same KT state."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from construct_audit.signals import boundary


@dataclass(frozen=True)
class Exercise:
    item: int
    axes: tuple
    correct: np.ndarray


@dataclass(frozen=True)
class Module:
    skills: tuple
    prior: np.ndarray
    dates: tuple
    practice: tuple
    exams: tuple
    forecast: np.ndarray
    grade: np.ndarray
    goals: tuple


def modules(records, base, items, model, index, pairs, pool, bank, params, ability):
    """Use the last recorded joint form(s) for each pair as an end-of-module exam.
    Earlier practice dates define an editable worksheet, one recommendation per date.
    """
    from .course_kt import mask
    from .crossover import oriented
    from .joint_kt import table

    start = boundary(records, 150)
    used = {q for _, q, *_ in records[:start]}
    batches = [list(g) for _, g in groupby(records[start:], lambda x: x[0])]

    def rate(q):
        return table(np.asarray(params), items["rate"][index[q]], ability)

    for u in base:
        local = {k: i for i, k in enumerate(u.skills)}
        tests = defaultdict(list)
        for d, batch in enumerate(batches):
            for _, q, k, _ in batch:
                if q in pairs and pairs[q][0] in local:
                    tests[tuple(sorted(pairs[q]))].append((d, q))
        sealed = {
            q for series in tests.values() for d, q in series if d == series[-1][0]
        }
        active = {k for pair in tests for k in pair}
        dates = []
        for d, batch in enumerate(batches):
            if any(
                q in index
                and q not in sealed
                and (
                    (q not in pairs and k in active)
                    or (q in pairs and tuple(sorted(pairs[q])) in tests)
                )
                for _, q, k, _ in batch
            ):
                dates.append(d)
        bits = [mask(len(local), k) for k in range(len(local))]
        public = []
        hidden = []
        stock = []
        for key, series in sorted(tests.items()):
            a, b = (local[k] for k in key)
            sel = bits[a] + 2 * bits[b]
            public.append(
                np.mean([oriented(pairs[q], key, rate(q)) for q in bank[key]], axis=0)[
                    sel
                ]
            )
            hidden.append(
                np.mean(
                    [
                        oriented(pairs[q], key, rate(q))
                        for d, q in series
                        if q in sealed
                    ],
                    axis=0,
                )[sel]
            )
        for ids in [pool[k] for k in sorted(active)] + [
            bank[key] for key in sorted(tests)
        ]:
            options = []
            for q in sorted(ids, key=lambda q: (-items["n"][index[q]], q)):
                if q in used or q in sealed:
                    continue
                if q in pairs:
                    axes = tuple(local[k] for k in pairs[q])
                    e = rate(q)
                else:
                    axes = (local[items["items"][index[q]][0]],)
                    e = np.asarray(model["E"][index[q]])
                options.append(Exercise(q, axes, e))
            if options:
                stock.append(tuple(options))
        ids = [e.item for seq in stock for e in seq]
        if len(set(ids)) != len(ids) or len(ids) < len(dates) or not tests:
            raise ValueError("Invalid practice inventory")
        yield Module(
            u.skills,
            u.prior,
            tuple(dates),
            tuple(stock),
            tuple(sorted(sealed)),
            np.stack(public),
            np.stack(hidden),
            tuple(sorted(tests)),
        )


def kernels(learned):
    result = {}
    for size in (1, 2):
        for y in (0, 1):
            if size == 1:
                right = np.asarray(learned["solo"][y]["post"])
                mat = np.stack([1 - right, right], axis=-1)
            else:
                a, b = [
                    np.asarray(learned[key][y]["post"]) for key in ("pair0", "pair1")
                ]
                # Both posteriors use the same pre-practice pair, never a sequential update.
                mat = np.stack(
                    [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=-1
                )
            if (mat < 0).any() or not np.allclose(mat.sum(axis=1), 1):
                raise ValueError("Invalid KT kernel")
            result[size, y] = mat
    return result


class Move:
    def __init__(self, exercise, n, kernel):
        self.task = exercise
        axes = exercise.axes
        if len(set(axes)) != len(axes):
            raise ValueError("Duplicate knowledge component")
        indices = np.arange(1 << n)
        flags = sum(1 << k for k in axes)
        bases = indices[(indices & flags) == 0]
        shifts = [
            sum(((v >> j) & 1) << k for j, k in enumerate(axes))
            for v in range(1 << len(axes))
        ]
        self.blocks = bases[:, None] + np.array(shifts)[None, :]
        e = exercise.correct
        self.joint = np.stack(
            [(1 - e[:, None]) * kernel[len(axes), 0], e[:, None] * kernel[len(axes), 1]]
        )
        self.expected = self.joint.sum(axis=0)
        self.prob = np.empty(len(indices))
        self.prob[self.blocks] = e

    def advance(self, p, y=None):
        """Conditional update on the observed practice result. Without it, integrate both."""
        x = p[:, self.blocks]
        if y is None:
            new = np.einsum("nbi,ij->nbj", x, self.expected)
        else:
            new = np.einsum("nbi,nij->nbj", x, self.joint[np.asarray(y, dtype=int)])
            new /= new.sum(axis=(1, 2))[:, None, None]
        result = np.empty_like(p, dtype=float)
        result[:, self.blocks] = new
        return result

    def gain(self, reward):
        after = np.empty_like(reward)
        after[self.blocks] = np.einsum("ij,bj->bi", self.expected, reward[self.blocks])
        return after - reward


def teach(module, kernel, n, seed, policy):
    if policy not in ("adaptive", "scheduled", "solo_first"):
        raise ValueError(policy)
    rng = np.random.default_rng(seed)
    p = np.tile(module.prior, (n, 1))
    forecast = p.copy()
    exams = module.forecast.sum(axis=0)
    sealed = module.grade.sum(axis=0)
    stock = np.zeros((n, len(module.practice)), dtype=int)
    actions = []
    gains = np.zeros(n)
    joint = np.zeros(n)
    switches = np.zeros(n)
    earlier = [set() for _ in range(n)]
    moves = {}
    for day in module.dates:
        value = np.full_like(stock, -np.inf, dtype=float)
        for j, seq in enumerate(module.practice):
            for r in np.unique(stock[:, j]):
                if r >= len(seq):
                    continue
                if (j, r) not in moves:
                    m = Move(seq[r], len(module.skills), kernel)
                    moves[j, r] = m, m.gain(exams), m.gain(sealed)
                loc = stock[:, j] == r
                value[loc, j] = np.einsum("ij,j->i", forecast[loc], moves[j, r][1])
        if policy == "solo_first":
            solo = np.array([len(row[0].axes) == 1 for row in module.practice])
            value[np.ix_(np.any(np.isfinite(value[:, solo]), axis=1), ~solo)] = -np.inf
        if not np.isfinite(value.max(axis=1)).all():
            raise ArithmeticError("No exercise")
        chosen = value.argmax(axis=1)
        actions.append(chosen)
        u = rng.random(n)
        for j in np.unique(chosen):
            here = np.flatnonzero(chosen == j)
            # Freeze cursors before any updates. Moving a row from r to r+1
            # must never make that same row eligible twice on the current date.
            cursors = stock[here, j].copy()
            for r in np.unique(cursors):
                loc = here[cursors == r]
                m, _, gain = moves[j, r]
                gains[loc] += np.einsum("ij,j->i", p[loc], gain)
                y = u[loc] < np.einsum("ij,j->i", p[loc], m.prob)
                p[loc] = m.advance(p[loc], y)
                if policy == "scheduled":
                    forecast[loc] = m.advance(forecast[loc])
                else:
                    forecast[loc] = p[loc]
                stock[loc, j] += 1
                if len(m.task.axes) == 2:
                    joint[loc] += 1
                    pair = frozenset(m.task.axes)
                    for ix in loc:
                        if any(a != pair and a & pair for a in earlier[ix]):
                            switches[ix] += 1
                        earlier[ix].add(pair)
    return gains, joint, switches, np.asarray(actions, dtype=int).reshape(-1, n)


class Classroom:
    """Online interface. One real exercise per live topic or topic pair is on offer."""

    def __init__(self, module, kernel, seed):
        self._module = module
        self._kernel = kernel
        self._rng = np.random.default_rng(seed)
        self._p = module.prior[None, :].copy()
        self._stock = [0] * len(module.practice)
        self._turn = 0
        self._gain = 0.0

    def observe(self):
        m = self._module
        if self._turn == len(m.dates):
            return None
        catalog = {}
        for seq, r in zip(m.practice, self._stock, strict=True):
            if r < len(seq):
                item = seq[r]
                catalog[item.item] = {
                    "skills": tuple(m.skills[i] for i in item.axes),
                    "correct": item.correct.tolist(),
                }
        return {
            "date": m.dates[self._turn],
            "remaining": len(m.dates) - self._turn,
            "skills": m.skills,
            "belief": self._p[0].copy(),
            "goals": m.goals,
            "exam_profile": m.forecast.copy(),
            "catalog": catalog,
        }

    def assign(self, item):
        observation = self.observe()
        if observation is None or item not in observation["catalog"]:
            raise ValueError("Unlisted exercise")
        m = self._module
        for i, seq in enumerate(m.practice):
            r = self._stock[i]
            if r >= len(seq) or seq[r].item != item:
                continue
            move = Move(seq[r], len(m.skills), self._kernel)
            self._gain += np.sum(self._p[0] * move.gain(m.grade.sum(axis=0)))
            y = self._rng.random() < np.sum(self._p[0] * move.prob)
            self._p = move.advance(self._p, [int(y)])
            self._turn += 1
            self._stock[i] += 1
            return bool(y)
        raise RuntimeError("Inconsistent catalogue")

    def finish(self):
        if self.observe() is not None:
            raise RuntimeError("Practice unfinished")
        return {
            "goals": len(self._module.grade),
            "gain": self._gain,
            "expected_correct": np.sum(self._module.grade * self._p),
        }
