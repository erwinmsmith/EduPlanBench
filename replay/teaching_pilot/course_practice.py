"""A common practice calendar across all of a learner's KT components."""

from dataclasses import dataclass

import numpy as np

from .practice_class import Move


@dataclass(frozen=True)
class Option:
    update: Move
    value: np.ndarray
    grade: np.ndarray


class Term:
    """Each distinct practice time permits one assignment across the whole course."""

    def __init__(self, parts, kernel):
        self.parts = tuple(parts)
        self.dates = sorted({d for part in self.parts for d in part.dates})
        self.owners = []
        self.queues = []
        self.local = []
        self._kernel = kernel
        self._options = {}
        self.goals = sum(len(p.grade) for p in self.parts)
        self.prior = sum(np.sum(p.grade * p.prior) for p in self.parts)
        for i, part in enumerate(self.parts):
            start = len(self.queues)
            for seq in part.practice:
                if not seq:
                    raise ValueError("Empty queue")
                self.queues.append(seq)
                self.owners.append(i)
            self.local.append(slice(start, len(self.queues)))
        self.sizes = np.array(list(map(len, self.queues)), dtype=int)
        self.single = np.array([len(q[0].axes) == 1 for q in self.queues], dtype=bool)
        items = [task.item for seq in self.queues for task in seq]
        exams = {q for p in self.parts for q in p.exams}
        if (
            len(set(items)) != len(items)
            or set(items) & exams
            or len(items) < len(self.dates)
        ):
            raise ValueError("Inconsistent course inventory")
        skills = [k for p in self.parts for k in p.skills]
        if len(skills) != len(set(skills)):
            raise ValueError("Shared skills belong in one component")

    def option(self, j, r):
        if (j, r) not in self._options:
            part = self.parts[self.owners[j]]
            move = Move(self.queues[j][r], len(part.skills), self._kernel)
            self._options[j, r] = Option(
                move,
                move.gain(part.forecast.sum(axis=0)),
                move.gain(part.grade.sum(axis=0)),
            )
        return self._options[j, r]

    def classroom(self, seed):
        return CourseRoom(self, seed)


class CourseRoom:
    """One online recommendation, one simulated observation, a new posterior."""

    def __init__(self, term, seed):
        self._term = term
        self._rng = np.random.default_rng(seed)
        self._belief = [p.prior.copy() for p in term.parts]
        self._stock = np.zeros(len(term.queues), dtype=int)
        self._turn = 0
        self._gain = 0.0

    def observe(self):
        t = self._term
        if self._turn == len(t.dates):
            return None
        menu = {}
        for j in np.flatnonzero(self._stock < t.sizes):
            task = t.queues[j][self._stock[j]]
            part = t.parts[t.owners[j]]
            menu[task.item] = {
                "skills": tuple(part.skills[x] for x in task.axes),
                "correct": task.correct.tolist(),
            }
        return {
            "date": t.dates[self._turn],
            "remaining": len(t.dates) - self._turn,
            "components": [
                {
                    "skills": x.skills,
                    "goals": x.goals,
                    "belief": p.copy(),
                    "forecast": x.forecast.copy(),
                }
                for x, p in zip(t.parts, self._belief, strict=True)
            ],
            "catalog": menu,
        }

    def assign(self, item):
        t = self._term
        if self._turn == len(t.dates):
            raise ValueError("Course finished")
        for j in np.flatnonzero(self._stock < t.sizes):
            if t.queues[j][self._stock[j]].item != item:
                continue
            i = t.owners[j]
            op = t.option(j, self._stock[j])
            p = self._belief[i]
            y = self._rng.random() < np.einsum("...i,i->...", p, op.update.prob)
            self._gain += np.einsum("...i,i->...", p, op.grade)
            self._belief[i] = op.update.advance(p[None, :], [int(y)])[0]
            self._stock[j] += 1
            self._turn += 1
            return bool(y)
        raise ValueError("Unknown or used exercise")

    def finish(self):
        if self._turn != len(self._term.dates):
            raise ValueError("Unfinished term")
        return {
            "goals": self._term.goals,
            "gain": self._gain,
            "expected_correct": sum(
                np.sum(part.grade * p)
                for part, p in zip(self._term.parts, self._belief, strict=True)
            ),
        }


def candidates(term, p, used):
    """Current public score increments for all heads of the inventory queues."""
    value = np.full(used.shape, -np.inf)
    for j, i in enumerate(term.owners):
        for r in np.unique(used[:, j]):
            if r == term.sizes[j]:
                continue
            ix = used[:, j] == r
            value[ix, j] = np.einsum("...i,i->...", p[i][ix], term.option(j, r).value)
    return value


def follow_up(term, p, used, values, *, condition):
    """Score one exercise and the best available next recommendation.
    A change in one component leaves every other component's score unchanged.
    The next item of the same queue may become available after the first action.
    """
    result = values.copy()
    for i, sl in enumerate(term.local):
        if sl.start == sl.stop:
            continue
        outside = np.maximum(
            values[:, : sl.start].max(axis=1, initial=-np.inf),
            values[:, sl.stop :].max(axis=1, initial=-np.inf),
        )
        for j in range(sl.start, sl.stop):
            for r in np.unique(used[:, j]):
                if r == term.sizes[j]:
                    continue
                loc = np.flatnonzero(used[:, j] == r)
                step = term.option(j, r).update
                before = p[i][loc]
                if condition:
                    # Joint probabilities of a mark and the new state. Keeping
                    # them unnormalized applies each branch's probability once.
                    after = np.empty((2, len(loc), before.shape[1]))
                    after[:, :, step.blocks] = np.einsum(
                        "nbi,yij->ynbj", before[:, step.blocks], step.joint
                    )
                else:
                    after = step.advance(before)[None, :, :]
                best = outside[loc][None, :] * after.sum(axis=-1)
                for k in range(sl.start, sl.stop):
                    cursor = used[loc, k] + int(k == j)
                    for s in np.unique(cursor):
                        if s >= term.sizes[k]:
                            continue
                        rows = cursor == s
                        gain = np.einsum(
                            "...i,i->...", after[:, rows], term.option(k, s).value
                        )
                        best[:, rows] = np.maximum(best[:, rows], gain)
                result[loc, j] += best.sum(axis=0)
    return result


def teach_term(term, reps, seed, mode):
    """Batched feedback or a deterministic forecast integrating both marks exactly."""
    if (
        mode not in ("respond", "plan", "adaptive", "scheduled", "solo_first")
        or reps < 1
    ):
        raise ValueError("Invalid policy or replication count")
    fixed = mode in ("plan", "scheduled")
    n = 1 if fixed else reps
    p = [np.tile(part.prior, (n, 1)) for part in term.parts]
    used = np.zeros((n, len(term.queues)), dtype=int)
    gains = np.zeros(n)
    rng = np.random.default_rng(seed)
    acts = []
    joint = np.zeros(n)
    shared = np.zeros(n)
    diagnostic = np.zeros(n)
    known = [set() for _ in range(n)]
    for t, _ in enumerate(term.dates):
        val = candidates(term, p, used)
        if mode == "solo_first":
            available = np.any(np.isfinite(val[:, term.single]), axis=1)
            val[np.ix_(available, ~term.single)] = -np.inf
        if mode in ("respond", "plan") and t + 1 < len(term.dates):
            extended = follow_up(term, p, used, val, condition=not fixed)
            if not fixed:
                diagnostic += extended.argmax(axis=1) != val.argmax(axis=1)
            val = extended
        if not np.all(np.isfinite(val.max(axis=1))):
            raise ValueError("No recommendations left")
        choice = val.argmax(axis=1)
        u = rng.random(n)
        items = np.empty(n, dtype=int)
        for j in np.unique(choice):
            i = term.owners[j]
            here = np.flatnonzero(choice == j)
            # Freeze cursors before any updates. Moving a row from r to r+1
            # must never make that same row eligible twice on the current date.
            cursors = used[here, j].copy()
            for r in np.unique(cursors):
                loc = here[cursors == r]
                op = term.option(j, r)
                before = p[i][loc]
                gains[loc] += np.einsum("...i,i->...", before, op.grade)
                move = op.update
                items[loc] = move.task.item
                y = (
                    None
                    if fixed
                    else u[loc] < np.einsum("...i,i->...", before, move.prob)
                )
                p[i][loc] = move.advance(before, y)
                used[loc, j] += 1
                if len(move.task.axes) == 2:
                    joint[loc] += 1
                    pair = frozenset(term.parts[i].skills[k] for k in move.task.axes)
                    for h in loc:
                        shared[h] += any(a != pair and a & pair for a in known[h])
                        known[h].add(pair)
        acts.append(items)
    return {
        "gain": gains,
        "joint": joint,
        "bridge": shared,
        "foresight": diagnostic,
        "path": np.asarray(acts, dtype=int).reshape(-1, n),
    }
