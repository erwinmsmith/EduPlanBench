"""Exact joint posterior on connected XES skills, independent solo skills elsewhere."""

from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from construct_audit.dialogue import save
from construct_audit.milestones import update
from construct_audit.signals import boundary, sha

from .calendar_kt import marginal
from .joint_kt import paired, prefix, table


class Belief:
    """The joint subvector uses little-endian bit order, with bit one for mastery."""

    def __init__(self, p, linked):
        self.p = np.array(p, dtype=float)
        self.linked = np.array(sorted(linked), dtype=int)
        self.bits = {}
        self.zero = {}
        self.one = {}
        self.prob = np.ones(1 << len(linked))
        ix = np.arange(len(self.prob))
        for b, j in enumerate(self.linked):
            flag = 1 << b
            self.bits[j] = (ix >> b) & 1
            self.zero[j] = ix[self.bits[j] == 0]
            self.one[j] = self.zero[j] + flag
            self.prob *= np.where(self.bits[j], self.p[j], 1 - self.p[j])

    def project(self):
        for j in self.linked:
            self.p[j] = self.prob[self.one[j]].sum()

    def weight(self, a, b, e):
        return e[self.bits[a] + 2 * self.bits[b]]

    def grade(self, like, u):
        correct = u < np.dot(like, self.prob)
        self.prob *= like if correct else 1 - like
        self.prob /= self.prob.sum()
        self.project()

    def solo(self, j, e, u, trans=None):
        if j in self.bits:
            if u is not None:
                self.grade(np.asarray(e)[self.bits[j]], u)
            if trans is not None:
                z, o = self.zero[j], self.one[j]
                combined = self.prob[z] + self.prob[o]
                self.prob[o] = trans[0] * self.prob[z] + trans[1] * self.prob[o]
                self.prob[z] = combined - self.prob[o]
                # Transition affects this marginal only.
                self.p[j] = self.prob[o].sum()
        else:
            p = self.p[j]
            if u is not None:
                a, b = e
                if u >= a + (b - a) * p:
                    a, b = 1 - a, 1 - b
                p = b * p / (a * (1 - p) + b * p)
            if trans is not None:
                p = trans[0] + (trans[1] - trans[0]) * p
            self.p[j] = p

    def gain(self, j, weights, trans):
        # Expected change in a linear functional of the full posterior.
        z, o = self.zero[j], self.one[j]
        change = self.prob[z] * trans[0] - self.prob[o] * (1 - trans[1])
        return change @ (weights[o] - weights[z])


def calendar(s, index, m, items, pairs, pools, params, means):
    end = boundary(s, 150)
    p, avg, start = prefix(s, m, items)
    for _, q, k, y in s[start:end]:
        if q in index:
            p[k] = update(m, index[q], p[k], y)
    batches = []
    for _, group in groupby(s[end:], lambda r: r[0]):
        block = [(q, k) for _, q, k, _ in group if q in index]
        if block:
            batches.append(block)
    ids = sorted({k for block in batches for q, h in block for k in pairs.get(q, (h,))})
    slot = {k: i for i, k in enumerate(ids)}
    used = {q for _, q, k, y in s}
    practice = [tuple(i for q, i in pools[k] if q not in used) for k in ids]
    linked = {
        slot[k] for block in batches for q, _ in block if q in pairs for k in pairs[q]
    }
    initial = [p[k] for k in ids]
    template = Belief(initial, linked)
    shape = (len(batches), len(ids))
    private = np.zeros(shape)
    public = np.zeros(shape)
    equal = np.zeros(shape)
    weights = np.zeros((len(batches), len(template.prob)))
    expect = np.zeros_like(weights)
    last = np.full(len(ids), -1)
    stages = []
    overlaps = 0
    for w, block in enumerate(batches):
        marks = []
        for q, k in block:
            i = index[q]
            if q not in pairs:
                j = slot[k]
                private[w, j] += m["E"][i][1] - m["E"][i][0]
                public[w, j] += means[k]
                equal[w, j] += means[k]
                last[j] = w
                marks.append((i, j, None))
            else:
                a, b = pairs[q]
                j, l = slot[a], slot[b]
                e = table(params, items["rate"][i], avg)
                proxy = table(params, means[a, b], avg).mean(axis=0)
                like = template.weight(j, l, e)
                weights[w] += like
                expect[w] += template.weight(j, l, proxy)
                equal[w, j] += (proxy[3] - proxy[0]) / 2
                equal[w, l] += (proxy[3] - proxy[0]) / 2
                last[j] = last[l] = w
                marks.append((i, None, like))
        stages.append(marks)
    for w, block in enumerate(batches):
        for q, k in block:
            if q in pairs:
                overlaps += int(any(last[slot[x]] > w for x in pairs[q]))

    def tail(v):
        return v[::-1].cumsum(axis=0)[::-1]

    return (
        initial,
        linked,
        practice,
        stages,
        last,
        tail(private),
        tail(public),
        tail(equal),
        tail(weights),
        tail(expect),
        sum(map(len, batches)),
        overlaps,
    )


def legal_pool(last, left, w, clock):
    allowed = (last >= w) & (left > 0)
    if clock is None:
        return np.flatnonzero(allowed)
    if not clock[w]:
        return ()
    later = np.flatnonzero(clock[w + 1 :]) + w + 1
    if later.size:
        windows = last[None, :] >= later[:, None]
        surplus = windows @ left - np.arange(len(later), 0, -1)
        if surplus.min() < 0:
            raise RuntimeError("Overbooked")
        if surplus.min() == 0:
            allowed &= ~windows[surplus.argmin()]
    if not allowed.any():
        raise RuntimeError("Infeasible timetable")
    return np.flatnonzero(allowed)


def simulate(job, m, mode, tape, exam, clock=None):
    (
        start,
        linked,
        practice,
        stages,
        last,
        private,
        public,
        equal,
        weights,
        expect,
        size,
        _,
    ) = job
    model = Belief(start, linked)
    trans = m["T"][0]
    left = np.array(list(map(len, practice)))
    plan = []
    gain = 0.0
    for w, batch in enumerate(stages):
        legal = legal_pool(last, left, w, clock)
        values = marginal(model.p, trans) * (equal[w] if mode == "equal" else public[w])
        if mode != "equal":
            for j in legal:
                if j in linked:
                    values[j] += model.gain(j, expect[w], trans)
        k = max(legal, key=values.__getitem__) if len(legal) else None
        if k is not None and (clock is not None or values[k] > 0):
            depth = len(practice[k]) - left[k]
            i = practice[k][depth]
            gain += marginal(model.p[k], trans) * private[w, k]
            if k in linked:
                gain += model.gain(k, weights[w], trans)
            u = None if mode == "static" else tape[k, depth]
            model.solo(k, m["E"][i], u, trans)
            left[k] -= 1
            plan.append(k)
        else:
            plan.append(None)
        if mode == "static":
            continue
        # Same-timestamp exams are passive. No practice within this loop.
        for i, j, like in batch:
            if like is None:
                model.solo(j, m["E"][i], exam[i])
            elif mode != "hide_dual":
                model.grade(like, exam[i])
    if clock is not None:
        assert tuple(k is not None for k in plan) == clock
    return gain * 100 / size, plan


def evaluate(db, bank, index, m, items, pairs, pools, params, out, reps, variant):
    means = defaultdict(list)
    for q, i in index.items():
        if q in pairs:
            means[pairs[q]].append(items["rate"][i])
        else:
            means[items["items"][i][0]].append(m["E"][i][1] - m["E"][i][0])
    means = {k: (r if isinstance(k, tuple) else np.mean(r)) for k, r in means.items()}
    rows = []
    scope = Counter()
    modes = ("static", "equal", "hide_dual", "joint")
    for uid, s in db.items():
        key = sha("kt4-student|" + uid)
        if key not in bank:
            continue
        job = calendar(s, index, m, items, pairs, pools, params, means)
        n = len(job[3])
        rng = np.random.default_rng(int(key[:16], 16))
        test = np.random.default_rng(int(key[16:32], 16))
        baseline, plan = simulate(job, m, "static", None, None)
        clock = tuple(k is not None for k in plan)
        samples = []
        for _ in range(reps):
            tape = rng.random((len(job[0]), n))
            exam = test.random(len(index))
            results = [(baseline, plan)] + [
                simulate(job, m, mode, tape, exam, clock) for mode in modes[1:]
            ]
            if not job[1]:
                assert all(path == results[-1][1] for _, path in results[1:])
            samples.append([(x, int(path != results[-1][1])) for x, path in results])
        rows.append((bool(job[1]), bool(job[-1]), np.mean(samples, axis=0)))
        scope.update(
            students=1,
            tests=job[-2],
            practice=sum(clock),
            zero=int(not any(clock)),
            later=job[-1],
        )
    assert len(rows) == len(bank)
    results = []
    for label, records in [
        ("all", rows),
        ("dual", [r for r in rows if r[0]]),
        ("later", [r for r in rows if r[1]]),
    ]:
        data = np.array([r[2] for r in records])
        for j, mode in enumerate(modes):
            results.append(
                dict(
                    fit=variant,
                    cohort=label,
                    policy=mode,
                    students=len(records),
                    reps=reps,
                    gain_pp=data[:, j, 0].mean(),
                    paths_changed=round(reps * data[:, j, 1].sum()),
                    students_changed=int((data[:, j, 1] > 0).sum()),
                    **paired(data[:, -1, 0], data[:, j, 0]),
                )
            )
    print(scope, flush=True)
    save(out / f"T3_full_{variant}.csv", results)
    save(out / f"T3_timetable_{variant}.csv", [dict(scope)])
