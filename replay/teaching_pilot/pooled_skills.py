"""Training-only shared single-tag observation model for sparse XES combinations."""

from collections import Counter
from itertools import groupby

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, logit

from construct_audit.milestones import update
from construct_audit.signals import sha

from .joint_kt import estimate, prefix


@njit
def nll(seq, prob, trans):
    total = 0.0
    a, b = trans
    p = 0.0
    for i, y, start in seq:
        if start >= 0:
            p = start
        wrong, right = prob[int(i)]
        if not y:
            wrong, right = 1 - wrong, 1 - right
        likelihood = (1 - p) * wrong + p * right
        total -= np.log(likelihood)
        p = a + (b - a) * p * right / likelihood
    return total / len(seq)


def fit_sparse(db, tags, original, m):
    """Retain initial mastery and practice dynamics. Estimate a common ordered
    log-odds effect for solo questions with train-only item rate offsets.
    """
    train = [
        s for u, s in db.items() if int(sha("v2-raw-locked|" + u)[:16], 16) % 5 < 3
    ]
    count = Counter()
    hits = Counter()
    for s in train:
        _, _, first = prefix(s, m, original)
        for _, q, k, y in s[first:]:
            if tags[q][0] != k:
                raise ValueError("Wrong primary tag")
            count[q] += 1
            hits[q] += y
    skills = {tags[q][0] for q in count if len(tags[q]) == 1}
    questions = sorted(
        q
        for q in count
        if len(tags[q]) in (1, 2)
        and set(tags[q]) <= skills
        and len(set(tags[q])) == len(tags[q])
    )
    solo = {q for q in questions if len(tags[q]) == 1}
    index = {q: i for i, q in enumerate(questions)}
    rates = [(hits[q] + 0.5) / (count[q] + 1.0) for q in questions]
    items = {
        "items": [(tags[q][0], q) for q in questions],
        "kc": sorted(skills),
        "rate": rates,
        "n": [count[q] for q in questions],
        "strata": original["strata"],
    }
    data = []
    for s in train:
        p, _, first = prefix(s, m, items)
        seq = {}
        for _, q, k, y in s[first:]:
            if q in solo:
                rows = seq.setdefault(k, [])
                rows.append((index[q], y, -1 if rows else p[k]))
        for v in seq.values():
            data.extend(v)
    packed = np.asarray(data, dtype=float)
    del data
    offset = logit(rates)[:, None]
    trans = np.asarray(m["T"][0])

    def emission(x):
        return expit(offset + np.array([x[0], x[0] + x[1]]))

    res = minimize(
        lambda x: nll(packed, emission(x), trans),
        np.zeros(2),
        method="L-BFGS-B",
        bounds=[(None, None), (0, None)],
    )
    if not res.success:
        raise ValueError(res.message)
    model = {**m, "E": emission(res.x).tolist(), "B": [0] * len(questions)}
    dual = []
    for s in train:
        p, ability, first = prefix(s, model, items)
        for _, batch in groupby(s[first:], lambda r: r[0]):
            rows = list(batch)
            for _, q, k, y in rows:
                if q in index and q not in solo:
                    a, b = tags[q]
                    dual.append((p[a], p[b], rates[index[q]], ability, y))
            for _, q, k, y in rows:
                if q in solo:
                    p[k] = update(model, index[q], p[k], y)
    params = {k: estimate(np.asarray(dual), k).tolist() for k in ("additive", "both")}
    report = {
        "train_students": len(train),
        "skills": len(skills),
        "solo": len(solo),
        "dual": len(questions) - len(solo),
        "solo_exposures": len(packed),
        "dual_exposures": len(dual),
        "solo_intercept": float(res.x[0]),
        "solo_gap": float(res.x[1]),
        **params,
    }
    return items, model, report


def lattice(prior, objectives, tools, trans, mode, h):
    """Exact dynamic programming for independent A and C after marginalizing B.
    Interleaved histories with the same ordered marks on each skill coincide.
    Keep the two evaluation columns separate when selecting actions.
    """
    from .joint_kt import weights

    left = prior[1] + prior[3]
    right = prior[2] + prior[3]
    if not np.allclose(prior, weights(left, right)):
        raise ValueError("Require separable starting belief")
    sizes = [min(len(x), h) for x in tools]
    states = []
    for k, start in enumerate((left, right)):
        seq = [np.atleast_1d(start)]
        bit = (np.arange(4) >> k) & 1
        chance = trans[k] @ bit
        for e in tools[k][: sizes[k]]:
            p = seq[-1]
            if mode != "static":
                u = p * e[1 << k]
                v = u + (1 - p) * e[0]
                p = np.concatenate(((p - u) / (1 - v), u / v))
            seq.append(chance[0] * (1 - p) + chance[1 << k] * p)
        states.append(seq)
    layer = {}
    for remaining in range(1, h + 1):
        stage = {}
        for i in range(
            max(0, h - remaining - sizes[1]), min(sizes[0], h - remaining) + 1
        ):
            j = h - remaining - i
            p = weights(states[0][i][:, None], states[1][j][None, :])
            best = None
            for k, depth in enumerate((i, j)):
                if depth >= sizes[k]:
                    continue
                T = trans[k]
                if remaining == 1:
                    alpha = np.broadcast_to(T @ objectives, (*p.shape[:2], 4, 2))
                else:
                    following = layer[i + int(k == 0)]
                    if mode == "static":
                        alpha = np.einsum("ij,...jk->...ik", T, following)
                    else:
                        e = tools[k][depth][:, None]
                        wrong, right_path = np.split(following, 2, axis=k)
                        alpha = (1 - e) * np.einsum(
                            "ij,...jk->...ik", T, wrong
                        ) + e * np.einsum("ij,...jk->...ik", T, right_path)
                score = (
                    (p * (T @ objectives[:, 0])).sum(-1)
                    if mode == "greedy"
                    else (p * alpha[..., 0]).sum(-1)
                )
                if best is None:
                    best = score
                    chosen = alpha
                    move = np.full_like(score, k, dtype=int)
                else:
                    win = score > best
                    best = np.where(win, score, best)
                    chosen = np.where(win[..., None, None], alpha, chosen)
                    move = np.where(win, k, move)
            if best is None:
                raise ValueError("Insufficient supply")
            stage[i] = chosen
        layer = stage
    if not np.isfinite(layer[0]).all():
        raise ArithmeticError("Nonfinite policy value")
    return layer[0][0, 0], (int(move[0, 0]),)
