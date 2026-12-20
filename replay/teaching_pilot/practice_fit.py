"""Estimate KT practice transitions from the next single-skill response in training."""

from collections import defaultdict
from itertools import groupby

import numpy as np
from scipy.optimize import minimize

from construct_audit.signals import sha

from .course_kt import joint
from .joint_kt import prefix, table


def training_examples(db, items, model, index, pairs, params):
    """Follow each exposed skill to its next identifiable attempt.
    A tied or intervening exposure ends the link. No outcome after the training
    student's current batch contributes to its pre-practice posterior.
    """
    rows = defaultdict(list)
    for uid, records in db.items():
        if int(sha("v2-raw-locked|" + uid)[:16], 16) % 5 >= 3:
            continue
        p, ability, begin = prefix(records, model, items)
        last = {}
        for _, batch in groupby(records[begin:], lambda x: x[0]):
            current = defaultdict(list)
            updates = {}
            for _, q, k, y in batch:
                if q in pairs:
                    pair = pairs[q]
                    a, b = pair
                    e = table(np.asarray(params), items["rate"][index[q]], ability)
                    post = joint([p[a], p[b]]) * (e if y else 1 - e)
                    post /= post.sum()
                    for role, skill in enumerate(pair):
                        current[skill].append(("pair" + str(role), y, post, None))
                elif q in index:
                    e = np.asarray(model["E"][index[q]])
                    post = np.array([1 - p[k], p[k]]) * (e if y else 1 - e)
                    post /= post.sum()
                    current[k].append(("solo", y, post, e))
                else:
                    current[k].append(None)
            for k, events in current.items():
                prev = last.pop(k, None)
                if len(events) != 1 or events[0] is None:
                    continue
                name, y, post, e = events[0]
                if name == "solo":
                    if prev is not None:
                        kind, mark, belief = prev
                        rows[kind, mark].append((*belief, *e, y))
                    a, b = model["T"][0]
                    updates[k] = a + (b - a) * post[1]
                last[k] = (name, y, post)
            p.update(updates)
    return rows


def estimate(rows, axis):
    """Maximum likelihood of the next solo response, conditional on exercise feedback.
    The only order constraint is retention >= acquisition, holding the partner fixed.
    """
    z = np.asarray(rows, dtype=float)
    belief = z[:, :-3]
    e0, e1, y = z[:, -3:].T
    x = belief * (e1 - e0)[:, None]
    if not np.all((0 < e0) & (e0 <= e1) & (e1 < 1)):
        raise ValueError("Invalid calibration")
    n = x.shape[1]
    lows = np.array([i for i in range(n) if not (i >> axis) & 1])
    highs = lows + (1 << axis)

    def objective(theta):
        p = e0 + np.einsum("ij,j->i", x, theta)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
        return loss, np.einsum("i,ij->j", (p - y) / (p * (1 - p)), x) / len(p)

    fit = minimize(
        objective,
        np.full(n, 0.5),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "ineq", "fun": lambda v: v[highs] - v[lows]},
        options={"ftol": 1e-12},
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.x


def fit(db, items, model, index, pairs, params):
    examples = training_examples(db, items, model, index, pairs, params)
    result = {}
    for name in ("solo", "pair0", "pair1"):
        result[name] = [
            {
                "n": len(examples[name, y]),
                "post": estimate(examples[name, y], int(name == "pair1")).tolist(),
            }
            for y in (0, 1)
        ]
    return result
