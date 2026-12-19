"""Normalized logged-policy evaluation with empirical, stratum-specific propensities."""

import numpy as np
import pandas as pd
from scipy.stats import t


def estimate(values, clusters, influence=None):
    """Average of values with centered influence scaled as an observation, not a total."""
    values = np.asarray(values, dtype=float)
    avg = values.mean()
    inf = values - avg if influence is None else np.asarray(influence)
    by_cluster = pd.Series(inf).groupby(np.asarray(clusters)).sum()
    k = len(by_cluster)
    margin = np.nan
    if k > 1:
        margin = (
            t.ppf(0.975, k - 1)
            * np.linalg.norm(by_cluster)
            * np.sqrt(k / (k - 1))
            / len(values)
        )
    return {
        "estimate": avg,
        "low": avg - margin,
        "high": avg + margin,
        "clusters": k,
        "n": len(values),
    }


def replay(arm, y, choice, mix=False):
    """Within one stratum. Also differentiate the empirical arm and mix frequencies."""
    arm = np.asarray(arm, int)
    y = np.asarray(y, float)
    choice = np.asarray(choice, int)
    if (np.setdiff1d(np.union1d(arm, choice), np.arange(3))).size:
        raise ValueError("Unsupported arm")
    counts = np.bincount(arm, minlength=3)
    if counts.min() == 0:
        raise ValueError("A trial arm is missing. Do not extrapolate.")
    p = counts / len(arm)
    selected = arm == choice
    if mix:
        means = np.bincount(arm, weights=y) / counts
        q = np.bincount(choice, minlength=3) / len(arm)
        value = q @ means
        influence = means[choice] - value + q[arm] / p[arm] * (y - means[arm])
        return value, influence
    if not selected.any():
        raise ValueError("No matching actions")
    weights = selected / p[arm]
    value = weights @ y / weights.sum()
    residual = selected * (y - value)
    center = np.bincount(arm, weights=residual, minlength=3) / counts
    influence = (residual - center[arm]) / p[arm] / weights.mean()
    return value, influence


def replay_weights(arm, choice, mix=False):
    counts = np.bincount(arm, minlength=3)
    if mix:
        return np.bincount(choice, minlength=3)[arm] / len(arm) / counts[arm]
    w = (arm == choice) / counts[arm]
    return w / w.sum()


def compare(frame, actions, policies, contrasts, mixture_of):
    """Keep every policy on the same students, including non-returns."""
    d = frame.reset_index(drop=True)
    arm = d.arm.to_numpy(int)
    y = d.success.to_numpy(float)
    decisions = {name: np.full(len(d), i) for i, name in enumerate(actions)}
    decisions.update({name: d[name].to_numpy(int) for name in policies})
    decisions["mix"] = decisions[mixture_of]
    if "pool" in policies:
        decisions["pool_mix"] = decisions["pool"]
    mixtures = {"mix", "pool_mix"}
    missing = d.upper.to_numpy(float) - y
    if np.any(missing < -np.finfo(float).eps):
        raise ValueError("Invalid missingness bounds")
    groups = list(d.groupby("period").indices.values())
    rows = []
    stats = {}
    for name, choice in decisions.items():
        v = np.empty(len(d))
        inf = np.empty(len(d))
        weights = np.zeros(len(d))
        for idx in groups:
            v[idx], inf[idx] = replay(arm[idx], y[idx], choice[idx], name in mixtures)
            weights[idx] = (
                len(idx)
                / len(d)
                * replay_weights(arm[idx], choice[idx], name in mixtures)
            )
        np.testing.assert_allclose(weights @ y, v.mean())
        stats[name] = (v, inf, weights)
        rec = dict(
            policy=name,
            missing_upper=weights @ d.upper.to_numpy(float),
            effective_n=1 / (weights @ weights),
            **estimate(v, d.cluster, inf),
        )
        for i, label in enumerate(actions):
            rec["offer_" + label] = int((choice == i).sum())
            rec["matched_" + label] = (
                int(((choice == i) & (arm == i)).sum())
                if name not in mixtures
                else None
            )
        rows.append(rec)
    delta = []
    for a, b in contrasts:
        v, iv, wa = stats[a]
        w, iw, wb = stats[b]
        changed = decisions[a] != decisions[b]
        diagnostic = {}
        if not mixtures.intersection((a, b)):
            diagnostic = {
                "changed": int(changed.sum()),
                "match_new": int(np.sum(changed & (decisions[a] == arm))),
                "match_reference": int(np.sum(changed & (decisions[b] == arm))),
            }
        # The same unknown retest result enters both policies. Bound their paired difference jointly.
        increment = (wa - wb) * missing
        difference = (v - w).mean()
        delta.append(
            dict(
                policy=a,
                baseline=b,
                **diagnostic,
                missing_low=difference + np.minimum(increment, 0).sum(),
                missing_high=difference + np.maximum(increment, 0).sum(),
                **estimate(v - w, d.cluster, iv - iw),
            )
        )
    return rows, delta


def by_arm(frame, actions, metrics):
    rows = []
    for a, name in enumerate(actions):
        part = frame.loc[frame.arm == a]
        row = {"arm": name, "n": len(part)}
        for field in metrics:
            row[field] = part[field].mean()
            row[field + "_n"] = int(part[field].count())
        rows.append(row)
    return rows


def arm_differences(frame, actions, metrics):
    rows = []
    for i, name in enumerate(actions[1:], 1):
        d = frame.loc[frame.arm.isin([0, i])]
        exposed = d.arm.eq(i).to_numpy()
        for metric in metrics:
            y = d[metric].to_numpy(float)
            if not exposed.any() or exposed.all() or not np.isfinite(y).all():
                continue
            a, b = y[exposed].mean(), y[~exposed].mean()
            inf = np.where(
                exposed, (y - a) / exposed.mean(), -(y - b) / (1 - exposed.mean())
            )
            rows.append(
                dict(
                    arm=name,
                    baseline=actions[0],
                    metric=metric,
                    **estimate(np.full(len(d), a - b), d.cluster, inf),
                )
            )
    return rows
