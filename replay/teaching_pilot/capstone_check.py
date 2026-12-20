"""Check joint forecasts against actual first solo attempts after a paired quiz."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save

from .course_kt import calendar, mask, update_axis
from .preparation import calibration


def score(beliefs, left, right):
    """Uniform average over tied attempts, before observing either target."""
    total = np.zeros(5)
    for e, y in left:
        for f, z in right:
            joint = np.sum(beliefs * (e * f), axis=1)
            independent = np.sum(beliefs[0] * e) * np.sum(beliefs[0] * f)
            forecast = np.append(joint, independent)
            total[:4] += (forecast - y * z) ** 2
            total[4] += y * z
    return total / (len(left) * len(right))


def target_checks(u):
    """One observation per skill pair in each panel. No later mark enters its forecast."""
    tests = defaultdict(list)
    bits = [mask(len(u.tools), k) for k in range(len(u.tools))]
    solo = defaultdict(dict)
    for v in u.visits:
        for axes, _, _, y in v.tests:
            if len(axes) != 2 or y is None:
                raise ValueError("Requires original joint assessments")
            tests[tuple(sorted(axes))].append(v.date)
        for k, e, y in v.observed:
            solo[k].setdefault(v.date, []).append((np.asarray(e)[bits[k]], y))
    observations = defaultdict(list)
    for (a, b), dates in tests.items():
        for phase, day in (("first", min(dates)), ("last", max(dates))):
            left = next((row for d, row in solo[a].items() if d > day), None)
            right = next((row for d, row in solo[b].items() if d > day), None)
            if left and right:
                observations[day].append((phase, left, right))
    beliefs = np.stack([u.prior] * 3)
    for v in u.visits:
        weights = np.ones_like(beliefs)
        for _, _, e, y in v.tests:
            weights[0] *= e if y else 1 - e
        for k, e, y in v.observed:
            profile = np.asarray(e)[bits[k]]
            weights[:2] *= profile if y else 1 - profile
        beliefs *= weights
        beliefs /= beliefs.sum(axis=1, keepdims=True)
        for k, _, _ in v.observed:
            beliefs = update_axis(beliefs, k, u.move)
        for phase, left, right in observations[v.date]:
            yield phase, score(beliefs, left, right)


def study(cache, production, raw, fit, out):
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rows = []
    for sample, users in samples.items():
        for name in ("additive", "both"):
            for i, uid in enumerate(users):
                rec = db[uid]
                if len(rec) != len({q for _, q, *_ in rec}):
                    raise ValueError("Requires first attempts")
                values = defaultdict(list)
                for u in calendar(
                    rec, items, model, index, pairs, pool, bank, solo, frozen[name]
                ):
                    for phase, v in target_checks(u):
                        values[phase].append(v)
                for phase, series in sorted(values.items()):
                    full, skip, frozen_prior, independent, hits = np.mean(
                        series, axis=0
                    )
                    rows.append(
                        {
                            "sample": sample,
                            "model": name,
                            "learner": i,
                            "phase": phase,
                            "goals": len(series),
                            "full": full,
                            "without_pairs": skip,
                            "no_feedback": frozen_prior,
                            "independent": independent,
                            "passed": hits,
                        }
                    )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T3_capstone_observed.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
