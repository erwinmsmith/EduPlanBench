"""Predict actual held-out, post-practice returns to a knowledge component."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save

from .course_kt import calendar, mask, update_axis
from .preparation import calibration


def observed(unit):
    """For A+B, practice A, A+C, require that A is the practiced connecting skill.

    Each target is counted once per category regardless of the number of possible
    precursors. The union de-duplicates across categories. All observations tied
    at a timestamp arrive after all forecasts for that timestamp.
    """
    previous = {}
    practiced = {}
    bits = [mask(len(unit.tools), k) for k in range(len(unit.tools))]
    beliefs = np.stack([unit.prior, unit.prior])
    errors = defaultdict(list)
    for visit in unit.visits:
        weights = np.ones_like(beliefs)
        for axes, _, e, y in visit.tests:
            if y is None or len(axes) != 2:
                raise ValueError("Requires original paired records")
            key = frozenset(axes)
            same = (
                any(practiced.get(k, -1) > previous[key] for k in key)
                if key in previous
                else False
            )
            transfer = any(
                other != key and any(practiced.get(k, -1) > date for k in key & other)
                for other, date in previous.items()
            )
            if same or transfer:
                loss = (beliefs @ e - y) ** 2
                errors["union"].append(loss)
                if same:
                    errors["same"].append(loss)
                if transfer:
                    errors["transfer"].append(loss)
                if transfer and not same:
                    errors["transfer_only"].append(loss)
            weights[0] *= e if y else 1 - e
        for axes, *_ in visit.tests:
            previous[frozenset(axes)] = visit.date
        for k, item, y in visit.observed:
            practiced[k] = visit.date
            e = np.asarray(item)[bits[k]]
            weights *= e if y else 1 - e
        beliefs *= weights
        beliefs /= beliefs.sum(axis=1, keepdims=True)
        for k, _, _ in visit.observed:
            beliefs = update_axis(beliefs, k, unit.move)
    return errors


def study(cache, production, raw, fit, out):
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rows = []
    for sample, users in samples.items():
        for name in ("additive", "both"):
            for i, uid in enumerate(users):
                records = db[uid]
                if len({q for _, q, *_ in records}) != len(records):
                    raise ValueError("Expected distinct first attempts")
                grouped = defaultdict(list)
                for u in calendar(
                    records, items, model, index, pairs, pool, bank, solo, frozen[name]
                ):
                    for category, losses in observed(u).items():
                        grouped[category].extend(losses)
                for category, losses in sorted(grouped.items()):
                    full, without = np.mean(losses, axis=0)
                    rows.append(
                        {
                            "sample": sample,
                            "model": name,
                            "learner": i,
                            "target": category,
                            "count": len(losses),
                            "full": full,
                            "without_pairs": without,
                        }
                    )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T3_observed.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
