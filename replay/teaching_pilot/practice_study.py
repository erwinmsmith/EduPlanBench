"""Build the new editable XES practice modules and play courses."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .course_kt import calendar
from .joint_kt import prefix
from .practice_class import kernels, modules, teach
from .practice_fit import fit
from .preparation import calibration


def study(cache, production, raw, fit_file, out, reps, limit=None):
    if reps < 1 or limit is not None and limit < 1:
        raise ValueError("Empty study")
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit_file
    )
    params = frozen["both"]
    learned = fit(db, items, model, index, pairs, params)
    kernel = kernels(learned)
    out.mkdir(exist_ok=True, parents=True)
    (out / "T3_practice_fit.json").write_text(json.dumps(learned, indent=2) + "\n")
    result = []
    for sample, users in samples.items():
        for i, uid in enumerate(users[:limit]):
            s = db[uid]
            if len({q for _, q, *_ in s}) != len(s):
                raise ValueError("Requires first attempts")
            base = calendar(s, items, model, index, pairs, pool, bank, solo, params)
            rows = Counter()
            for m in modules(
                s,
                base,
                items,
                model,
                index,
                pairs,
                pool,
                bank,
                params,
                prefix(s, model, items)[1],
            ):
                rows["modules"] += 1
                rows["lessons"] += len(m.dates)
                rows["goals"] += len(m.grade)
                rows["prior"] += np.sum(m.grade * m.prior)
                combined = any(len(pool[0].axes) == 2 for pool in m.practice)
                rows["joint_menu"] += bool(m.dates) and combined
                seed = int(sha(uid + str(m.skills))[:16], 16)
                for mode in ("adaptive", "scheduled", "solo_first"):
                    gain, joint, cross, path = teach(m, kernel, reps, seed, mode)
                    rows[mode] += gain.mean()
                    rows[mode + "_joint"] += joint.mean()
                    rows[mode + "_bridge"] += cross.mean()
                    if mode == "adaptive":
                        adaptive = path
                    if mode == "scheduled":
                        rows["changed"] += np.mean((adaptive != path).sum(axis=0))
            for k in ("prior", "adaptive", "scheduled", "solo_first"):
                rows[k] = 100 * rows[k] / rows["goals"] if rows["goals"] else None
            result.append(dict(sample=sample, learner=i, reps=reps, **rows))
        print(sample, len(result), flush=True)
    names = dict.fromkeys((k for row in result for k in row), 0)
    save(out / "T3_practice.csv", [{**names, **r} for r in result])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit_file", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", required=True, type=int)
    p.add_argument("--limit", type=int)
    study(**vars(p.parse_args()))
