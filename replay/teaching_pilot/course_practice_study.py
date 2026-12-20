"""Closed-loop XES3G5M teaching on a learner-wide practice calendar."""

import argparse
import json
from pathlib import Path

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .course_kt import calendar
from .course_practice import Term, teach_term
from .joint_kt import prefix
from .practice_class import kernels, modules
from .practice_fit import fit
from .preparation import calibration

MODES = ("respond", "plan", "adaptive", "scheduled", "solo_first")


def evaluate(term, reps, seed):
    row = {
        "reps": reps,
        "goals": term.goals,
        "modules": len(term.parts),
        "lessons": len(term.dates),
        "module_dates": sum(len(x.dates) for x in term.parts),
        "queues": len(term.queues),
        "joint_menu": int(bool(term.dates) and any(~term.single)),
        "prior": 100 * term.prior / term.goals if term.goals else None,
    }
    runs = {mode: teach_term(term, reps, seed, mode) for mode in MODES}
    for mode, result in runs.items():
        row[mode] = 100 * result["gain"].mean() / term.goals if term.goals else None
        for name in ("joint", "bridge"):
            row[mode + "_" + name] = result[name].mean()
    row["foresight"] = runs["respond"]["foresight"].mean()
    for name in ("plan", "adaptive", "scheduled"):
        row["changed_" + name] = (
            (runs["respond"]["path"] != runs[name]["path"]).sum(axis=0).mean()
        )
    return row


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
    (out / "T3_term_fit.json").write_text(json.dumps(learned, indent=2) + "\n")
    rows = []
    for sample, roster in samples.items():
        for learner, uid in enumerate(roster[:limit]):
            s = db[uid]
            if len({q for _, q, *_ in s}) != len(s):
                raise ValueError("Need first attempts")
            base = calendar(s, items, model, index, pairs, pool, bank, solo, params)
            term = Term(
                modules(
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
                ),
                kernel,
            )
            result = evaluate(term, reps, int(sha("term|" + uid)[:16], 16))
            rows.append(dict(sample=sample, learner=learner, **result))
            if learner % 10 == 0:
                save(out / "T3_term.csv", rows)
                print(sample, learner + 1, flush=True)
    save(out / "T3_term.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit_file", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--reps", required=True, type=int)
    parser.add_argument("--limit", type=int)
    study(**vars(parser.parse_args()))
