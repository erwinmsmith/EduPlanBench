"""Evaluate an assessment requiring the components and their joint application."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .capstone import Outcomes, construct, rebuild
from .course_kt import calendar
from .exam_plan import comparison, control, independent, syllabus
from .joint_kt import paired, prefix
from .preparation import calibration
from .shared_course import fixed_bound, simulate

ENDPOINTS = ("components", "integrated", "matched", "triple", "fallback")
POLICIES = (
    "full",
    "fixed",
    "without_pairs",
    "recent",
    "frozen_partner",
    "separate",
    "double",
    "sum",
    "switch",
    "focus_joint",
    "focus_double",
    "focus_separate",
    "protect_transfer",
    "protect_components",
    "protect_groups",
    "protect_static",
)


def learner(units, audit, reps, seed):
    if not any(u.slots for u in units) or not any(a["components"] for a in audit):
        return {}, {}
    c = construct(units)
    out = Outcomes(c, audit, terminal=ENDPOINTS)
    scale = 100 / len(c.goals)
    if (
        out.counts["components"] != len(c.goals)
        or out.counts["integrated"] != out.counts["matched"]
    ):
        raise ValueError("Different assessment coverage")
    info = {
        "start_exit": sum(np.sum(c.units[g.unit].prior * g.sealed) for g in c.goals)
        * scale
    }
    for j, name in enumerate(out.names):
        if out.counts[name]:
            info["start_" + name] = 100 * out.baseline[j] / out.counts[name]
    values = defaultdict(dict)
    for policy in POLICIES:
        n = 1 if policy == "fixed" else reps
        mode = policy if policy in ("fixed", "without_pairs", "recent") else "rolling"
        course = c
        choose = None
        if policy.startswith("protect_"):
            choose = comparison(c, audit, policy)
        elif policy == "frozen_partner":
            course = independent(c)
        elif mode == "rolling" and policy != "full":
            course = control(c, audit, policy)
        metrics, record = out.recorder(n)
        gain, plan = simulate(course, n, seed, mode, record=record, selector=choose)
        np.testing.assert_allclose(
            gain,
            metrics[:, out.names.index("triple")]
            + metrics[:, out.names.index("fallback")],
            atol=1e-10,
        )
        if policy == "full":
            reference = plan
        else:
            info["different_" + policy] = np.mean(np.any(plan != reference, axis=0))
        values["exit"][policy] = np.broadcast_to(gain * scale, (reps,))
        for j, name in enumerate(out.names):
            if out.counts[name]:
                values[name][policy] = np.broadcast_to(
                    metrics[:, j] * (100 / out.counts[name]), (reps,)
                )
        if policy == "fixed":
            default = plan[:, 0]
    bound = fixed_bound(c) * scale
    if bound + 1e-8 < values["exit"]["fixed"][0]:
        raise ArithmeticError("Fixed plan exceeds relaxation")
    values["exit"]["blind_bound"] = np.full(reps, bound)
    delta, _ = simulate(c, reps, seed, "review", default)
    values["exit"]["review_bound"] = values["exit"]["fixed"] + delta * scale
    return info, values


def summarize(grouped, sample, model, reps):
    for grade, policies in grouped.items():
        contrasts = [("full", m) for m in policies if m != "full"]
        contrasts += [
            (p, "separate")
            for p in (
                "protect_transfer",
                "protect_components",
                "protect_groups",
                "protect_static",
                "double",
                "switch",
                "sum",
            )
        ]
        contrasts += [("focus_joint", p) for p in ("focus_double", "focus_separate")]
        contrasts.append(("protect_groups", "protect_static"))
        for left, right in contrasts:
            a, b = (np.asarray(policies[k]) for k in (left, right))
            if a.shape != b.shape or a.shape[1] != reps:
                raise ArithmeticError("Unpaired policies")
            yield dict(
                sample=sample,
                model=model,
                grade=grade,
                policy=left,
                control=right,
                learners=len(a),
                reps=reps,
                mean=a.mean(),
                baseline=b.mean(),
                mc_se=(a - b).mean(axis=0).std(ddof=1) / np.sqrt(reps),
                **paired((a - b).mean(axis=1), 0.0),
            )


def study(cache, production, raw, fit, out, reps, limit=None):
    if reps < 2 or (limit is not None and limit < 2):
        raise ValueError("Need repeated learners and tapes")
    db, _, items, model, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    rates = {q: items["rate"][index[q]] for q in pairs}
    out.mkdir(exist_ok=True, parents=True)
    details = []
    effects = []
    for sample, users in samples.items():
        for name in ("additive", "both"):
            params = frozen[name]
            grouped = defaultdict(lambda: defaultdict(list))
            for i, uid in enumerate(users[:limit]):
                s = db[uid]
                used = {q for _, q, *_ in s}
                if len(used) != len(s):
                    raise ValueError("Requires first attempts")
                base = list(
                    calendar(s, items, model, index, pairs, pool, bank, solo, params)
                )
                ability = prefix(s, model, items)[1]
                seed = int(sha("exit-transfer|" + uid)[:16], 16)
                original, audit, counts = rebuild(
                    base,
                    used,
                    pool,
                    bank,
                    pairs,
                    rates,
                    ability,
                    params,
                    model,
                    index,
                    "matched",
                )
                units, ledger = syllabus(
                    original, audit, used, bank, pairs, rates, ability, params
                )
                info, values = learner(units, ledger, reps, seed)
                row = dict(sample=sample, model=name, learner=i, **counts, **info)
                for grade, policies in values.items():
                    for policy, x in policies.items():
                        grouped[grade][policy].append(x)
                        row[grade + "_" + policy] = x.mean()
                details.append(row)
            effects.extend(summarize(grouped, sample, name, reps))
            keys = dict.fromkeys((k for row in details for k in row), "")
            save(out / "T3_exam_students.csv", [{**keys, **row} for row in details])
            save(out / "T3_exam_effects.csv", effects)
            print(sample, name, len(details), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", required=True, type=int)
    p.add_argument("--limit", type=int)
    study(**vars(p.parse_args()))
