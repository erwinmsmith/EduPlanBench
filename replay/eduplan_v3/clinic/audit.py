"""Paired deployment on the previous seminars. No API calls."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from ..curriculum.audit import csv_file
from ..derivation.audit import frequencies
from ..derivation.source import manifest
from ..goals.audit import PANELS_BY_ID, histories
from ..goals.solver import METHODS
from ..portfolio.source import load
from ..rounds.audit import compare, fit, gather
from ..seminar.core import agendas, project
from ..seminar.solver import estimate
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from ..unitreview.materials import guide, teaching_library
from .core import REPAIR, Teacher, replay
from .remaining import GROUPS as REMAINING
from .replication import GROUPS as FINAL
from .solver import (
    Once,
    compile_solver,
    informed,
    once_value,
    problem,
    search,
    verify,
    verify_once,
)
from .source import GROUPS

PANELS = {**PANELS_BY_ID, "E": GROUPS, "F": FINAL, "G": REMAINING}
POLICIES = (*METHODS, "stack", "selector", "once", "recent", "no_history")
CONDITIONS = ("file", "direct", "local")


def inputs(transfer, old, new, panel):
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    pos = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(old, "placements").items()
    }
    books = teaching_library(lib, labels, load(old, "lectures"))
    units = tuple(agendas(lib, labels))
    refs = [
        r
        for k in manifest(linked=True)
        for r in gather(old, lib, labels, pos, k, "streams")[0]
    ]
    prior, ref = frequencies(refs), fit(refs)

    @lru_cache(None)
    def weights(req):
        return estimate(req.module.course, req.cases, prior, ref)

    frame = []
    tasks = []
    for group in PANELS[panel]:
        for arm in ("direct_streams", "streams"):
            rows, flow = gather(new, lib, labels, pos, group, arm)
            sample = [t for r in rows for unit in units if (t := project(r, unit))]
            frame.append(
                dict(
                    group=group,
                    arm=arm,
                    **flow,
                    available=len({r.owner for r in rows}),
                    students=len({t.owner for t in sample}),
                    tasks=len(sample),
                    unique_cases=len(
                        {
                            (t.owner, t.request.module.course, i)
                            for t in sample
                            for i in t.request.cases
                        }
                    ),
                )
            )
            if arm == "streams":
                tasks.extend(sample)
    return frame, tasks, labels, books, weights


def evaluate(t, condition, p, policy, stack, once, restricted, kit):
    def plan(req, past, method):
        if req != t.request:
            raise RuntimeError("Different request")
        if method == "recent":
            return restricted(past).roots["adaptive"]
        if method == "no_history":
            return restricted(()).roots["adaptive"]
        if sorted(past) != sorted(t.old):
            raise RuntimeError("Different archive")
        if method == "once":
            return once
        if method == "stack":
            return stack.roots["defer"]
        if method == "selector":
            return (
                stack if stack.values["defer"] > policy.values["defer"] else policy
            ).roots["defer"]
        return policy.roots[method]

    if (
        not p.repair
        and max(once_value(p, i) for i in range(len(p.counts)))
        > policy.values["adaptive"]
    ):
        raise RuntimeError("One-revision value exceeds full adaptation")
    result = {}
    for name in POLICIES:
        teacher = Teacher(
            lambda r, v, k=name: plan(r, v, k), *kit, recent=name == "recent"
        )
        result[name] = replay(t, teacher, condition, *kit)
    return result


def hindsight(t, p):
    """With full evidence the oriented DAG must admit a perfect schedule."""
    failed = sum(1 << i for i, v in enumerate(t.marks) if not v)
    done = 0
    for j in informed(p, failed):
        if not p.valid(j, done, failed):
            raise ValueError("Impossible objective")
        done |= 1 << j
    return done.bit_count()


def summaries(rows):
    learners = defaultdict(Counter)
    for row in rows:
        learners[row["student"]].update(
            {k: v for k, v in row.items() if isinstance(v, int)}
        )
    for method in POLICIES:
        s = {
            "method": method,
            "students": len(learners),
            "tasks": len(rows),
            "cases": sum(r["cases"] for r in rows),
            "fully_visible": sum(r[method + "_packet"] == r["cases"] for r in rows),
            "zero_support": sum(r["zero_support"] for r in rows),
            "strict": sum(r["strict"] for r in rows),
            "fallback": sum(r["fallback"] for r in rows),
        }
        for metric in ("gsr", "pr"):
            main = "adaptive_" + metric
            k = method + "_" + metric
            stat = compare([q[main] - q[k] for q in learners.values()])
            total = sum(r[k] for r in rows)
            s[metric + "_count"] = total
            s[metric] = total / s["tasks" if metric == "gsr" else "cases"]
            s.update({metric + "_" + key: value for key, value in stat.items()})
            for key, value in compare([q[main] - q[k] for q in rows]).items():
                if key in ("won", "lost", "tied"):
                    s[metric + "_task_" + key] = value
        s["macro_pr"] = sum(r[method + "_pr"] / r["cases"] for r in rows) / len(rows)
        yield s


def audit(
    transfer, old, new, reports, *, panel="F", jobs=1, cache=None, study="repair"
):
    data = inputs(transfer, old, new, panel)
    run_audit(data, reports, jobs=jobs, cache=cache, study=study)


def run_audit(data, reports, *, jobs=1, cache=None, study="scope"):
    reports.mkdir(parents=True, exist_ok=True)
    frame, tasks, labels, books, weights = data
    spec = guide()
    out = defaultdict(list)
    out["frame"] = frame
    conditions = {
        "first": CONDITIONS,
        "repair": ("bridge", "narrow"),
        "scope": REPAIR,
    }[study]
    objectives = (True, False) if study == "first" else (True,)
    work = {}
    index = defaultdict(list)
    for t in tasks:
        counts, fallback = weights(t.request)
        for condition in conditions:
            for joint in objectives:
                for name, past in histories(t).items():
                    p = problem(
                        t.request, past, counts, condition, joint, waves=t.waves
                    )
                    work[p, "base" if name == "full" else "adaptive"] = None
                    if name == "full":
                        work[p, "stack"] = None
                        if p.repair:
                            work[p, "once"] = None
                        index[p].append((t, condition, fallback))
    examples = {}
    with TemporaryDirectory() as d:
        exe = compile_solver(d)

        def compute(args):
            return search(args[0], exe, cache, args[1])

        with ThreadPoolExecutor(jobs) as pool:
            answers = dict(zip(work, pool.map(compute, work), strict=True))

        @lru_cache(16)
        def limited(p):
            return verify(p, answers[p, "adaptive"], "adaptive")

        for p, mode in work:
            out["plans"].append(
                {
                    "key": p.digest(mode),
                    "mode": mode,
                    "objective": "gsr" if p.joint else "pr",
                }
            )
        for p, group in index.items():
            policy = verify(p, answers[p, "base"])
            stack = verify(p, answers[p, "stack"], "stack")
            if any(
                policy.values[k] != stack.values[k]
                for k in ("adaptive", "fixed", "myopic")
            ):
                raise RuntimeError("Inconsistent solver")
            if p.repair:
                v, once = verify_once(p, answers[p, "once"])
                if not policy.values["fixed"] <= v <= policy.values["adaptive"]:
                    raise ValueError("One-revision bound")
            else:
                once = Once(p)
            best = max(stack.values["defer"], policy.values["defer"])
            objective = "gsr" if p.joint else "pr"
            for t, condition, fallback in group:
                req = t.request
                g = req.module.course

                def restricted(past, q=req, c=condition, base=p, waves=t.waves):
                    return limited(
                        problem(q, past, base.counts, c, base.joint, waves=waves)
                    )

                logs = evaluate(
                    t,
                    condition,
                    p,
                    policy,
                    stack,
                    once,
                    restricted,
                    (books[g], labels[g], spec),
                )
                meta = {
                    "condition": condition,
                    "objective": objective,
                    "cohort": t.owner[0],
                    "student": f"{t.owner[0]}-{t.owner[1]}",
                    "agenda": req.module.name,
                }
                row = dict(
                    **meta,
                    plan=p.digest(),
                    fallback=int(fallback),
                    cases=len(t.marks),
                    errors=t.marks.count(0),
                    history_errors=sum(1 - v for _, v in t.old),
                    hindsight=hindsight(t, p),
                    zero_support=int(
                        any(w[v] == 0 for w, v in zip(p.counts, t.marks, strict=True))
                    ),
                    can_open_all=int(max(p.batches) == (1 << len(p.counts)) - 1),
                    strict=int(policy.values["adaptive"] > best),
                    selected="stack"
                    if stack.values["defer"] > policy.values["defer"]
                    else "defer",
                    expected_gap=(policy.values["adaptive"] - best) / policy.mass,
                )
                for name, log in logs.items():
                    hits = sum(x.met for x in log)
                    row[name + "_pr"] = hits
                    row[name + "_gsr"] = int(hits == len(log))
                    row[name + "_packet"] = len(log[0].opened)
                    if study == "scope" or condition in ("file", "bridge"):
                        for step, x in enumerate(log, 1):
                            out["turns"].append(
                                dict(
                                    **meta,
                                    method=name,
                                    turn=step,
                                    case=x.case,
                                    cue=x.solution.cue,
                                    opened=len(x.opened),
                                    kind=x.question.kind,
                                    sources=" ".join(map(str, x.sources)),
                                    required=" ".join(map(str, x.required)),
                                    worked=" ".join(map(str, x.already_worked)),
                                    met=int(x.met),
                                )
                            )
                out["tasks"].append(row)
                if condition in ("file", "bridge") and p.joint:
                    key = (
                        "gain"
                        if row["adaptive_gsr"] > row["selector_gsr"]
                        else "loss"
                        if row["adaptive_gsr"] < row["selector_gsr"]
                        else "both"
                        if row["adaptive_gsr"]
                        else "neither"
                    )
                    key += "_multi" if not row["can_open_all"] else "_broad"
                    if (
                        p.repair
                        and row["adaptive_gsr"]
                        and not any(
                            row[m + "_gsr"]
                            for m in ("defer", "stack", "once", "recent")
                        )
                    ):
                        key = "joint"
                    if key not in examples:
                        examples[key] = dict(
                            **meta,
                            prior=t.old,
                            selected=row["selected"],
                            cues={
                                j: labels[g][j - 1]["cue"]
                                for j in (*req.past, *req.cases)
                            },
                            reverse_priority=[req.cases[i] for i in stack.priority],
                            priority=[req.cases[i] for i in policy.priority],
                            marks=list(zip(req.cases, t.marks, strict=True)),
                            logs={
                                name: [asdict(s) for s in logs[name]]
                                for name in ("adaptive", "defer", "stack", "once")
                            },
                        )
    for condition in conditions:
        for joint in objectives:
            objective = "gsr" if joint else "pr"
            rows = [
                r
                for r in out["tasks"]
                if r["condition"] == condition and r["objective"] == objective
            ]
            for key in ("cohort", "agenda", "can_open_all", "zero_support"):
                groups = sorted({r[key] for r in rows})
                if key == "cohort":
                    groups = ["ALL", *groups]
                for value in groups:
                    sample = [r for r in rows if value == "ALL" or r[key] == value]
                    out["summary"].extend(
                        dict(
                            condition=condition,
                            objective=objective,
                            grouping=key,
                            scope=value,
                            **s,
                        )
                        for s in summaries(sample)
                    )
            for who in sorted({r["student"] for r in rows}):
                sample = [r for r in rows if r["student"] == who]
                out["paired"].append(
                    dict(
                        condition=condition,
                        objective=objective,
                        student=who,
                        tasks=len(sample),
                        cases=sum(r["cases"] for r in sample),
                        **{
                            k: sum(r[k] for r in sample)
                            for k in rows[0]
                            if k.endswith(("_pr", "_gsr"))
                        },
                    )
                )
    for name, rows in out.items():
        csv_file(reports / (name + ".csv"), rows)
    (reports / "examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "old", "new", "reports"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--panel", choices=tuple(PANELS), default="F")
    parser.add_argument(
        "--study", choices=("first", "repair", "scope"), default="repair"
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache", type=Path)
    audit(**vars(parser.parse_args()))
