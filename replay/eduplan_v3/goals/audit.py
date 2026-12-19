"""Paired evaluation for the submitted-work consultation. No online model calls."""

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
from ..handoff.source import GROUPS as THIRD
from ..portfolio.source import load
from ..rounds.audit import compare, fit, gather
from ..seminar.core import agendas, project
from ..seminar.solver import estimate
from ..seminar.source import PANELS, REPLICA
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from ..unitreview.materials import guide, teaching_library
from .core import Advisor, cost, curriculum, replay
from .pairs import matched
from .solver import METHODS, compile_solver, hindsight, problem, search, verify
from .source import GROUPS

PANELS_BY_ID = {"A": PANELS, "B": REPLICA, "C": THIRD, "D": GROUPS}
CONTROLS = ("recent", "no_history")


def histories(t):
    return {
        "full": t.old,
        "recent": tuple(
            (i + 1, y) for i, y in t.history[-1].marks if i + 1 in t.request.past
        ),
        "no_history": (),
    }


def inspect(t, mode, policy, make, book, tags, spec):
    """All teachers have full notes at delivery. Controls restrict planning only."""
    logs = {}
    for method in (*METHODS, *CONTROLS):

        def plan(req, past, method=method):
            if method in CONTROLS:
                return make(req, past if method == "recent" else ()).roots["adaptive"]
            if req != t.request or sorted(past) != sorted(t.old):
                raise ValueError("Policy does not match the received history")
            return policy.roots[method]

        teacher = Advisor(plan, book, tags, spec, recent=method == "recent")
        logs[method] = replay(t, teacher, mode, book, tags, spec)
    return logs


def measures(t, p, policy, logs):
    failed = sum(1 << j for j, y in enumerate(t.marks) if not y)
    active = tuple(m for m, h in p.goals if h or m & failed)
    n = len(t.marks)
    info = {
        "cases": n,
        "goals": len(p.goals),
        "needs": len(active),
        "errors": t.marks.count(0),
        "history_needs": sum(h for _, h in p.goals),
        "zero_support": int(
            any(pair[y] == 0 for pair, y in zip(p.counts, t.marks, strict=True))
        ),
        "strict": int(policy.values["adaptive"] > policy.values["defer"]),
        "expected": (policy.values["adaptive"] - policy.values["defer"]) / policy.mass,
    }
    lower = hindsight(n, active)
    times = {name: cost(log) for name, log in logs.items()}
    if min(times.values()) < lower:
        raise RuntimeError("Hindsight violated")
    routes = Counter(
        lesson.route for step in logs["adaptive"] for lesson in step.delivered
    )
    for k in ("consolidate", "contrast", "revisit", "rebuild"):
        info[k] = routes[k]
    for name, log in logs.items():
        # Descriptive check. Count each mistaken current item only once, even
        # if it bears on more than one instructional relationship.
        first = {}
        delayed = Counter()
        needs = Counter()
        for turn, step in enumerate(log, 1):
            for lesson in step.delivered:
                wrong = {x[0] for x in lesson.corrections}
                if wrong:
                    past = bool(wrong.intersection(lesson.prior))
                    now = bool(wrong.intersection(lesson.current))
                    kind = (
                        "mixed"
                        if past and now
                        else "prior_only"
                        if past
                        else "current_only"
                    )
                    delayed[kind] += turn
                    needs[kind] += 1
                for i, *_ in lesson.corrections:
                    if i in t.request.cases:
                        first.setdefault(i, turn)
        if len(first) != t.marks.count(0):
            raise RuntimeError("Missing current correction")
        info["first_" + name] = sum(first.values())
        if sum(delayed.values()) != times[name]:
            raise RuntimeError("Timing partition failed")
        for kind in ("mixed", "prior_only", "current_only"):
            info[kind] = needs[kind]
            info[kind + "_" + name] = delayed[kind]
        delivered = [x for step in log for x in step.delivered]
        if Counter(x.route for x in delivered) != routes or sum(
            bool(x.corrections) for x in delivered
        ) != len(active):
            raise RuntimeError("Changed assignment")
        if {i for x in delivered for i, *_ in x.corrections} != {
            j
            for j, y in (*t.old, *zip(t.request.cases, t.marks, strict=True))
            if not y and any(j in (*g.current, *g.prior) for g in curriculum(t.request))
        }:
            raise RuntimeError("Unaddressed error")
    return dict(**info, **times, hindsight=lower)


def summary(rows):
    totals = Counter()
    learners = defaultdict(Counter)
    for r in rows:
        x = Counter({k: v for k, v in r.items() if isinstance(v, (float, int))})
        totals.update(x)
        learners[r["student"]].update(x)
    for method in (*METHODS[1:], *CONTROLS, "hindsight"):
        yield dict(
            method=method,
            tasks=len(rows),
            students=len(learners),
            with_need=sum(bool(r["needs"]) for r in rows),
            **{
                k: totals[k]
                for k in (
                    "cases",
                    "goals",
                    "needs",
                    "history_needs",
                    "errors",
                    "zero_support",
                    "strict",
                    "expected",
                    "fallback",
                    "consolidate",
                    "revisit",
                    "contrast",
                    "rebuild",
                )
            },
            wait=totals[method],
            adaptive=totals["adaptive"],
            **compare([v[method] - v["adaptive"] for v in learners.values()]),
            **{
                "task_" + k: v
                for k, v in compare([r[method] - r["adaptive"] for r in rows]).items()
                if k in ("won", "tied", "lost")
            },
        )


def audit(transfer, old, panels, reports, *, cache=None, jobs=1):
    reports.mkdir(parents=True, exist_ok=True)
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    pos = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(old, "placements").items()
    }
    books = teaching_library(lib, labels, load(old, "lectures"))
    spec = guide()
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

    out = defaultdict(list)
    indexed = []
    work = {}
    by_name = {}
    for panel, folder in panels.items():
        for group in PANELS_BY_ID[panel]:
            for arm in ("direct_streams", "streams"):
                rows, flow = gather(folder, lib, labels, pos, group, arm)
                tasks = [t for r in rows for unit in units if (t := project(r, unit))]
                out["frame"].append(
                    dict(
                        panel=panel,
                        group=group,
                        arm=arm,
                        **flow,
                        registered_with_work=len({r.owner for r in rows}),
                        students=len({t.owner for t in tasks}),
                        tasks=len(tasks),
                        unique_cases=len(
                            {
                                (t.owner, t.request.module.course, i)
                                for t in tasks
                                for i in t.request.cases
                            }
                        ),
                    )
                )
                if arm == "direct_streams":
                    continue
                for t in tasks:
                    for mode in ("direct", "single"):
                        indexed.append((panel, group, mode, t))
                        for name, past in histories(t).items():
                            p = problem(t.request, past, weights(t.request)[0], mode)
                            # Separate keys so earlier panels never need later data for replay.
                            work[p, name != "full"] = None
    with TemporaryDirectory() as d:
        exe = compile_solver(d)

        def compute(pair):
            return search(pair[0], exe, cache, pair[1])

        with ThreadPoolExecutor(jobs) as pool:
            answers = dict(zip(work, pool.map(compute, work), strict=True))

        @lru_cache(maxsize=12)
        def solution(p, partial):
            return verify(p, answers[p, partial], partial)

        for p, partial in work:
            out["plans"].append(
                {"key": p.digest(partial), "partial": partial, "cases": len(p.counts)}
            )
        forks = defaultdict(lambda: defaultdict(set))
        examples = {}
        for_pairs = []
        for panel, group, mode, t in sorted(
            indexed,
            key=lambda x: (
                x[2],
                x[3].request.module.name,
                x[3].request.cases,
                sorted(x[3].old),
            ),
        ):
            req = t.request
            g = req.module.course
            counts, fallback = weights(req)

            def make(request, past, counts=counts, mode=mode):
                return solution(problem(request, past, counts, mode), True)

            p = problem(req, t.old, counts, mode)
            policy = solution(p, False)
            logs = inspect(t, mode, policy, make, books[g], labels[g], spec)
            stats = measures(t, p, policy, logs)
            who = f"{group}-{t.owner[1]}"
            data = {
                "panel": panel,
                "group": group,
                "mode": mode,
                "student": who,
                "agenda": req.module.name,
            }
            delta = stats["defer"] - stats["adaptive"]
            out["tasks"].append(
                dict(**data, plan=p.digest(), fallback=int(fallback), **stats)
            )
            by_name[req.module.name] = None
            for method, log in logs.items():
                total = 0
                prefix = []
                for step, x in enumerate(log, 1):
                    total += sum(bool(a.corrections) for a in x.delivered)
                    out["turns"].append(
                        dict(
                            **data,
                            method=method,
                            turn=step,
                            case=x.case,
                            disclosed=len(x.revealed),
                            errors=sum(1 - y for _, y in x.revealed),
                            delivered=len(x.delivered),
                            addressed=total,
                            remaining=stats["needs"] - total,
                        )
                    )
                    if method in METHODS and x.revealed and step < len(log):
                        key = (req, tuple(sorted(t.old)), tuple(prefix), x.case)
                        forks[panel, mode, method][key].add(
                            (x.revealed, log[step].case)
                        )
                    prefix.append((x.case, x.revealed))
            if mode == "direct" and panel == "D":
                for_pairs.append(
                    (t, {k: logs[k] for k in ("adaptive", "defer", "fixed")})
                )
                key = "faster" if delta > 0 else "slower" if delta < 0 else "tie"
                if (
                    key not in examples
                    and stats["needs"]
                    and any(x.revealed for x in logs["adaptive"])
                ):
                    examples[key] = dict(
                        **data,
                        old=t.old,
                        priority=[req.cases[j] for j in policy.priority],
                        **stats,
                        logs={
                            m: [asdict(x) for x in logs[m]]
                            for m in ("adaptive", "defer")
                        },
                    )
    if for_pairs:
        out["matched"], pairs = matched(for_pairs, labels)
        (reports / "branches.json").write_text(
            json.dumps(pairs, ensure_ascii=False, indent=2) + "\n"
        )
    for (panel, mode, method), table in sorted(forks.items()):
        eligible = [s for s in table.values() if len({f for f, _ in s}) > 1]
        out["forks"].append(
            {
                "panel": panel,
                "mode": mode,
                "method": method,
                "comparable": len(eligible),
                "changed": sum(len({j for _, j in s}) > 1 for s in eligible),
            }
        )
    for panel in panels:
        for mode in ("direct", "single"):
            rows = [
                r for r in out["tasks"] if r["panel"] == panel and r["mode"] == mode
            ]
            for kind, keys in (
                ("group", ("ALL", *PANELS_BY_ID[panel])),
                ("agenda", tuple(by_name)),
            ):
                for k in keys:
                    sample = [r for r in rows if k == "ALL" or r[kind] == k]
                    if sample:
                        out[kind].extend(
                            dict(panel=panel, mode=mode, scope=k, **s)
                            for s in summary(sample)
                        )
            for who in sorted({r["student"] for r in rows}):
                sample = [r for r in rows if r["student"] == who]
                out["paired"].append(
                    dict(
                        panel=panel,
                        mode=mode,
                        student=who,
                        tasks=len(sample),
                        **{
                            k: sum(r[k] for r in sample)
                            for k in ("needs", *METHODS, *CONTROLS, "hindsight")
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
    for name in ("transfer", "old", "reports"):
        parser.add_argument(name, type=Path)
    for letter in PANELS_BY_ID:
        parser.add_argument("--" + letter, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = vars(parser.parse_args())
    panels = {k: v for k in PANELS_BY_ID if (v := args.pop(k))}
    if not panels:
        parser.error("Supply one or more of --A, --B, --C, --D")
    audit(**args, panels=panels)
