"""Paired deployment first. Retrospective content bounds are computed afterward."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..curriculum.audit import csv_file
from ..derivation.audit import frequencies
from ..derivation.core import Graph
from ..derivation.session import stats
from ..derivation.source import manifest
from ..portfolio.source import load
from ..rounds.audit import compare, fit, gather
from ..seminar.audit import evaluate as reuse
from ..seminar.core import agendas, project
from ..seminar.solver import compile_solver
from ..seminar.solver import factory as old_factory
from ..seminar.source import PANELS, REPLICA
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from ..unitreview.materials import guide, teaching_library
from .core import HISTORY, Filter, Ledger, Tutor, options, paired_request, replay
from .solver import ceiling, compile_tools, factory
from .source import GROUPS


def alternatives(t, log):
    """Substitute an unprompted introduction for one successful question.
    Keep the order and every observed grade. Can a later application still be issued?
    """
    g = Graph(t.request, t.old)
    trials = []
    for i, row in enumerate(log):
        if not row.result.mark or row.result.move.kind == "introduce":
            continue
        state = Ledger()
        for k, x in enumerate(log):
            j = g.ids.index(x.result.move.case)
            if k == i:
                src = 0
            elif x.follows is not None and x.follows == row.result.move.case:
                other = sorted({s for s, _, _ in options(g, state, j) if s})
                trials.append(
                    {
                        "change_step": i + 1,
                        "application_step": k + 1,
                        "other_link": bool(other),
                    }
                )
                break
            else:
                src = (
                    0
                    if x.result.move.kind == "introduce"
                    else (g.ids.index(x.follows) + 1 if x.follows else HISTORY)
                )
            state = state.advance(j, src, x.result.mark)
    return trials


def measure(t, teacher, book, tags, spec, loose=False):
    log = replay(t, teacher, book, tags, spec, loose=loose)
    row = stats([x.result for x in log])
    row["resumed"] = sum(
        x.follows is not None and x.follows != log[i - 1].result.move.case
        for i, x in enumerate(log)
    )
    row["contrasts"] = sum(x.result.move.kind == "contrast" for x in log)
    row["paired_checks"] = sum(x.result.move.kind == "compare" for x in log)
    row["paired_transfers"] = sum(
        x.result.mark
        for x in log
        if x.result.move.kind == "apply"
        and len(set(x.result.move.premises) & set(t.request.cases)) == 2
    )
    if row["repaired"] != t.marks.count(0):
        raise RuntimeError("Incomplete repairs")
    return row, log


def evaluate(t, model, base, book, tags, spec, scripted, course):
    for rule in ("grounded", "unprompted", "synthesis"):
        loose = rule == "unprompted"
        current = (
            replace(t, request=paired_request(t.request, course))
            if rule == "synthesis"
            else t
        )
        policy = model(current.request, t.old, loose)
        results = {}
        for name in (
            "adaptive",
            "myopic",
            "defer",
            "recent",
            "priority",
            "filter",
            "scripted_adaptive",
            "scripted_defer",
        ):
            if loose and name not in ("adaptive", "myopic", "defer"):
                continue
            if rule == "synthesis" and name == "recent":
                continue
            method = "adaptive" if name == "recent" else name.removeprefix("scripted_")
            teacher = (Filter if name in ("priority", "filter") else Tutor)(
                scripted if name.startswith("scripted_") else model,
                method,
                tags,
                spec,
                recent=name == "recent",
                loose=loose,
            )
            results[name] = measure(current, teacher, book, tags, spec, loose)
        yield rule, results, policy.values, policy.mass, policy.fallback
    old, _metrics = reuse(t, base, book, tags, spec)
    p = base(t.request, t.old)
    yield (
        "reuse",
        {k: old[k] for k in ("adaptive", "myopic", "defer")},
        p.solution.values,
        p.solution.mass,
        p.fallback,
    )


def audit(transfer, old, new, reports, *, panel="C", cache=None):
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
    groups = {"A": PANELS, "B": REPLICA, "C": GROUPS}[panel]
    out = defaultdict(list)
    users = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    menus = defaultdict(list)
    forks = defaultdict(set)
    uses = defaultdict(set)
    examples = {}
    with TemporaryDirectory() as d:
        exe, limit = compile_tools(d)
        model = factory(exe, prior, ref, cache)
        scripted = factory(exe, prior, ref, cache, scripted=True)
        base = old_factory(compile_solver(d), prior, ref, mode="all")
        for k in groups:
            for arm in ("direct_streams", "streams"):
                rows, flow = gather(new, lib, labels, pos, k, arm)
                tasks = [t for r in rows for unit in units if (t := project(r, unit))]
                out["frame"].append(
                    dict(
                        cohort=k,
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
                    name = t.request.module.name
                    g = t.request.module.course
                    for rule, result, values, mass, fallback in evaluate(
                        t, model, base, books[g], labels[g], spec, scripted, lib[g].name
                    ):
                        info = Counter(
                            expected=(values["adaptive"] - values["defer"]) / mass,
                            strict=int(values["adaptive"] > values["defer"]),
                            fallback=int(fallback),
                        )
                        if rule == "synthesis":
                            delta = (
                                result["adaptive"][0]["supported"]
                                - result["defer"][0]["supported"]
                            )
                            key = "/".join(
                                (
                                    k,
                                    name,
                                    "synthesis",
                                    "win"
                                    if delta > 0
                                    else "loss"
                                    if delta < 0
                                    else "tie",
                                )
                            )
                            if key not in examples:
                                examples[key] = {
                                    "past": t.old,
                                    "cases": t.request.cases,
                                    **{
                                        m: [asdict(x) for x in result[m][1]]
                                        for m in ("adaptive", "defer", "scripted_defer")
                                    },
                                }
                        if rule == "grounded":
                            a, first = result["adaptive"]
                            b, second = result["defer"]
                            for actor in ("adaptive", "defer", "filter"):
                                prefix = ()
                                old_marks = tuple(sorted(t.old))
                                seq = result[actor][1]
                                for i, x in enumerate(seq):
                                    target = x.result.move.case
                                    if x.follows:
                                        uses[actor, t.request, old_marks, target].add(
                                            x.follows
                                        )
                                    if i + 1 < len(seq):
                                        nxt = seq[i + 1]
                                        forks[
                                            actor, t.request, old_marks, prefix, target
                                        ].add(
                                            (
                                                x.result.mark,
                                                nxt.result.move.case,
                                                nxt.follows,
                                                nxt.result.move.kind,
                                            )
                                        )
                                    prefix += ((target, x.result.mark),)
                            changes = alternatives(t, first)
                            blocked = [v for v in changes if not v["other_link"]]
                            info.update(
                                tested=len(changes),
                                blocked=len(blocked),
                                affected=int(bool(blocked)),
                            )
                            delta = a["supported"] - b["supported"]
                            cat = "win" if delta > 0 else "loss" if delta < 0 else "tie"
                            key = f"{k}/{name}/{cat}"
                            if key not in examples or (
                                blocked and not examples[key]["blocked"]
                            ):
                                examples[key] = {
                                    "past": t.old,
                                    "cases": t.request.cases,
                                    "blocked": blocked,
                                    "adaptive": [asdict(x) for x in first],
                                    "defer": [asdict(x) for x in second],
                                }
                            for group in (k, "all"):
                                menus[group, t.request, tuple(sorted(t.old))].append(
                                    (t.marks, a["supported"], b["supported"])
                                )
                        for group, topic in ((k, "all"), ("all", "all"), ("all", name)):
                            key = group, topic, rule
                            totals[key, "fit"].update(info)
                            for method, (score, _) in result.items():
                                users[key][t.owner][method] += score["supported"]
                                totals[key, method].update(score)
            print(panel, k, len(tasks), flush=True)
        for key, people in users.items():
            group, name, rule = key
            head = {
                "cohort": group,
                "module": name,
                "rule": rule,
                "students": len(people),
            }
            out["coverage"].append(
                {
                    **head,
                    "episodes": totals[key, "adaptive"]["tasks"],
                    **totals[key, "fit"],
                }
            )
            for method in next(iter(people.values())):
                out["scores"].append({**head, "method": method, **totals[key, method]})
                if method == "adaptive":
                    continue
                diff = [r["adaptive"] - r[method] for r in people.values()]
                out["paired"].append(
                    {
                        **head,
                        "control": method,
                        "adaptive": totals[key, "adaptive"]["supported"],
                        "baseline": totals[key, method]["supported"],
                        **compare(diff),
                    }
                )
        # Distinct prefixes with real observations of BOTH possible outcomes.
        for actor in ("adaptive", "defer", "filter"):
            both = [
                v
                for (method, *rest), v in forks.items()
                if method == actor and len({a for a, *_ in v}) == 2
            ]
            if any(len(v) != 2 for v in both):
                raise ValueError("Unexpected nondeterminism")
            primaries = [v for (method, *rest), v in uses.items() if method == actor]
            out["observed_branches"].append(
                {
                    "method": actor,
                    "two_sided": len(both),
                    "change_case": sum(len({b for a, b, c, d in v}) == 2 for v in both),
                    "same_case_change_action": sum(
                        len({b for a, b, c, d in v}) == 1
                        and len({(c, d) for a, b, c, d in v}) == 2
                        for v in both
                    ),
                    "linked_targets": len(primaries),
                    "multiple_origins": sum(len(v) > 1 for v in primaries),
                }
            )
        # Never pass the held-out distribution into either deployed policy.
        for (group, req, past), rows in menus.items():
            papers = [x[0] for x in rows]
            cap = ceiling(limit, Graph(req, past), papers)
            out["bounds"].append(
                {
                    "cohort": group,
                    "module": req.module.name,
                    "cases": " ".join(map(str, req.cases)),
                    "past": " ".join(f"{i}={y}" for i, y in past),
                    "tasks": len(rows),
                    "patterns": len(set(papers)),
                    "adaptive": sum(r[1] for r in rows),
                    "defer": sum(r[2] for r in rows),
                    "fixed_origin_upper": cap,
                }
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
    parser.add_argument("--panel", choices="ABC", default="C")
    audit(**vars(parser.parse_args()))
