"""Design proof and chronological student replay. No generated outcomes."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..rounds.audit import compare, gather
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from ..unitreview.materials import guide, teaching_library
from .casebook import certify, library
from .core import Graph, modules, task
from .linked import joined, trial
from .plan import Planner
from .session import Teacher, replay, stats
from .source import EXTRA, NEW, earlier, manifest


def frequencies(records):
    counts = defaultdict(Counter)
    for r in records:
        for i, y in r.marks().items():
            counts[r.course, i + 1][y] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def personal(head, tasks, prior, counts, book, tags, spec, reports, examples):
    methods = (
        "catalog",
        "fixed",
        "defer",
        "greedy",
        "myopic",
        "two",
        "adaptive",
        "recent",
    )
    for variant, mode, eligible, attempts in (
        ("personal", "thread", tasks, False),
        ("all_prior_links", "all", tasks, False),
        ("any_followup", "thread", tasks, True),
        ("archive_plan", "thread", library(tasks), False),
    ):

        @lru_cache(None)
        def model(req, old, mode=mode, variant=variant, attempts=attempts):
            graph = Graph(req, old, mode)
            if variant == "archive_plan":
                return Planner(graph, papers=[t.marks for t in library(prior)])
            return Planner(
                graph,
                counts=[counts[req.module.course, i] for i in req.cases],
                attempts=attempts,
            )

        totals = defaultdict(Counter)
        people = defaultdict(Counter)
        for t in eligible:
            outcomes = {}
            g = t.request.module.course

            def play(method, g=g, t=t, mode=mode):
                teacher = Teacher(
                    tags[g],
                    spec,
                    model,
                    "adaptive" if method == "recent" else method,
                    last_only=method == "recent",
                )
                return replay(t, teacher, book[g], tags[g], spec, mode)

            for name in methods:
                log = play(name)
                row = stats(log)
                row["score"] = (
                    row["items"] - row["introductions"]
                    if attempts
                    else row["supported"]
                )
                if row["repaired"] != t.marks.count(0):
                    raise ValueError("Missed correction")
                totals[name].update(row)
                people[t.owner][name] += row["score"]
                outcomes[name] = (row["score"], log)
            if variant == "personal":
                for base in ("defer", "myopic", "recent"):
                    score, log = outcomes["adaptive"]
                    other, trace = outcomes[base]
                    if other == score:
                        continue
                    key = "/".join(
                        (*head.values(), base, "win" if score > other else "loss")
                    )
                    if key not in examples:
                        examples[key] = {
                            "old": t.old,
                            "cases": t.request.cases,
                            "marks": t.marks,
                            "waves": t.waves,
                            "adaptive": [asdict(x) for x in log],
                            "baseline": [asdict(x) for x in trace],
                        }
        for name, row in totals.items():
            reports["policies"].append(
                {**head, "variant": variant, "policy": name, **row}
            )
        for owner, row in people.items():
            key = (head["panel"], head["cohort"], variant, owner)
            reports["_people"][key].update(row)
        model.cache_clear()


def audit(transfer, folder, out, *, linked=False):
    out.mkdir(exist_ok=True, parents=True)
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    books = teaching_library(lib, labels, load(folder, "lectures"))
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(folder, "placements").items()
    }
    spec = guide()
    reports = defaultdict(list)
    reports["_people"] = defaultdict(Counter)
    examples = {}
    names = manifest(linked=linked)
    cohorts = EXTRA if linked else NEW
    for arm, label in (("streams", "extended"), ("direct_streams", "direct")):
        rows = {k: gather(folder, lib, labels, positions, k, arm) for k in names}
        reference = [r for k in earlier() for r in rows[k][0]]
        counts = frequencies(reference)
        for k in cohorts:
            records, stats0 = rows[k]
            reports["samples"].append(
                dict(panel=label, cohort=k, **stats0, courses=len(records))
            )
        units = tuple(modules(lib, labels))
        for m in joined(units) if linked else units:
            prior = [v for r in reference if (v := task(r, m))]
            if prior:
                certify({"panel": label, "module": m.name}, prior, reports, examples)
            if linked:
                replication = [
                    v for k in cohorts for r in rows[k][0] if (v := task(r, m))
                ]
                if replication:
                    certify(
                        {"panel": label + "_replication", "module": m.name},
                        replication,
                        reports,
                        examples,
                    )
            for k in cohorts:
                head = {"panel": label, "cohort": k, "module": m.name}
                tasks = [v for r in rows[k][0] if (v := task(r, m))]
                reports["coverage"].append(
                    dict(
                        **head,
                        tasks=len(tasks),
                        complete=len(library(tasks)),
                        items=sum(len(t.marks) for t in tasks),
                        errors=sum(t.marks.count(0) for t in tasks),
                    )
                )
                if tasks and linked:
                    trial(head, tasks, prior, books, labels, spec, reports, examples)
                elif tasks:
                    personal(
                        head,
                        tasks,
                        prior,
                        counts,
                        books,
                        labels,
                        spec,
                        reports,
                        examples,
                    )
    people = reports.pop("_people")
    panels = defaultdict(list)
    for (label, k, v, owner), scores in people.items():
        panels[label, k, v].append(scores)
    for (label, k, v), students in sorted(panels.items()):
        for baseline in students[0]:
            if baseline == "adaptive":
                continue
            diffs = [y["adaptive"] - y[baseline] for y in students]
            reports["paired"].append(
                dict(
                    panel=label,
                    cohort=k,
                    variant=v,
                    baseline=baseline,
                    learners=len(students),
                    adaptive=sum(y["adaptive"] for y in students),
                    control=sum(y[baseline] for y in students),
                    **compare(diffs),
                )
            )
    for name, table in reports.items():
        csv_file(out / (name + ".csv"), table)
    (out / "examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "folder", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--linked", action="store_true")
    args = parser.parse_args()
    audit(args.transfer, args.folder, args.out, linked=args.linked)
