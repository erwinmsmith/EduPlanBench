"""Offline personal replay, reference archive, history tests and exposure controls."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from ..curriculum.audit import csv_file
from ..longitudinal.core import timeline
from ..offering.source import waves
from ..portfolio.source import load
from ..transfer.integrated import integrate
from .archive import bounds, crossed, summary
from .core import Teacher, generate, play, restrict
from .exposure import summarize
from .orders import Policies
from .source import manifest


def gather(folder, library, slots, name, arm):
    rows = []
    owners = {}
    data = load(folder, name)
    tracks = data[arm]
    for t in tracks:
        g = t["graph"]
        if g not in slots:
            continue
        book = library[g]
        returns = waves(t["work"])
        for e in generate(g, book, timeline(book, slots[g], t["work"])):
            n = len(e.history)
            e = replace(
                e,
                gaps=tuple(
                    returns[n]["start"] - v["end"] for v in reversed(returns[:n])
                ),
            )
            rows.append(e)
            owners[id(e)] = t["row"]
    return (
        rows,
        owners,
        {
            "sampled": data["stats"]["sampled"],
            "with_answers": data["stats"]["with_answers"],
            "submissions": data["stats"]["submissions"],
            "tracks": len(tracks),
            "contributors": len(set(owners.values())),
            "topics": len({(e.menu.course, e.menu.topic) for e in rows}),
            "episodes": len(rows),
        },
    )


def personal(library, rows, owners, policies):
    stats = Counter(
        tasks=len(rows),
        known=0,
        chronological=0,
        fixed=0,
        adaptive=0,
        rescan=0,
        won=0,
        lost=0,
    )
    by_student = defaultdict(int)
    for e in rows:
        book = library[e.menu.course]
        stats["known"] += int(e.bank in policies.rows)
        cost = {}
        for name in ("chronological", "fixed", "adaptive", "rescan"):
            result = play(book, e, Teacher(book, policies.choose(name)))
            if not result.passed:
                raise RuntimeError("Invalid tutorial")
            cost[name] = len(result.opened)
            stats[name] += cost[name]
        if cost["rescan"] != cost["adaptive"]:
            raise RuntimeError("Rescan mismatch")
        gap = cost["fixed"] - cost["adaptive"]
        stats.update(won=int(gap > 0), lost=int(gap < 0))
        by_student[owners[id(e)]] += gap
    stats.update(
        learners=len(by_student),
        student_win=sum(v > 0 for v in by_student.values()),
        student_loss=sum(v < 0 for v in by_student.values()),
    )
    return stats


def audit(transfer, folder, out):
    out.mkdir(exist_ok=True, parents=True)
    catalog = load(transfer, "catalog")
    library, _ = integrate(catalog)
    slots = {k: dict(v) for k, v in load(folder, "slots").items()}
    names = list(manifest())
    source = names[:-2]
    reports = defaultdict(list)
    cases = {}
    for arm in ("direct_streams", "streams"):
        panel = "direct" if arm == "direct_streams" else "extended"
        cohorts = {k: gather(folder, library, slots, k, arm) for k in names}
        for k in names:
            test, owners, counts = cohorts[k]
            head = {"panel": panel, "cohort": k}
            train = [r for j in source if j != k for r in cohorts[j][0]]
            policies = Policies(train)
            reports["coverage"].append({**head, **counts})
            branch = [e for e in test if e.branching]
            for group, rows in (
                ("all", test),
                ("branch", branch),
                ("delayed", [e for e in branch if e.delayed]),
            ):
                reports["policies"].append(
                    {
                        **head,
                        "scope": group,
                        **personal(library, rows, owners, policies),
                    }
                )
                stats, curve = summary(rows)
                reports["memory"].append({**head, "scope": group, **stats})
                reports["curves"].extend(
                    {
                        **head,
                        "scope": group,
                        "previous": n,
                        "valid": v,
                        "total": len(rows),
                    }
                    for n, v in enumerate(curve)
                )
            control, examples = crossed(library, test, train, policies)
            reports["archive"].append({**head, **control})
            cases[panel + "_" + k] = examples
        for level in ("chapter", "operation"):
            narrower = {}
            for k in names:
                entries, owners, _ = cohorts[k]
                sub = []
                handles = {}
                for e in entries:
                    a = restrict(library[e.menu.course], e, level)
                    if a:
                        sub.append(a)
                        handles[id(a)] = owners[id(e)]
                narrower[k] = (sub, handles)
            for k in names:
                sub, handles = narrower[k]
                previous = [e for j in source if j != k for e in narrower[j][0]]
                policy = Policies(previous)
                control, examples = crossed(library, sub, previous, policy)
                reports["alignment"].append(
                    dict(panel=panel, cohort=k, level=level, **control)
                )
                reports["aligned_replay"].append(
                    dict(
                        panel=panel,
                        cohort=k,
                        level=level,
                        **personal(library, sub, handles, policy),
                    )
                )
                cases[panel + "_" + k + "_" + level] = examples
        for label, splits in (
            ("exploratory", source),
            ("spring", ["spring"]),
            ("autumn", ["autumn"]),
            ("all", names),
        ):
            rows = [r for k in splits for r in cohorts[k][0]]
            for view in ("menu", "topic", "course"):
                reports["bounds"].append(
                    dict(panel=panel, sample=label, view=view, **bounds(rows, view))
                )
            for mode, stats in summarize(folder, catalog, splits, arm).items():
                reports["exposure"].append(
                    dict(panel=panel, sample=label, view=mode, **stats)
                )
    for name, rows in reports.items():
        csv_file(out / (name + ".csv"), rows)
    (out / "examples.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("transfer", "folder", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    audit(args.transfer, args.folder, args.out)
