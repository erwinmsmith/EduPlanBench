"""Full pilot coverage, one-learner replay and a separate archive exercise."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..conference.archive import bounds, crossed, summary
from ..conference.audit import personal
from ..conference.core import Teacher, generate, restrict
from ..conference.exposure import between, estimate
from ..conference.orders import Policies
from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..transfer.integrated import integrate
from .core import PANELS, TOPIC, record, references, requests, rubric, split
from .materials import explain, guide, teaching_library
from .source import manifest, previous
from .teaching import course_replay, direction_ceiling, impact


def gather(folder, library, positions, labels, k, arm):
    rows = []
    data = load(folder, k)
    plays = load(folder, k + "_playback")[arm]
    lessons = load(folder, k + "_lessons")[arm]
    stats = Counter(
        {
            field: data["stats"][field]
            for field in ("sampled", "with_answers", "submissions")
        }
    )
    for t, events, spans in zip(data[arm], plays, lessons, strict=True):
        g = t["graph"]
        if g not in library:
            continue
        b = library[g]
        rec = record(k, t, b, positions.get(g, {}), events, spans)
        unique = sum(len(v["marks"]) for v in t["work"])
        stats.update(before=unique, after=len(rec.marks()))
        for e in generate(g, b, rec.stream):
            a = restrict(b, e, "operation")
            if a:
                stats.update(original=1, original_branch=int(a.branching))
        if g in labels:
            stats.update(
                tracks=1, reviewed_marks=len(labels[g].keys() & rec.marks().keys())
            )
            if b.name == "数据结构(上)":
                stats.update(upper_before=unique, upper_after=len(rec.marks()))
            rows.append(rec)
    return rows, stats


def transitions(rec, book, labels, narrow, specific=None):
    groups = [split(b.marks, labels, narrow) for b in rec.stream]
    for u, group in enumerate(groups):
        for name, marks in group.items():
            for i, y in marks:
                if y:
                    continue
                for v in range(u + 1, len(groups)):
                    tests = [
                        (j, h)
                        for j, h in groups[v].get(name, ())
                        if book.rank[i] <= book.rank[j]
                    ]
                    if not tests:
                        continue
                    observed = between(
                        rec.events,
                        book,
                        i,
                        {TOPIC},
                        rec.intervals[u][1],
                        rec.intervals[v][0],
                    )
                    if specific is not None:
                        observed = any(
                            vid in specific.media[i][TOPIC]
                            and rec.intervals[u][1] < a < b < rec.intervals[v][0]
                            for vid, a, b in rec.lessons
                        )
                    key = rec.course, i, tuple(j for j, h in tests)
                    yield (
                        key,
                        rec.stream[: u + 1],
                        observed,
                        sum(h for j, h in tests) / len(tests),
                    )
                    break


def assess(library, labels, targets, train, head, results, examples, traces):
    tasks = defaultdict(list)
    owners = {}
    for row in targets:
        for panel, e in requests(library[row.course], labels[row.course], row):
            tasks[panel].append(e)
            owners[id(e)] = row.owner
    for panel in PANELS:
        rows = tasks[panel]
        meta = dict(**head, task=panel)
        bank = list(references(rows, train))
        p = Policies(bank)
        archive, trace = crossed(library, rows, bank, p)
        results["archive"].append(dict(**meta, **archive))
        examples["_".join(meta.values())] = trace
        if panel in ("rolling", "rolling_pair", "cumulative", "chapter_pair"):
            results["instruction"].append(
                dict(**meta, **impact(library, rows, p, archive["skip"]))
            )
        if panel == "rolling":
            grouped = defaultdict(list)
            for e in rows:
                grouped[owners[id(e)], e.menu.course].append(e)
            spec = guide()
            online = Counter()
            for t in targets:
                planned = grouped[t.owner, t.course]
                book = library[t.course]
                reports = [
                    course_replay(book, t, planned, Teacher(book, p.choose(kind)))
                    for kind in ("fixed", "adaptive")
                ]
                for e, fixed, adaptive in zip(planned, *reports, strict=True):
                    online.update(
                        fixed=len(fixed.opened), adaptive=len(adaptive.opened)
                    )
                    actions = explain(adaptive.links, t.course, labels[t.course], spec)
                    if len(actions) != len(e.old):
                        raise ValueError("Missing activities")
                    if fixed.opened != adaptive.opened:
                        traces.append(
                            {
                                **meta,
                                "course": book.name,
                                "current": e.menu.cases,
                                "prior": e.old,
                                "fixed": fixed.opened,
                                "adaptive": adaptive.opened,
                                "activities": [
                                    [asdict(v) for v in pair] for pair in actions
                                ],
                            }
                        )
        for scope in ("all", "branch", "delayed"):
            sub = [
                e
                for e in rows
                if scope == "all" or (e.branching and (scope == "branch" or e.delayed))
            ]
            mark = dict(**meta, scope=scope)
            stats = personal(library, sub, owners, p)
            if (
                panel == "rolling"
                and scope == "all"
                and any(stats[k] != v for k, v in online.items())
            ):
                raise RuntimeError("Online and independent replay disagree")
            stats.update(
                menus=len({e.bank for e in sub}),
                different_domains=sum(
                    len(
                        {
                            labels[e.menu.course][i]["domain"]
                            for i in e.menu.earlier + e.menu.cases
                        }
                    )
                    > 1
                    for e in sub
                ),
            )
            results["personal"].append(dict(**mark, **stats))
            memory, curve = summary(sub)
            memory.update(
                need_no_history=direction_ceiling(sub, 0),
                need_previous=direction_ceiling(sub, 1),
            )
            results["memory"].append(
                dict(**mark, **memory, curve=" ".join(map(str, curve)))
            )
        for view in ("menu", "topic", "course"):
            results["bound"].append(dict(**meta, view=view, **bounds(rows, view)))


def audit(transfer, folder, out):
    out.mkdir(exist_ok=True, parents=True)
    library, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(folder, "placements").items()
    }
    results = defaultdict(list)
    examples = {}
    traces = []
    teachers = teaching_library(library, labels, load(folder, "lectures"))
    keys = list(manifest())
    old = previous()
    new = [k for k in keys if k not in old]
    for arm, panel in (("streams", "extended"), ("direct_streams", "direct")):
        groups = {}
        for k in keys:
            groups[k], stats = gather(folder, library, positions, labels, k, arm)
            results["coverage"].append(dict(panel=panel, cohort=k, **stats))
        train = [r for k in old for r in groups[k]]
        for k in new:
            assess(
                teachers,
                labels,
                groups[k],
                train,
                {"panel": panel, "cohort": k},
                results,
                examples,
                traces,
            )
        for sample, records in [
            ("prior", train),
            *((k, groups[k]) for k in new),
            ("combined", [r for group in groups.values() for r in group]),
        ]:
            for narrow in (True, False):
                for method in ("cue", "lesson"):
                    logs = [
                        t
                        for r in records
                        for t in transitions(
                            r,
                            library[r.course],
                            labels[r.course],
                            narrow,
                            teachers[r.course] if method == "lesson" else None,
                        )
                    ]
                    for prior in (False, True):
                        stats = estimate(
                            [
                                ((key, hist) if prior else key, x, y)
                                for key, hist, x, y in logs
                            ]
                        )
                        results["playback"].append(
                            dict(
                                panel=panel,
                                sample=sample,
                                method=method,
                                task="operation" if narrow else "transfer",
                                past=prior,
                                **stats,
                            )
                        )
    for name, rows in results.items():
        csv_file(out / (name + ".csv"), rows)
    (out / "lessons.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=2) + "\n"
    )
    (out / "examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "folder", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.transfer, args.folder, args.out)
