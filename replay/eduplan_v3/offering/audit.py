"""Keep registration, factual prior evidence, and prospective testing separate."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from ..bridge.source import bank
from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..transfer.experiment import fixed
from ..transfer.integrated import certificate, integrate
from .core import Review, Term, batches, evidence, joint
from .feedback import contradictions, inspect, paper_views
from .source import panels, waves
from .teachers import case_only, catalog_reviews, development_counts, replan, scan


def section_cases(info, past, case):
    section, vids, family = info["cases"][case]
    result = set()
    for block in past:
        for j, y in block.marks:
            other, leaves, stem = info["cases"][j]
            common = set(vids).intersection(leaves)
            if section == other and family != stem and common:
                result.add(
                    Review(
                        section[0],
                        section[1],
                        j,
                        "worked_contrast" if y else "joint_correction",
                        str(min(common)),
                    )
                )
    return tuple(sorted(result))


def max_consistent(rows, key):
    """One factual citation per error. Empty action sets are outside this endpoint."""
    grouped = defaultdict(Counter)
    for past, options in rows:
        grouped[key(past)].update(options)
    return sum(max(c.values(), default=0) for c in grouped.values())


def memory(groups):
    out = Counter()
    for rows in groups.values():
        if not rows:
            continue
        full = max_consistent(rows, lambda p: p)
        if full != len(rows):
            raise RuntimeError("History not sufficient")
        out.update(
            full=full,
            current=max_consistent(rows, lambda p: ()),
            previous=max_consistent(rows, lambda p: p[-1:]),
            no_grades=max_consistent(
                rows,
                lambda p: tuple((v.slots, tuple(i for i, y in v.marks)) for v in p),
            ),
        )
        for (past, a), (earlier, b) in combinations(rows, 2):
            if set(a).isdisjoint(b):
                out["disjoint_pairs"] += 1
                out["same_previous_pairs"] += int(past[-1:] == earlier[-1:])
                out["opposite_roles"] += int(
                    {v.method for v in a}.isdisjoint(v.method for v in b)
                )
    return out


def horizon(groups):
    """Shortest common suffix that reaches the full-history factual ceiling."""
    target = sum(map(len, groups.values()))
    if not target:
        return None
    depth = 0
    while depth <= max(len(p) for rows in groups.values() for p, options in rows):
        total = sum(
            max_consistent(rows, lambda p, depth=depth: p[-depth:] if depth else ())
            for rows in groups.values()
        )
        if total == target:
            return depth
        depth += 1
    raise ValueError("Different optimal citations under identical complete histories")


def summarize(streams, library, slots, sections, goal_links, kind, frequencies):
    coverage = Counter()
    agendas = {}
    richer = defaultdict(list)
    hidden = defaultdict(set)
    complete = defaultdict(set)
    feedback = []
    students = defaultdict(set)
    groups = defaultdict(list)
    terms = defaultdict(list)
    stats = defaultdict(Counter)
    traces = []
    goals = defaultdict(Counter)
    section = kind == "section"
    for track in streams:
        key = track["graph"]
        row = track["row"]
        work = [
            dict(a, marks=a["section"] if section else a["marks"])
            for a in track["work"]
            if kind == "extended" or a["direct"]
        ]
        if not work:
            continue
        releases = waves(work)
        blocks = batches(work)
        papers = paper_views(releases)
        coverage.update(
            terms=1,
            assignments=len(work),
            waves=len(blocks),
            submissions=sum(a["total"] for a in work),
            repeated=len(blocks) > 1,
            successive=len(blocks) > 2,
            across_days=int(
                any(
                    r["start"] // 86400 > releases[0]["end"] // 86400
                    for r in releases[1:]
                )
            ),
        )
        students["learners"].add(row)
        if len(blocks) > 1:
            students["learners_repeated"].add(row)
        if (section and key not in sections) or (not section and key not in slots):
            continue
        book = None if section else library[key]
        name = sections[key]["name"] if section else book.name
        if not section:
            term = Term(book, slots[key], blocks)
            terms[key].append(term)
            stats["replan"].update(term.play(replan, batch_plan=True))
            inspect(term, key, papers, coverage, hidden, complete, feedback)
            for mode in ("course", "direct", "capacity", "memory"):
                stats[mode].update(term.play(fixed(mode)))
        active = 0
        seen = set()
        for n, current in enumerate(blocks):
            active += int(any(section or book.skills[q] for q, y in current.marks))
            for q, y in current.marks:
                if not section:
                    for g in goal_links.get((key, q), ()):
                        goals[g].update(attempts=1, errors=int(not y))
                if not section and not book.skills[q]:
                    continue
                coverage["marked"] += 1
                if y:
                    continue
                coverage["errors"] += 1
                past = blocks[:n]

                def choices(history, q=q, book=book, key=key):
                    return (
                        section_cases(sections[key], history, q)
                        if section
                        else evidence(book, history, q)
                    )

                if (key, q) not in agendas:
                    size = len(sections[key]["cases"] if section else book.rank)
                    agendas[key, q] = catalog_reviews(size, choices)
                catalog = agendas[key, q]
                frozen = scan(catalog, past)
                options = choices(past)
                if bool(options) != (frozen is not None):
                    raise RuntimeError("History filter and independent audit disagree")
                if not options:
                    continue
                groups[key, current, q].append((past, options))
                richer[key, papers[n], q].append((papers[:n], options))
                # A fixed priority over every linked case and both roles,
                # filtered by factual history. No changing the ranking.
                blind = case_only(
                    catalog, {i for b in past for i, y in b.marks}, frequencies, key
                )
                last = scan(catalog, past[-1:])
                coverage.update(
                    case_only=int(blind in options), last_visible=int(last in options)
                )
                contrast = next(
                    (a for a in options if a.method == "worked_contrast"), frozen
                )
                latest = max(j for j, b in enumerate(past) if choices((b,)))
                older = n - latest - 1
                days = int(
                    releases[n]["start"] // 86400 - releases[latest]["end"] // 86400
                )
                coverage.update(
                    grounded=1,
                    contrast=int(contrast.method == "worked_contrast"),
                    joint_correction=int(
                        any(a.method == "joint_correction" for a in options)
                    ),
                    prior_only=int(not choices(past[-1:])),
                    previous_date=int(days > 0),
                    distinct_examples=int(len({a.example for a in options}) > 1),
                    fixed_valid=int(frozen in options),
                    fixed_contrast=int(frozen.method == "worked_contrast"),
                )
                students["grounded_learners"].add(row)
                if not section:
                    for g in goal_links.get((key, q), ()):
                        goals[g]["grounded"] += 1
                traces.append(
                    {
                        "course": name,
                        "release": n + 1,
                        "case": q,
                        "skipped": older,
                        "days": days,
                        "selected": asdict(contrast),
                        "fixed": asdict(frozen),
                        "masked": asdict(blind),
                        "legal": [asdict(a) for a in options],
                        "past": [asdict(a) for a in past],
                        "current": asdict(current),
                    }
                )
                seen.add(n)
        coverage.update(
            assessed=int(active > 0),
            reassessed=int(active > 1),
            several_reviews=int(len(seen) > 1),
        )
    coverage.update({k: len(v) for k, v in students.items()})
    coverage.update(memory(groups))
    coverage["history_needed"] = horizon(groups)
    coverage["all_items_current"] = sum(
        max_consistent(rows, lambda p: ()) for rows in richer.values()
    )
    coverage["all_items_previous"] = sum(
        max_consistent(rows, lambda p: p[-1:]) for rows in richer.values()
    )
    coverage["all_items_depth"] = horizon(richer)
    coverage["all_items_no_grades"] = sum(
        max_consistent(
            rows,
            lambda p: tuple(
                tuple((slot, tuple(i for i, y in qs)) for slot, qs in batch)
                for batch in p
            ),
        )
        for rows in richer.values()
    )
    coverage["feedback_groups"] = len(hidden)
    coverage["feedback_conflicts"] = contradictions(hidden)
    coverage["full_feedback_conflicts"] = contradictions(complete)
    orders = []
    for key, students_in_course in sorted(terms.items()):
        full = joint(students_in_course)
        lower, upper, order = certificate(students_in_course, full, "fixed")
        max_value = sum(s.optimum()[0] for s in students_in_course)
        if not lower <= upper <= full <= max_value:
            raise RuntimeError("Invalid optima")
        coverage.update(
            individual=max_value, common=full, fixed_lower=lower, fixed_upper=upper
        )
        if max_value:
            orders.append(
                {
                    "graph": key,
                    "common": full,
                    "maximum": max_value,
                    "lower": lower,
                    "upper": upper,
                    "order": [[i, asdict(a)] for i, a in order],
                }
            )
    if any(r["paired"] > coverage["common"] for r in stats.values()):
        raise RuntimeError("Invalid policy value")
    return coverage, stats, traces, orders, goals, feedback


def table(path, records):
    fields = dict.fromkeys((key for row in records for key in row), 0)
    csv_file(path, [{**fields, **row} for row in records])


def run(catalog, folder, splits):
    data = load(catalog, "catalog")
    library, lookup = integrate(data)
    index = {}
    for k, (g, handles) in lookup.items():
        for h, i in handles.items():
            index[data["graphs"][k]["course"], h] = (g, i)
    goal_links = defaultdict(set)
    for graph in data["graphs"].values():
        if graph["panel"] == "course":
            continue
        for h in graph["focus"]:
            key = graph["course"], h
            if key in index:
                goal_links[index[key]].add(graph["panel"])
    sections = load(folder, "sections")
    slots = {k: dict(v) for k, v in load(folder, "slots").items()}
    out = folder / "reports"
    out.mkdir(exist_ok=True)
    source = []
    metrics = []
    policies = []
    goals = {k: {"id": k, "goal": v["goal"]} for k, v in bank().items()}
    development = load(folder, "development")
    trained = {
        kind: development_counts(development, kind)
        for kind in ("direct", "extended", "section")
    }
    for split in splits:
        part = load(folder, split)
        source.append({"split": split, **part["stats"]})
        for kind in ("direct", "extended", "section"):
            result, stats, traces, orders, topics, feedback = summarize(
                part["streams" if kind == "extended" else "direct_streams"],
                library,
                slots,
                sections,
                goal_links,
                kind,
                trained[kind],
            )
            metrics.append({"split": split, "panel": kind, **result})
            if kind != "section":
                for t, r in goals.items():
                    for field in ("attempts", "errors", "grounded"):
                        r[f"{split}_{kind}_{field}"] = topics[t][field]
            for k, row in stats.items():
                policies.append({"split": split, "panel": kind, "teacher": k, **row})
            (out / (split + "_" + kind + ".json")).write_text(
                json.dumps(
                    {"reviews": traces, "orders": orders, "feedback": feedback},
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
    table(out / "provenance.csv", source)
    table(out / "summary.csv", metrics)
    table(out / "policies.csv", policies)
    table(out / "goals.csv", list(goals.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--splits", nargs="+", choices=panels(), default=list(panels()))
    args = p.parse_args()
    run(args.catalog, args.folder, args.splits)
