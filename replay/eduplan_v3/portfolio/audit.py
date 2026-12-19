"""Run from replay/. All student-level outputs stay in the local pilot directory."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..bridge.core import graph_prefix
from .core import (
    Materials,
    Portfolio,
    check_plan,
    complete,
    edges,
    greedy,
    maximum,
    remember,
)
from .proof import compatible, memory_age
from .source import VARIANTS, bank, load, ranges


def write(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        out = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        out.writeheader()
        for row in rows:
            out.writerow({k: row.get(k, 0) for k in out.fieldnames})


def prepare(task, library):
    env = Portfolio(task, library)
    *path, action = graph_prefix(env.graph)
    for i in path:
        if env.prepare(i) != "progress":
            raise RuntimeError("Broken graph")
    if not env.is_goal(action):
        raise RuntimeError("Unexpected terminal action")
    return env, action


def fingerprint(delta):
    return tuple(sorted((a, tuple(sorted(h.items()))) for a, h in delta.items()))


def visit(task, library, episode, number, collisions, examples):
    steps = [
        (d, delta) for d, rows in episode["series"] if (delta := library.observe(rows))
    ]
    if not steps:
        return [], Counter()
    env, action = prepare(task, library)
    memory = {}
    history = {}
    retained = set()
    graph_history = []
    trace = []
    episode_stats = Counter(episodes=1)
    issuance = {method: set() for method in ("syllabus", "scarcity", "optimal")}
    prior = None
    for day, delta in steps:
        view = env.reveal(day, delta)
        history[day] = view
        memory = remember(memory, view)
        choices = library.choices(memory)
        legal = env.options()
        if choices != legal:
            raise RuntimeError("Planner replay disagrees with evaluator")
        graph = edges(legal)
        graph_history.append(graph)
        optimal = complete(choices)
        k = len(optimal)
        # Verify the controller action through the ordinary T1 prerequisite engine.
        status = env.submit(action, sorted(optimal))
        if status != ("progress" if k else "unsupported"):
            raise RuntimeError(status)
        forced = False
        extendable = k
        if prior and k:
            prev_day, before, old = prior
            extendable = len(complete(legal, old))
            if extendable < k:
                forced = not compatible([edges(before), graph])

                def details(plan, snapshot=memory):
                    return [
                        library.describe(p, snapshot, task["goal"])
                        for p in sorted(plan)
                    ]

                examples.append(
                    {
                        "tid": task["id"],
                        "goal": task["goal"],
                        "episode": number,
                        "day": day - steps[0][0],
                        "gap": day - prev_day,
                        "forced": forced,
                        "retained_ceiling": extendable,
                        "old": details(old),
                        "surviving": details(old & legal),
                        "new": details(optimal),
                    }
                )
        today = complete(library.choices(view))
        hits, errors = check_plan(sorted(today), legal)
        # This more favorable ablation remembers every exposure but no old cues.
        current = complete({(x, a, b) for x, a, b in legal if x in view.get(a, {})})
        retained = complete(choices, retained)
        rec = Counter(
            days=1,
            active=int(k > 0),
            return_active=int(k > 0 and len(history) > 1),
            adjacent=int(bool(prior and k)),
            capacity=k,
            reusable=len({x for x, b in graph}),
            contention=int(k < len({x for x, b in graph})),
            today=len(hits),
            today_invalid=errors,
            current=len(current),
            older_required=int(len(current) < k),
            retain=len(retained),
            repair=extendable,
            repair_short=int(extendable < k),
            forced=int(forced),
        )
        for method in ("syllabus", "scarcity", "current_degree"):
            plan = greedy(choices, library, method)
            rec[method] = len(plan)
            rec[method + "_short"] = int(len(plan) < k)
        rec["retain_short"] = int(len(retained) < k)
        rec["today_short"] = int(len(hits) < k)
        for method, used in issuance.items():
            possible = library.choices(memory, used)
            delivered = (
                complete(possible)
                if method == "optimal"
                else greedy(possible, library, method)
            )
            used.update(b for x, a, b in delivered)
            rec["issue_" + method] = len(delivered)
        age = memory_age(history, choices, k) if len(current) < k else 0
        if bool(age) != (len(current) < k):
            raise RuntimeError("Age check failed")
        # Same public input, no numeric learner, date or episode IDs. Include empty cases.
        key = fingerprint(view)
        if key not in collisions:
            collisions[key] = [k, set(legal), 1]
        else:
            old_k, overlap, count = collisions[key]
            overlap.intersection_update(legal)
            collisions[key] = [k if old_k == k else -1, overlap, count + 1]
        trace.append(
            dict(
                tid=task["id"],
                episode=number,
                day=day - steps[0][0],
                recall_days=age,
                **rec,
            )
        )
        prior = (day, legal, optimal) if k else None
        episode_stats.update(rec)
    episode_stats["positive_episodes"] = int(episode_stats["active"] > 0)
    episode_stats["multi_active"] = int(episode_stats["active"] > 1)
    episode_stats["history_episodes"] = int(episode_stats["older_required"] > 0)
    episode_stats["incompatible"] = int(
        episode_stats["retain_short"] > 0 and not compatible(graph_history)
    )
    episode_stats["offline_issue"] = len(
        maximum({((i, x), b) for i, g in enumerate(graph_history) for x, b in g})
    )
    for key in (
        "capacity",
        "current",
        "today",
        "retain",
        "scarcity",
        "syllabus",
        "current_degree",
        "active",
    ):
        episode_stats["final_" + key] = trace[-1][key]
    return trace, episode_stats


def audit(tasks, catalog, source, variant, folder):
    folder.mkdir(parents=True, exist_ok=True)
    episodes = defaultdict(list)
    for item in source["episodes"]:
        episodes[item["tid"]].append(item)
    goals = []
    trace = []
    examples = []
    total = Counter()
    for tid, task in tasks.items():
        library = Materials(catalog[tid], variant) if tid in catalog else None
        stats = Counter(linked=int(bool(library and library.sources)))
        start = len(trace)
        if stats["linked"]:
            collisions = {}
            for num, episode in enumerate(episodes[tid]):
                rows, parts = visit(task, library, episode, num, collisions, examples)
                trace.extend(rows)
                stats.update(parts)
            for k, overlap, count in collisions.values():
                if count > 1:
                    stats["repeat_keys"] += 1
                    if k < 0:
                        stats["different_capacity"] += 1
                    elif len(maximum(edges(overlap))) < k:
                        stats["disjoint_optima"] += 1
        stats["observed_goals"] = int(stats["episodes"] > 0)
        stats["usable_goals"] = int(stats["active"] > 0)
        stats["replan_goals"] = int(stats["incompatible"] > 0)
        stats["memory_goals"] = int(stats["older_required"] > 0)
        stats["forced_goals"] = int(stats["forced"] > 0)
        total.update(stats)
        goals.append(
            dict(
                tid=tid,
                subject=task["public"]["subject"],
                goal=task["goal"],
                max_age=max((r["recall_days"] for r in trace[start:]), default=0),
                **stats,
            )
        )
    report = dict(
        rows=source["rows"],
        targets=len(tasks),
        max_age=max((r["recall_days"] for r in trace), default=0),
        **total,
    )
    write(folder / "goals.csv", goals)
    write(folder / "trace.csv", trace)
    write(folder / "summary.csv", [report])
    (folder / "changes.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=1) + "\n"
    )
    return report


def run(path):
    tasks = bank()
    catalog = load(path, "catalog")
    reports = []
    for split in ranges():
        dataset = load(path, split)
        for variant in VARIANTS:
            row = audit(
                tasks, catalog, dataset, variant, path / (split + "_" + variant)
            )
            reports.append(dict(split=split, variant=variant, **row))
            print(split, variant, row, flush=True)
    write(path / "all.csv", reports)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)
