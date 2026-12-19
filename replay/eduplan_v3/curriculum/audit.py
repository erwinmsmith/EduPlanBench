"""Replay every active goal checkpoint, including uniform and trivial ones."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..bridge.source import bank
from ..portfolio.source import load
from .core import Classroom, Graph, Review
from .proof import conflicts


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(rows)


def profile(g):
    """Static properties independent of users and correctness."""
    n = g.nodes
    return {
        "nodes": len(n),
        "chapters": len({u for u, x in n.values()}),
        "focus": len(g.focus),
        "earlier": sum(n[p][0] < n[h][0] for h, ps in g.links.items() for p in ps),
        "choice": sum(len(ps) > 1 for ps in g.links.values()),
        "earlier_choice": sum(
            len({n[p][0] for p in ps if n[p][0] < n[h][0]}) > 1
            for h, ps in g.links.items()
        ),
    }


def plan_metrics(r, graph, delta, days, day, prior, environment):
    steps = r.plan()
    result = environment.submit(steps)
    if result["starts"] != len(r.sources) or result["shortest"] != len(r.warm):
        raise RuntimeError("Invalid reference")
    frozen = r.fixed(graph.order)
    recalled = r.fixed(
        [h for h in graph.order if h in r.correct]
        + [h for h in graph.order if h in r.errors]
    )
    sweeps = r.sweeps(graph.order)
    now = Review(graph, {h: delta[h] for h in r.grades.keys() & delta.keys()})
    # Only errors submitted now count in the memory comparison. Repeat after
    # removing just old successes to distinguish them from old worked bridges.
    no_old = Review(graph, {h: y for h, y in r.grades.items() if not y or h in delta})
    improved = now.errors & (r.warm - now.warm)
    solved = now.errors & (r.warm - no_old.warm)
    # Restore recent evidence to test whether older successes are individually necessary as a set.
    recent = Review(
        graph, {h: y for h, y in r.grades.items() if not y or day - days[h] <= 1}
    )
    distant = solved - recent.warm
    from_prior = set()
    for h in solved:
        rank = graph.nodes[h][0]
        same = Review(
            graph,
            {
                p: y
                for p, y in r.grades.items()
                if not y or p in delta or graph.nodes[p][0] == rank
            },
        )
        if h not in same.warm:
            from_prior.add(h)
    new = now.errors
    # Include the strongest one-pass full-catalog comparator as well as repeats.
    metrics = {
        "states": 1,
        "with_error": int(bool(r.errors)),
        "usable": int(bool(r.warm)),
        "graded": len(r.grades),
        "wrong": len(r.errors),
        "grounded": len(r.warm),
        "multi_chapter": int(len({graph.nodes[h][0] for h in r.grades}) > 1),
        "alternate_parents": int(
            any(len(ps) > 1 for ps in r.constraints(shortest=True).values())
        ),
        "multi_step": int(any(r.dist[h] > 1 for h in r.warm)),
        "cross_used": int(
            any(
                s.parent and graph.nodes[s.parent][0] < graph.nodes[s.case][0]
                for s in steps
            )
        ),
        "starts": result["starts"],
        "fixed_starts": frozen["starts"],
        "fixed_pass": int(frozen["starts"] == result["starts"]),
        "fixed_ground": int(sweeps[0] == len(r.warm)),
        "two_ground": int(sweeps[min(1, len(sweeps) - 1)] == len(r.warm)),
        "two_phase": int(recalled["grounded"] == len(r.warm)),
        "two_phase_starts": int(recalled["starts"] == result["starts"]),
        "sweeps": len(sweeps),
        "new_wrong": len(new),
        "today_grounded": len(now.warm),
        "history_gain": len(improved),
        "old_success_needed": len(solved),
        "older_than_yesterday": len(distant),
        "earlier_chapter_needed": len(from_prior),
        "history_days": int(bool(improved)),
        "updates": int(prior is not None),
        "newly_connected": 0,
        "must_reparent": 0,
        "cold_to_personal": 0,
    }
    if prior is not None:
        before = prior.constraints(shortest=True)
        after = r.constraints(shortest=True)
        metrics["newly_connected"] = int(
            bool((set(r.grades) - delta.keys()) - prior.grades.keys())
        )
        metrics["must_reparent"] = int(
            any(before[h].isdisjoint(after[h]) for h in before.keys() & after.keys())
        )
        metrics["cold_to_personal"] = int(bool(prior.cold & r.warm))
    return (
        metrics,
        steps,
        {
            "new_errors": new,
            "memory": solved,
            "older": distant,
            "earlier_chapter": from_prior,
        },
    )


def play(out, split, panel, episodes, graphs, raw):
    total = Counter()
    users = defaultdict(set)
    traces = []
    cases = []
    groups = defaultdict(list)
    ids = defaultdict(set)
    seen = defaultdict(set)
    for ep in episodes:
        k = ep["graph"]
        graph = graphs[k]
        row = ep["row"]
        env = Classroom(graph)
        memory = {}
        days = {}
        prior = None
        sub = []
        total["episodes"] += 1
        users["students"].add(row)
        ids["destinations"].add(graph.spec["panel"] if panel == "original" else k)
        for day, observations in ep["series"]:
            d = env.reveal(day, {h: y for h, (y, o) in observations.items()})
            memory.update(d)
            days.update({h: day for h in d})
            active = graph.active(memory)
            if not d.keys() & active.keys():
                continue
            for h, (y, direct) in observations.items():
                if h in active:
                    key = (row, day, h)
                    seen["observed"].add(key)
                    if direct:
                        seen["direct_id"].add(key)
                    if not y:
                        seen["observed_wrong"].add(key)
            review = Review(graph, active)
            metrics, steps, attributed = plan_metrics(
                review, graph, d, days, day, prior, env
            )
            for label, items in attributed.items():
                seen["unique_" + label].update((row, day, h) for h in items)
            sub.append(review)
            groups[k].append((len(traces), review))
            prior = review
            total.update(metrics)
            for x in (
                "with_error",
                "history_days",
                "multi_chapter",
                "usable",
                "cold_to_personal",
                "must_reparent",
            ):
                if metrics[x]:
                    users[x + "_users"].add(row)
            traces.append(
                dict(graph=k, panel=graph.spec["panel"], row=row, day=day, **metrics)
            )
            cases.append(
                {
                    "grades": active,
                    "delta": sorted(active.keys() & d.keys()),
                    "steps": [asdict(s) for s in steps],
                }
            )
        if len(sub) > 1:
            total["repeat_episodes"] += 1
            checks = conflicts(sub)
            total["within_minimum"] += checks["minimum"]
            total["within_ground"] += bool(checks["ground"])
    proofs = {}
    for k, states in sorted(groups.items()):
        total["graphs"] += 1
        checks = conflicts([r for idx, r in states])
        total["multiple_students"] += len({traces[idx]["row"] for idx, r in states}) > 1
        total["multiple_error_students"] += (
            len({traces[idx]["row"] for idx, r in states if r.errors}) > 1
        )
        for mode, proof in checks.items():
            total[mode + "_conflicts"] += bool(proof)
            if proof and isinstance(proof, dict):
                for item in proof.values():
                    item["state"] = states[item["state"]][0]
        if any(checks.values()):
            proofs[k] = checks
    for name in (
        "history_days_users",
        "cold_to_personal_users",
        "must_reparent_users",
        "direct_id",
    ):
        total[name] += 0
    for d in (users, ids, seen):
        total.update({k: len(v) for k, v in d.items()})
    csv_file(out / "trace.csv", traces)
    (out / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, sort_keys=True)
    )
    (out / "conflicts.json").write_text(
        json.dumps(proofs, ensure_ascii=False, sort_keys=True, indent=1)
    )
    return dict(split=split, panel=panel, **raw, **total)


def run(folder):
    tasks = bank()
    data = load(folder, "catalog")
    graphs = {k: Graph(spec, data["materials"]) for k, spec in data["graphs"].items()}
    rows = []
    labels = defaultdict(list)
    for k, g in graphs.items():
        info = profile(g)
        labels[g.spec["panel"]].append(info)
        rows.append(
            dict(
                graph=k,
                panel=g.spec["panel"],
                subject=g.spec["subject"],
                course=g.spec["course"],
                end=g.spec["end"],
                **info,
            )
        )
    csv_file(folder / "catalog.csv", rows)
    coverage = []
    summary = []
    for tid, t in tasks.items():
        li = labels[tid]
        coverage.append(
            {
                "tid": tid,
                "subject": t["public"]["subject"],
                "goal": t["goal"],
                "graphs": len(li),
                "cross": sum(bool(x["earlier"]) for x in li),
                "alternatives": sum(bool(x["earlier_choice"]) for x in li),
            }
        )
    for split in ("development", "validation", "fresh"):
        part = load(folder, split)
        counts = Counter(graphs[e["graph"]].spec["panel"] for e in part["episodes"])
        for t in coverage:
            t[split] = counts[t["tid"]]
        for panel in ("original", "course"):
            out = folder / (split + "_" + panel)
            out.mkdir(exist_ok=True)
            episodes = [
                e
                for e in part["episodes"]
                if (graphs[e["graph"]].spec["panel"] == "course") == (panel == "course")
            ]
            summary.append(play(out, split, panel, episodes, graphs, part["stats"]))
    csv_file(folder / "goals.csv", coverage)
    csv_file(folder / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
