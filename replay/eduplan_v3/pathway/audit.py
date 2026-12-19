"""Full-path pilot. No retrospective data are passed to an online planner."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..portfolio.audit import write
from ..portfolio.source import bank, load
from .core import Pathway, Record, cost, exact, greedy, local, needs, render, valid
from .order import Branches
from .proof import Contrast, Inventory, observation


def progressions(grades):
    """One test per learner, canonical item and day, after removing task fan-out."""
    totals = Counter()
    for days in grades.values():
        prior = {}
        for day, events in sorted(days.items()):
            updates = {}
            for q, (labels, links) in events.items():
                if len(labels) != 1:
                    totals["conflicting"] += 1
                    continue
                y = next(iter(labels))
                totals["grade_days"] += 1
                totals["incorrect"] += int(not y)
                if q in prior:
                    old = prior[q][0]
                    totals[f"repeat_{old}_{y}"] += 1
                else:
                    related = [z for z, refs in prior.values() if links & refs]
                    if related:
                        key = "prior_error" if 0 in related else "prior_success"
                        totals[key] += 1
                        totals[key + "_wrong"] += int(not y)
                updates[q] = (y, links)
            prior.update(updates)
    return totals


def observed_delta(delta, scope="direct"):
    if scope not in {"all", "direct"}:
        raise ValueError(scope)
    if scope == "all":
        return delta
    out = {}
    for x, (plays, grades) in delta.items():
        graded = []
        for q, y, links in grades:
            refs = [r for r in links if r[2]]
            if refs:
                graded.append((q, y, refs))
        if plays or graded:
            out[x] = [plays, graded]
    return out


def audit(data, tasks, folder, scope="direct"):
    folder.mkdir(exist_ok=True, parents=True)
    prices = {v: r["duration"] for v, r in data["resources"].items()}
    units = dict.fromkeys(prices, 1)
    result = Counter()
    gradebook = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: [set(), set()]))
    )
    episodes = defaultdict(list)
    for e in data["episodes"]:
        episodes[e["tid"]].append(e)
    trace = []
    goals = []
    examples = []
    order_cases = []
    users = defaultdict(set)
    for tid, t in tasks.items():
        materials = data["paths"][tid]
        goal = t["goal"]
        missing = [x for x, vs in materials.items() if not vs]
        row = Counter(
            targets=1,
            nodes=len(materials),
            backed=len(materials) - len(missing),
            goal_backed=int(goal not in missing),
            complete_material=int(not missing),
        )
        if not missing:
            branches = Branches(t)
            across = Inventory()
            contrast = Contrast()
            cold = needs(materials, Record())
            template = set(exact(cold, prices)[0].values())
            degrees = Counter(v for vs in materials.values() for v in vs)
            for e in episodes[tid]:
                changes = [
                    (day, d)
                    for day, obs in e["series"]
                    if (d := observed_delta(obs, scope))
                ]
                if not changes:
                    continue
                row["episodes"] += 1
                sid = e["row"]
                users["active_users"].add(sid)
                branches.start()
                personal = Inventory()
                past = []
                teacher = Record()
                env = Pathway(t, materials)
                stored = {}
                last = None
                seen = set()
                assessed = set()
                for day, d in changes:
                    view = env.reveal(day, d)
                    teacher.observe(view)
                    reqs = needs(materials, teacher)
                    if reqs != env.requirements:
                        raise RuntimeError("Replay mismatch")
                    new_grades = set()
                    for x, (played, grades) in view.items():
                        seen.add(x)
                        if grades:
                            new_grades.add(x)
                        for q, y, refs in grades:
                            labels, links = gradebook[sid][day][q]
                            labels.add(y)
                            links.update((v, tag) for v, _, _, tag in refs)
                            if any(r[2] for r in refs):
                                users["direct_users"].add(sid)
                    assessed.update(new_grades)
                    if new_grades:
                        users["graded_users"].add(sid)
                    if new_grades - {goal}:
                        users["upstream_users"].add(sid)
                    optimal, ties = exact(reqs, prices)
                    cheapest = cost(optimal, prices)
                    countplan, countties = exact(reqs, units)
                    for repertoire in (across, personal):
                        repertoire.add(reqs, cost(countplan, units), cheapest)
                    contrast.add(past, day, view, reqs)
                    past.append((day, observation(view, sealed=False)))
                    fixed = all(template & vs for vs in reqs.values())
                    current = Record()
                    current.observe(view)
                    short = needs(materials, current)
                    recent = render(exact(short, prices)[0], current)
                    bad = {
                        x for x in materials if not valid(x, recent[x], reqs, teacher)
                    }
                    if not bad and short.keys() != reqs.keys():
                        raise RuntimeError("Contradictory actions")
                    shortfall = any(r.mode == "correct" and r.node in bad for r in reqs)
                    if bad:
                        users["history_users"].add(sid)
                    info = Counter(
                        checkpoints=1,
                        graded_dates=int(bool(new_grades)),
                        upstream_dates=int(bool(new_grades - {goal})),
                        corrections=int(any(r.mode == "correct" for r in reqs)),
                        correcting_upstream=int(
                            any(r.mode == "correct" and r.node != goal for r in reqs)
                        ),
                        days_after_first=int(last is not None),
                        frozen_ok=int(fixed),
                        today_ok=int(not bad),
                        different_demands=int(short.keys() != reqs.keys()),
                        graded_multi=int(len(new_grades) > 1),
                        history_upstream=int(bool(bad - {goal})),
                        history_error=int(shortfall),
                        opt_ms=cheapest,
                        opt_count=cost(countplan, units),
                    )
                    # A stronger fixed catalog permits arbitrary legal deletions from ALL entries.
                    # Every method below must cover the same obligations before measuring cost.
                    stored = exact(reqs, prices, stored)[0]
                    methods = {
                        "scarcity": {
                            r: min(vs, key=lambda v: (degrees[v], prices[v], v))
                            for r, vs in reqs.items()
                        },
                        "shortest": {
                            r: min(vs, key=lambda v: (prices[v], v))
                            for r, vs in reqs.items()
                        },
                        "independent": local(reqs, prices),
                        "retain": stored,
                        "greedy": greedy(reqs, prices),
                    }
                    for name, plan in methods.items():
                        if plan.keys() != reqs.keys() or any(
                            v not in reqs[r] for r, v in plan.items()
                        ):
                            raise RuntimeError("Invalid plan")
                        if name == "scarcity":
                            filtered = render(plan, teacher)
                            info["fully_filtered_ok"] = int(
                                all(
                                    valid(x, filtered[x], env.requirements, env.memory)
                                    for x in materials
                                )
                            )
                        elapsed = cost(plan, prices)
                        if elapsed < cheapest:
                            raise RuntimeError("Nonoptimal")
                        info[name + "_ms"] = elapsed
                        info[name + "_long"] = int(elapsed > cheapest)
                    schedule, order_results = branches.choose(reqs, short, day)
                    info.update(order_results)
                    if order_results["must_reorder"]:
                        users["reorder_users"].add(sid)
                    if not env.execute(render(optimal, teacher), schedule):
                        raise RuntimeError("Graph rejected")
                    if last is not None:
                        then, before, previous, prior_ties, prior_count = last
                        old_keys = {
                            x: frozenset(
                                (r, v) for r, v in before.items() if r.node == x
                            )
                            for x in materials
                        }
                        new_keys = {
                            x: frozenset((r, v) for r, v in reqs.items() if r.node == x)
                            for x in materials
                        }
                        common = {
                            r
                            for r in reqs
                            if old_keys[r.node] == new_keys[r.node]
                            and r.node not in view
                        }
                        forced = [r for r in common if not ties[r] & prior_ties[r]]
                        count_forced = [
                            r for r in common if not countties[r] & prior_count[r]
                        ]
                        broken = {
                            r.node
                            for r, v in previous.items()
                            if v not in reqs.get(r, ())
                        }
                        old_set = set(previous.values())
                        union = dict(
                            enumerate(set(before.values()) | set(reqs.values()))
                        )
                        together = cost(exact(union, units)[0], units)
                        prior_size = cost(exact(before, units)[0], units)
                        pair_cost = cost(exact(union, prices)[0], prices)
                        separate = cost(previous, prices)
                        info.update(
                            must_expand=int(together > prior_size),
                            incompatible_size=int(
                                together > max(prior_size, info["opt_count"])
                            ),
                            incompatible_time=int(pair_cost > max(cheapest, separate)),
                            graded_transition=int(bool(new_grades)),
                            grade_expansion=int(
                                bool(new_grades) and together > prior_size
                            ),
                            grade_incompatible=int(
                                bool(new_grades)
                                and together > max(prior_size, info["opt_count"])
                            ),
                        )
                        if together > prior_size:
                            users["expand_users"].add(sid)
                        info.update(
                            changed=int(reqs != before),
                            invalidated=int(bool(broken)),
                            reopened_upstream=int(bool(broken - {goal})),
                            replacement=int(
                                any(not (vs & old_set) for vs in reqs.values())
                            ),
                            reselect=int(bool(forced)),
                            reselect_upstream=int(any(r.node != goal for r in forced)),
                            count_reselect=int(bool(count_forced)),
                        )
                        if forced:
                            users["reselect_users"].add(sid)
                            for r in sorted(
                                forced, key=lambda z: (z.node, z.mode, z.key)
                            ):
                                # Verify every tied candidate by independently forcing the lecture.
                                for requests, support in (
                                    (reqs, ties),
                                    (before, prior_ties),
                                ):
                                    bound = cost(exact(requests, prices)[0], prices)
                                    possible = {
                                        v
                                        for v in requests[r]
                                        if cost(
                                            exact(requests, prices, {r: v})[0], prices
                                        )
                                        == bound
                                    }
                                    if possible != support[r]:
                                        raise RuntimeError("Tie certificate failed")
                                examples.append(
                                    {
                                        "tid": tid,
                                        "goal": goal,
                                        "node": r.node,
                                        "mode": r.mode,
                                        "elapsed_days": day - then,
                                        "changed_nodes": sorted(
                                            x
                                            for x in materials
                                            if old_keys[x] != new_keys[x]
                                        ),
                                        "before": sorted(prior_ties[r]),
                                        "after": sorted(ties[r]),
                                        "cost_ms": cheapest,
                                        "keep_ms": min(
                                            cost(exact(reqs, prices, {r: v})[0], prices)
                                            for v in prior_ties[r]
                                        ),
                                    }
                                )
                    row.update(info)
                    trace.append(dict(tid=tid, row=sid, day=day, **info))
                    last = (day, reqs, optimal, ties, countties)
                row.update(personal.assess(prices, units, "personal"))
                row.update(
                    graded_episodes=int(bool(assessed)),
                    graded_upstream=int(bool(assessed - {goal})),
                    multiple_grades=int(len(assessed) > 1),
                    all_grade_nodes=int(len(assessed) == len(materials)),
                    multiple_seen=int(len(seen) > 1),
                    all_seen_nodes=int(len(seen) == len(materials)),
                )
            row.update(across.assess(prices, units, "universal"))
            row.update(contrast.assess())
            row.update(branches.hindsight())
            order_cases.extend(
                {"tid": tid, "goal": goal, **ex} for ex in branches.examples
            )
        for field in (
            "episodes",
            "graded_episodes",
            "graded_upstream",
            "corrections",
            "reselect",
            "replacement",
            "multiple_grades",
            "error_dates",
            "movable",
            "must_reorder",
        ):
            row[field + "_goals"] = int(row[field] > 0)
        result.update(row)
        goals.append(
            dict(
                tid=tid,
                subject=t["public"]["subject"],
                goal=goal,
                missing=" | ".join(missing),
                **row,
            )
        )
    result.update({k: len(v) for k, v in users.items()})
    result.update(progressions(gradebook))
    (folder / "order_cases.json").write_text(
        json.dumps(order_cases, indent=1, ensure_ascii=False) + "\n"
    )
    write(folder / "goals.csv", goals)
    write(folder / "traces.csv", trace)
    (folder / "switches.json").write_text(
        json.dumps(examples, indent=1, ensure_ascii=False) + "\n"
    )
    return dict(**data["stats"], **result)


def run(path):
    tasks = bank()
    results = []
    for split in ("development", "validation"):
        for route in ("official", "extended"):
            key = f"{split}_{route}"
            data = load(path, key)
            for scope in ("all", "direct"):
                result = audit(data, tasks, path / f"{key}_{scope}", scope)
                results.append(dict(split=split, route=route, scope=scope, **result))
                print(results[-1], flush=True)
    write(path / "summary.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    run(p.parse_args().path)
