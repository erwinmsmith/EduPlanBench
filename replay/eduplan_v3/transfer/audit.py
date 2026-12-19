"""Audit irreversible actions against strong filters and exact offline upper bounds."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..bridge.source import bank
from ..curriculum.audit import csv_file
from ..portfolio.source import load
from .core import search
from .experiment import books, courses, fitted, fixed, fixed_from_development, train
from .integrated import linked_audit
from .priority import compatible, ranked, target_orders
from .trajectory import Course, contingent, joint, learned_plans


def hidden_bound(group):
    """Maximum number of fully paired target checks for an arbitrary common policy.
    A policy may use the entire disclosed history, but cannot separate identical
    observations. This optimistic bound is fitted on the audit group itself.
    """
    if len(group) == 1:
        env, st, possible = group[0]
        return int(possible(st).all_paired_target)
    book = group[0][0].book
    ctx = group[0][1].context
    if not all(e.book is book and s.context == ctx for e, s, f in group):
        raise ValueError("Different public contexts")
    best = 0
    for a in book.menu(ctx):
        if a.example == -1:
            continue
        future = defaultdict(list)
        total = 0
        for env, state, possible in group:
            step = env.advance(state, a)
            if step.response is None:
                continue
            if step.response.case in book.focus:
                total += 1
            elif step.following is not None:
                future[step.following.context].append((env, step.following, possible))
        total += sum(hidden_bound(rows) for rows in future.values())
        best = max(best, total)
        if best == len(group):
            break
    return best


def stats_for(book, steps, root):
    checks = [s for s in steps if s.response]
    goals = [s for s in checks if s.response.case in book.focus]
    paired = bool(goals) and all(
        s.lesson.decision.example != -1 for s in steps[: steps.index(goals[0]) + 1]
    )
    return {
        "root": 1,
        "lessons": len(steps),
        "check": int(bool(checks)),
        "target": int(bool(goals)),
        "paired": int(paired),
        "correct_target": int(any(s.response.grade for s in goals)),
        "target_first_correct": int(bool(goals) and goals[0].response.grade == 1),
        "cross": int(
            any(
                book.rank[s.response.case] > book.rank[s.lesson.current] for s in checks
            )
        ),
        "later_day": int(any(s.response.day > root.day for s in checks)),
        "next_lesson": int(len(steps) > 1),
        "grounded": int(any(s.lesson.example_role == "successful" for s in steps)),
        "return_to_error": int(any(s.lesson.mode == "revisit" for s in steps)),
        "prior_example": int(
            bool(steps) and steps[0].lesson.example_role == "successful"
        ),
        "exposed": int(any(s.withheld for s in steps)),
        "actual_play": int(any(s.cue_seen for s in checks)),
        "direct_ids": int(root.direct_id and any(s.response.direct_id for s in checks)),
        "censored": int(bool(steps) and steps[-1].response is None),
    }


def compare(block):
    """Separate changing the observed exercise from losing feedback entirely."""
    outcomes = {step.response.case for step in block if step.response}
    flags = {step.response.grade for step in block if step.response}
    observed = {step.response is not None for step in block}
    return len(outcomes) > 1, len(flags) > 1, len(observed) > 1


def split_audit(data, library, part, split, panel, table, plans, out):
    counts = Counter(tied_tracks=0)
    groups = defaultdict(list)
    ids = defaultdict(set)
    metrics = defaultdict(Counter)
    tasks = []
    examples = []
    menus = defaultdict(dict)
    menu_rows = defaultdict(set)
    graphs = defaultdict(Counter)
    classroom = defaultdict(Counter)
    pooled = defaultdict(list)
    certificates = defaultdict(list)
    for task in courses(data, library, part):
        if (task.panel == "course") != (panel == "course"):
            continue
        env = task.env
        book = env.book
        counts.update(
            events=len(env.events), direct_events=sum(e.direct_id for e in env.events)
        )
        order = data["graphs"][task.graph]["order"]
        gid = task.graph if panel == "course" else task.panel
        ids["observed_goals"].add(gid)
        policies = {
            k: fixed(k)
            for k in ("direct", "course", "destination", "capacity", "memory")
        }
        policies["learned"] = fitted(table, task.graph, False)
        policies["conditional"] = fitted(table, task.graph, True)
        policies["frozen"] = fixed_from_development(table, task.graph)
        possible, branch = search(env)
        orders = target_orders(env, branch)
        if any(a.tick == b.tick for a, b in zip(env.events, env.events[1:])):
            counts["tied_tracks"] += 1
        else:
            session = Course(env)
            pooled[task.graph].append(session)
            best, options = session.optimum()
            counts["session_max"] += best
            if best:
                certificates["session", task.graph].append(
                    (options, best, session, None)
                )
            deployed = contingent(plans.get(task.graph, {}), policies["frozen"])
            for name, policy in {**policies, "contingent": deployed}.items():
                v = session.play(policy)
                if v["paired"] > best:
                    raise RuntimeError("Invalid session bound")
                classroom[name].update(v)
        for rec, state in env.roots():
            ctx = state.context
            menu = book.menu(ctx)
            one = {a: env.advance(state, a) for a in menu}
            reach = {a: branch(state, a) for a in menu}
            oracle = possible(state)
            if oracle.all_paired_target:
                certificates["root", task.graph].append((orders(state), 1, env, state))
            signature = (task.row, order[rec.case], rec.tick)
            groups[task.graph, ctx].append((env, state, possible))
            for a, step in one.items():
                if step.response:
                    # Compare the very same question after the very same action.
                    # No artificial outcome flips. Both branches must occur in the logs.
                    q = step.response
                    key = task.graph, ctx, a, q.case
                    choices = (
                        frozenset(book.menu(step.following.context))
                        if step.following
                        else frozenset()
                    )
                    menus[key][q.grade] = choices
                    menu_rows[key].add(task.row)
            diff, mixed, lost = compare(one.values())
            paired_actions = [a for a in menu if a.example != -1]
            same_route = defaultdict(list)
            for a in paired_actions:
                same_route[a.route].append(one[a])
            demo = [compare(block) for block in same_route.values()]
            # Extending a causal history cannot turn a branch with no feasible
            # continuation into an observed target. Enumerate all suffixes.
            after = {v.target for v in reach.values()}
            paired_after = {reach[a].all_paired_target for a in paired_actions}
            future = [s.following for s in one.values() if s.following]
            opts = [frozenset(book.menu(s.context)) for s in future]
            row = {
                "roots": 1,
                "direct_root": int(rec.direct_id),
                "both_direct": int(
                    rec.direct_id
                    and any(s.response and s.response.direct_id for s in one.values())
                ),
                "annotated": int(bool(book.skills[rec.case])),
                "legal": int(bool(menu)),
                "choices": int(len(menu) > 1),
                "routes": int(len({a.route for a in menu}) > 1),
                "examples": int(bool(paired_actions)),
                "check": int(oracle.check),
                "target": int(oracle.target),
                "paired": int(oracle.all_paired_target),
                "success": int(oracle.success),
                "different": int(diff),
                "opposite": int(mixed),
                "loss": int(lost),
                "demo_different": int(any(x for x, y, z in demo)),
                "demo_opposite": int(any(y for x, y, z in demo)),
                "demo_loss": int(any(z for x, y, z in demo)),
                "forced_target": int(len(after) > 1),
                "forced_pair": int(len(paired_after) > 1),
                "changed_next": int(len(set(opts)) > 1),
                "continued": int(bool(future)),
                "followup_choice": int(any(len(x) > 1 for x in opts)),
                "actual_play": int(any(s.cue_seen for s in one.values())),
                "different_day": int(
                    any(s.response and s.response.day > rec.day for s in one.values())
                ),
                "cross": int(
                    any(
                        s.response and book.rank[s.response.case] > book.rank[rec.case]
                        for s in one.values()
                    )
                ),
                "history_opportunity": int(
                    any(book.role(ctx, a) == "successful" for a in menu)
                ),
                "old_day": int(
                    any(
                        book.role(ctx, a) == "successful"
                        and any(
                            e.case == a.example and e.day < rec.day and e.grade
                            for e in env.events
                        )
                        for a in menu
                    )
                ),
            }
            counts.update(row)
            graphs[gid].update(row)
            for name, v in row.items():
                if v:
                    ids["unique_" + name].add(signature)
                    ids["users_" + name].add(task.row)
                    ids["goals_" + name].add(gid)
            outcomes = {}
            for name, fn in policies.items():
                path = env.play(state, fn)
                vals = stats_for(book, path, rec)
                if vals["paired"] > row["paired"] or vals["target"] > row["target"]:
                    raise RuntimeError("Invalid bound")
                metrics[name].update(vals)
                outcomes[name] = path
            tasks.append(
                dict(
                    graph=task.graph,
                    row=task.row,
                    case=rec.case,
                    tick=rec.tick,
                    **row,
                    **{
                        k + "_paired": stats_for(book, v, rec)["paired"]
                        for k, v in outcomes.items()
                    },
                )
            )
            if menu:
                examples.append(
                    {
                        "graph": task.graph,
                        "row": task.row,
                        "case": rec.case,
                        "tick": rec.tick,
                        "context": asdict(ctx),
                        "flags": row,
                        "forks": [
                            {"step": asdict(step), "reachable": asdict(reach[a])}
                            for a, step in one.items()
                        ],
                        "paths": {
                            k: [asdict(s) for s in path] for k, path in outcomes.items()
                        },
                    }
                )
    bound = sum(hidden_bound(group) for group in groups.values())
    if (
        not max((row["paired"] for row in metrics.values()), default=0)
        <= bound
        <= counts["paired"]
    ):
        raise RuntimeError("Invalid information bound")
    counts.update(
        paired_bound=bound,
        shared_prefixes=sum(len(s) > 1 for s in groups.values()),
        shared_choices=sum(
            len(s) > 1 and len(s[0][0].book.menu(s[0][1].context)) > 1
            for s in groups.values()
        ),
        matched_feedback=sum(
            len(m) == 2 and len(menu_rows[k]) >= 2 for k, m in menus.items()
        ),
        matched_live=sum(
            len(m) == 2 and all(m.values()) and m[0] != m[1] and len(menu_rows[k]) >= 2
            for k, m in menus.items()
        ),
    )
    counts.update({k: len(v) for k, v in ids.items()})
    folder = out / (split + "_" + panel)
    folder.mkdir(parents=True, exist_ok=True)
    witnesses = []
    for graph, students in pooled.items():
        best, plan = joint(students)
        if (
            sum(s.play(contingent(plan, fixed("course")))["paired"] for s in students)
            != best
        ):
            raise RuntimeError("Conditional plan failed replay")
        counts["session_bound"] += best
    if (
        not max((x["paired"] for x in classroom.values()), default=0)
        <= counts["session_bound"]
        <= counts["session_max"]
    ):
        raise RuntimeError("Invalid course history bound")
    for (kind, graph), rows in sorted(certificates.items()):
        witness = compatible([r[0] for r in rows])
        counts[kind + "_graphs"] += 1
        counts[kind + "_conflicts"] += int(witness is None)
        maximum = sum(r[1] for r in rows)
        upper = maximum - int(witness is None)

        def replay_value(order, rows=rows):
            policy = ranked(order)
            result = 0
            for options, value, env, state in rows:
                v = (
                    env.play(policy)
                    if state is None
                    else stats_for(env.book, env.play(state, policy), env.events[0])
                )
                result += v["paired"]
            return result

        if witness is not None:
            lower = replay_value(witness)
        else:
            lower = replay_value(())
            for i in range(len(rows)):
                order = compatible([r[0] for j, r in enumerate(rows) if i != j])
                if order is not None:
                    lower = max(lower, replay_value(order))
                if lower == upper:
                    break
        if lower > upper or (witness is not None and lower != maximum):
            raise RuntimeError("Invalid priority witness")
        counts[kind + "_static_lower"] += lower
        counts[kind + "_static_upper"] += upper
        witnesses.append(
            {
                "kind": kind,
                "graph": graph,
                "units": len(rows),
                "maximum": maximum,
                "lower": lower,
                "upper": upper,
                "order": None
                if witness is None
                else [[case, asdict(a)] for case, a in witness],
            }
        )
    (folder / "orders.json").write_text(
        json.dumps(witnesses, sort_keys=True, ensure_ascii=False)
    )
    csv_file(folder / "roots.csv", tasks)
    # Save only course-local handles for checking matched, nonterminal transitions.
    contrasts = []
    for (graph, ctx, action, q), m in menus.items():
        if (
            len(m) == 2
            and all(m.values())
            and m[0] != m[1]
            and len(menu_rows[graph, ctx, action, q]) >= 2
        ):
            contrasts.append(
                {
                    "graph": graph,
                    "context": asdict(ctx),
                    "action": asdict(action),
                    "check": q,
                    "wrong": [asdict(a) for a in sorted(m[0])],
                    "right": [asdict(a) for a in sorted(m[1])],
                }
            )
    (folder / "contrasts.json").write_text(
        json.dumps(contrasts, default=sorted, ensure_ascii=False, sort_keys=True)
    )
    (folder / "forks.json").write_text(
        json.dumps(examples, default=sorted, sort_keys=True, ensure_ascii=False)
    )
    return (
        dict(split=split, panel=panel, **counts),
        [dict(split=split, panel=panel, policy=k, **v) for k, v in metrics.items()],
        graphs,
        [dict(split=split, panel=panel, policy=k, **v) for k, v in classroom.items()],
    )


def run(folder, splits):
    data = load(folder, "catalog")
    library = books(data)
    training = list(courses(data, library, load(folder, "development")))
    table = train(training)
    plans = learned_plans(training)
    out = folder / "reports"
    out.mkdir(exist_ok=True)
    totals = []
    policies = []
    sessions = []
    goals = {
        k: {"tid": k, "goal": t["goal"], "subject": t["public"]["subject"]}
        for k, t in bank().items()
    }
    for v in goals.values():
        v["graphs"] = sum(g["panel"] == v["tid"] for g in data["graphs"].values())
    for split in splits:
        part = load(folder, split)
        for panel in ("original", "course"):
            info, rows, gs, ss = split_audit(
                data, library, part, split, panel, table, plans, out
            )
            totals.append({**part["stats"], **info})
            policies.extend(rows)
            sessions.extend(ss)
            if panel == "original":
                for k, v in goals.items():
                    for name in (
                        "roots",
                        "legal",
                        "check",
                        "target",
                        "paired",
                        "different",
                        "forced_target",
                    ):
                        v[split + "_" + name] = gs[k][name]
    fields = dict.fromkeys((k for row in totals for k in row), 0)
    csv_file(out / "summary.csv", [{**fields, **row} for row in totals])
    csv_file(out / "sessions.csv", sessions)
    csv_file(out / "policies.csv", policies)
    csv_file(out / "goals.csv", list(goals.values()))
    linked_audit(data, folder, splits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--splits",
        nargs="+",
        default=["development", "validation", "fresh", "holdout", "replication"],
    )
    args = p.parse_args()
    run(args.folder, args.splits)
