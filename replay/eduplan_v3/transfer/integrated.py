"""Exploratory check: one ledger across all assessed chapters in a course."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict

from ..curriculum.audit import csv_file
from ..pathway.source import digest
from ..portfolio.source import load
from .core import Record, Replay, Syllabus
from .experiment import Task, fixed
from .priority import compatible, menu_policy, ranked
from .trajectory import Course, contingent, joint


def integrate(data):
    groups = defaultdict(list)
    for k, g in data["graphs"].items():
        if g["panel"] == "course":
            groups[g["course"], g["subject"]].append((g["end"], k))
    library = {}
    lookup = {}
    for group, parts in groups.items():
        k = digest(group)
        order = []
        materials = {}
        nodes = {}
        skills = {}
        # Each item is owned by its unique assessment chapter. Upstream
        # appearances of the same item in other goals are references only.
        for u, key in sorted(parts):
            g = data["graphs"][key]
            materials[str(u)] = g["materials"][str(u)]
            local = {}
            for h in g["order"]:
                if h in g["focus"]:
                    if h in nodes or g["nodes"][h][0] != u:
                        raise ValueError("Ambiguous assessment location")
                    local[h] = len(order)
                    order.append(h)
                    nodes[h] = g["nodes"][h]
                    skills[h] = g["skills"][h]
            lookup[key] = (k, local)
        spec = {
            "order": order,
            "materials": materials,
            "skills": skills,
            "nodes": nodes,
            "focus": order,
            "end": max(parts)[0],
        }
        library[k] = Syllabus(
            spec, data["materials"], data.get("stems", {}), data["stems_by_key"]
        )
    return library, lookup


def linked(part, library, lookup):
    groups = defaultdict(list)
    for t in part["tracks"]:
        if t["graph"] not in lookup:
            continue
        k, handles = lookup[t["graph"]]
        for stamp, day, items in t["series"]:
            for h, (grade, direct) in items.items():
                if h in handles:
                    groups[k, t["row"]].append(
                        Record(handles[h], grade, stamp, day, direct)
                    )
    for (k, row), events in sorted(groups.items()):
        env = Replay(library[k], sorted(events, key=lambda e: (e.tick, e.case)))
        yield Task(k, row, env, "linked")


def certificate(students, bound, view):
    """Prove the common achievable maximum, or return a certified interval.

    A feasible order matches the individual maxima. Otherwise no common order
    reaches the sum. Look for a witness at that reduced bound and replay it on
    everyone, including the row whose constraints were relaxed.
    """
    constraints = []
    maximum = 0
    for s in students:
        v, options = s.optimum(view)
        maximum += v
        if v:
            constraints.append(options)
    ids = {}
    if view != "fixed":
        constraints = [
            tuple(
                frozenset((ids.setdefault(k, len(ids)), a, None) for k, a, _ in opt)
                for opt in group
            )
            for group in constraints
        ]

    def solve(rows):
        if view == "fixed":
            return compatible(rows)
        result = menu_policy(rows)
        keys = list(ids)
        return None if result is None else tuple((keys[i], a) for i, a in result)

    witness = solve(constraints)
    if witness is not None:
        choose = ranked(witness, view)
        if sum(s.play(choose)["paired"] for s in students) != maximum:
            raise RuntimeError("Priority replay mismatch")
        return maximum, maximum, witness
    upper = min(bound, maximum - 1)
    lower = -1
    for i in range(len(constraints)):
        alt = solve(constraints[:i] + constraints[i + 1 :])
        if alt is None:
            continue
        choose = ranked(alt, view)
        n = sum(s.play(choose)["paired"] for s in students)
        if n > lower:
            lower = n
            witness = alt
        if lower == upper:
            break
    if witness is None:
        witness = ()
        lower = sum(s.play(ranked(witness, view))["paired"] for s in students)
    if lower > upper:
        raise RuntimeError("Invalid order bounds")
    return lower, upper, witness


def linked_audit(data, folder, splits):
    library, lookup = integrate(data)
    development = {}
    policies = []
    totals = []
    views = ("fixed", "menu", "previous", "items")
    for name in dict.fromkeys(["development", *splits]):
        pools = defaultdict(list)
        stats = Counter(
            tracks=0, errors=0, tied=0, maximum=0, full=0, conflicts=0, informative=0
        )
        scores = defaultdict(Counter)
        users = set()
        witnesses = []
        for t in linked(load(folder, name), library, lookup):
            if any(a.tick == b.tick for a, b in zip(t.env.events, t.env.events[1:])):
                stats["tied"] += 1
                continue
            pools[t.graph].append(Course(t.env))
            if any(not e.grade for e in t.env.events):
                users.add(t.row)
        for k, students in pools.items():
            n = sum(s.optimum()[0] for s in students)
            full, plan = joint(students)
            if full != sum(
                s.play(contingent(plan, fixed("course")))["paired"] for s in students
            ):
                raise RuntimeError("Full history witness failed")
            stats.update(
                tracks=len(students),
                maximum=n,
                full=full,
                informative=int(bool(n)),
                errors=sum(not e.grade for s in students for e in s.events),
            )
            lo, hi, witness = certificate(students, full, "fixed")
            stats["conflicts"] += int(hi < n)
            row = {"graph": k, "maximum": n, "full": full}
            for view in views:
                if view == "fixed" or lo == n:
                    low, high = lo, hi
                else:
                    low, high, _ = certificate(students, full, view)
                row[view + "_lower"] = low
                row[view + "_upper"] = high
                stats[view + "_lower"] += low
                stats[view + "_upper"] += high
            if row["previous_upper"] < n and full == n:
                # Exploratory minimum number of preceding visible attempts.
                for depth in range(2, max(len(s.events) for s in students) + 1):
                    if certificate(students, full, depth)[0] == full:
                        row["suffix_sufficient"] = depth
                        break
            if n:
                witnesses.append(
                    {**row, "order": [[case, asdict(a)] for case, a in witness]}
                )
            if name == "development":
                development[k] = witness, plan
            frozen, learned = development.get(k, ((), {}))
            order = ranked(frozen)
            agents = {m: fixed(m) for m in ("course", "memory", "direct", "capacity")}
            agents.update(frozen=order, contingent=contingent(learned, order))
            for label, fn in agents.items():
                results = [s.play(fn) for s in students]
                if sum(x["paired"] for x in results) > full:
                    raise RuntimeError("Exceeds shared information bound")
                for x in results:
                    scores[label].update(x)
        if name not in splits:
            continue
        out = folder / "reports"
        (out / (name + "_linked.json")).write_text(
            json.dumps(witnesses, ensure_ascii=False, sort_keys=True)
        )
        totals.append({"split": name, "users_with_errors": len(users), **stats})
        for label, row in scores.items():
            # The linked ledger has no unique terminal chapter.
            del row["target"], row["paired_target"]
            policies.append({"split": name, "policy": label, **row})
    csv_file(folder / "reports/linked.csv", totals)
    csv_file(folder / "reports/linked_policies.csv", policies)
