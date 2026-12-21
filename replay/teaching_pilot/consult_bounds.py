"""Exact lesson scripts for paired review and application on archived work."""

import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from .calculations import render
from .consult_actor import form
from .consult_policy import bind, policy, signals
from .consult_study import schedule
from .workshop_actor import inspect_card
from .workshop_math import full_setup
from .workshop_public import calculations, visible
from .workshop_records import check, timeline


@dataclass(frozen=True, order=True)
class Link:
    lesson: int
    case: int
    turn: int
    index: int
    review: str
    target: int
    method: tuple

    @property
    def goal(self):
        return self.lesson, self.case, self.target


def links(topic, lesson):
    """Private exercise windows. Later work can close an earlier opportunity."""
    frames = timeline(topic)
    result = [set() for _ in range(max((len(c.steps) for c in topic.cases), default=0))]
    for t, row in frames.items():
        for x in row:
            if x.move == "rebuild" or x.turn >= t:
                continue
            text = topic.cases[x.case].record.turns[x.turn - 1][1]
            setup = x.partial or full_setup(topic.lesson, x.start)
            card = {
                "id": x.index,
                "move": x.move,
                "check": render(setup),
                "next": render(x.program).replace("[1]", "x"),
                "ask": "Apply your checked calculation.",
                "value": str(topic.lesson.nodes[x.target].stated),
            }
            if inspect_card(card, visible(text)) != "ready":
                continue
            hit, _ = check(topic, row, {"case": x.case, "turn": x.turn, "card": card})
            if hit is None or hit.edge != x.edge:
                continue
            op = calculations(text)[x.index][1].tree[0]
            result[t - 1].add(
                Link(
                    lesson,
                    x.case,
                    x.turn,
                    x.index,
                    op,
                    x.target,
                    form(card),
                )
            )
    return result


def sections(topics, ids, scenarios):
    """Every section follows the same problem list with alternate archived replies."""
    sessions = [links(topics[j], j) for j in ids]
    length = max(map(len, sessions))
    groups = []
    for roster, _ in scenarios:
        rows = [set() for _ in range(length)]
        for i, course in zip(roster, sessions, strict=True):
            for t, row in enumerate(course):
                rows[t].update(x for x in row if x.case == i)
        groups.append(rows)
    return groups


def freeze(obj):
    if isinstance(obj, (tuple, list)):
        return tuple(map(freeze, obj))
    return obj


def inventory(paths):
    """A common multiset of periods. Review topics and all ordering stay free."""
    stock = Counter()
    for path in paths:
        stock |= Counter(
            ("review",) if e["action"][0] == "review" else freeze(e["action"])
            for e in path
        )
    return [{"action": k, "copies": v} for k, v in sorted(stock.items())]


def verify(groups, certificate):
    """Recheck archived availability, personal dependencies and preparation costs."""
    by_section = []
    for rows, path in zip(groups, certificate["paths"], strict=True):
        done = set()
        last = 0
        reviewed = {}
        for event in path:
            t = event["turn"]
            if not last < t <= len(rows):
                raise ValueError("Invalid time")
            last = t
            action = freeze(event["action"])
            if action[0] == "review":
                if (
                    event["items"]
                    or len(action) != 2
                    or action[1] not in {"+", "-", "*", "/"}
                ):
                    raise ValueError("Invalid review")
                reviewed[action[1]] = t
                continue
            if not event["items"]:
                raise ValueError("Missing participants")
            students = set()
            for item in event["items"]:
                x = Link(**{**item, "method": freeze(item["method"])})
                if action != ("teach", x.method) or x not in rows[t - 1]:
                    raise ValueError("Unsupported application")
                if not x.turn <= reviewed.get(x.review, 0) < t:
                    raise ValueError("Missing prior review")
                if x.goal in done or x.goal[:2] in students:
                    raise ValueError("Duplicate delivery")
                students.add(x.goal[:2])
                done.add(x.goal)
        by_section.append(len(done))
    stock = inventory(certificate["paths"])
    if json.dumps(stock, sort_keys=True) != json.dumps(
        certificate["stock"], sort_keys=True
    ):
        raise ValueError("Incorrect stock")
    if sum(x["copies"] for x in stock) != certificate["pages"]:
        raise ValueError("Incorrect number of pages")
    if certificate["mode"] in ("prepared", "prepared_feedback") and certificate[
        "pages"
    ] > max(map(len, groups), default=0):
        raise ValueError("Excess material")
    if by_section != certificate["scores"] or sum(by_section) != certificate["count"]:
        raise ValueError("Incorrect score")


def solve(groups, *, mode="free", caps=None, workers=1, seconds=None, responses=None):
    """Find free optima, best common multiset, or minimum pages to tie free."""
    from ortools.sat.python import cp_model

    if mode not in ("free", "prepared", "match", "feedback", "prepared_feedback"):
        raise ValueError(mode)
    if mode != "free" and (caps is None or len(caps) != len(groups)):
        raise ValueError("Missing individual optima")
    conditional = mode in ("feedback", "prepared_feedback")
    length = max(map(len, groups), default=0)
    model = cp_model.CpModel()

    def bit():
        return model.new_bool_var("")

    teach = {}
    marks = {}
    events = {}

    for j, rows in enumerate(groups):
        acts = defaultdict(set)
        for t, row in enumerate(rows, 1):
            for x in row:
                acts[t].add(("teach", x.method))
                for u in range(x.turn, t):
                    acts[u].add(("review", x.review))
        if conditional:
            for t, row in enumerate(responses[j], 1):
                for op in row:
                    acts[t].add(("review", op))
        claims = defaultdict(list)
        learners = defaultdict(list)
        for t in sorted(acts):
            moves = []
            for a in sorted(acts[t]):
                y = events[j, t, a] = bit()
                moves.append(y)
            model.add_at_most_one(moves)
        for t, row in enumerate(rows, 1):
            for x in sorted(row):
                z = marks[j, t, x] = bit()
                y = events[j, t, ("teach", x.method)]
                model.add_implication(z, y)
                model.add_bool_or(
                    [events[j, u, ("review", x.review)] for u in range(x.turn, t)]
                ).only_enforce_if(z)
                teach.setdefault((j, t, x.method), []).append(z)
                claims[x.goal].append(z)
                learners[t, x.goal[:2]].append(z)
        for vs in [*claims.values(), *learners.values()]:
            model.add_at_most_one(vs)
    for (j, t, m), vs in teach.items():
        model.add_bool_or(vs).only_enforce_if(events[j, t, ("teach", m)])
    if conditional:
        bind(model, events, marks, responses)
    if mode == "feedback":
        for j, top in enumerate(caps):
            model.add(sum(v for (r, t, x), v in marks.items() if r == j) <= top)
    elif mode != "free":
        stock = defaultdict(lambda: defaultdict(list))
        for (j, t, a), v in events.items():
            label = ("review",) if a[0] == "review" else a
            stock[label][j].append(v)
        pages = []
        for byroom in stock.values():
            copies = model.new_int_var(0, length, "")
            pages.append(copies)
            for vs in byroom.values():
                model.add(sum(vs) <= copies)
        if mode in ("prepared", "prepared_feedback"):
            model.add(sum(pages) <= length)
        for j, top in enumerate(caps):
            score = sum(v for (r, t, x), v in marks.items() if r == j)
            model.add(score == top if mode == "match" else score <= top)
    if mode == "match":
        model.minimize(sum(pages))
    else:
        model.maximize(sum(marks.values()))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = workers
    if seconds is not None:
        solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE) or (
        mode == "free" and status != cp_model.OPTIMAL
    ):
        raise RuntimeError(solver.status_name(status))
    paths = [[] for _ in groups]
    for (j, t, a), v in events.items():
        if solver.value(v):
            items = [
                asdict(x)
                for x in sorted(groups[j][t - 1])
                if solver.value(marks[j, t, x])
            ]
            paths[j].append({"turn": t, "action": a, "items": items})
    scores = [sum(len(e["items"]) for e in path) for path in paths]
    stock = inventory(paths)
    result = {
        "mode": mode,
        "scores": scores,
        "count": sum(scores),
        "stock": stock,
        "pages": sum(x["copies"] for x in stock),
        "paths": paths,
        "bound": round(solver.best_objective_bound),
        "optimal": status == cp_model.OPTIMAL,
    }
    verify(groups, result)
    objective = result["pages"] if mode == "match" else result["count"]
    if result["optimal"] and objective != result["bound"]:
        raise ValueError("Inconsistent objective")
    if mode == "match" and scores != caps:
        raise ValueError("Missed an optimum")
    if conditional:
        table, forks = policy(responses, result)
        result.update(nodes=len(table), branches=forks)
    return result


def feedback(topics, ids, scenarios, groups, free, workers, seconds, mode="feedback"):
    responses = signals(topics, ids, scenarios, len(groups[0]))
    return solve(
        groups,
        mode=mode,
        caps=free["scores"],
        workers=workers,
        seconds=seconds,
        responses=responses,
    )


def partition_bound(groups, caps, workers, seconds=None):
    """Let disjoint small subproblems prepare independently.

    A common preparation is feasible in every block. Summed upper bounds
    remain valid for the original problem regardless of partition or timeout.
    """
    blocks = []
    stride = max(1, len(groups) // 3)
    for start in range(stride):
        indices = list(range(start, len(groups), stride))
        room = [groups[j] for j in indices]
        upper = [caps[j] for j in indices]
        result = solve(
            room, mode="prepared", caps=upper, workers=workers, seconds=seconds
        )
        blocks.append({"indices": indices, "certificate": result})
    return blocks


def tighten(item, row, groups, workers, seconds=None):
    limit = min(item["prepared"]["bound"], item["free"]["count"])
    if not item["prepared"]["optimal"] and len(groups) >= 6:
        blocks = partition_bound(groups, item["free"]["scores"], workers, seconds)
        item["relaxation"] = blocks
        limit = min(limit, sum(b["certificate"]["bound"] for b in blocks))
    row["prepared"]["upper"] = limit
    lower = item["match"]["bound"]
    if limit < item["free"]["count"]:
        lower = max(lower, row["periods"] + 1)
    row["match"]["lower"] = lower
    if limit < item["prepared"]["count"] or lower > item["match"]["pages"]:
        raise ValueError("Inconsistent bounds")


def study(topics, out, workers=1, seconds=None, *, rooms=None):
    summary = {"bank": len(topics), "courses": {}}
    for op, ids, scenarios in schedule(topics, rooms):
        groups = sections(topics, ids, scenarios)
        free = solve(groups, workers=workers)
        item = {"ids": ids, "scenarios": scenarios, "free": free}
        row = {
            "questions": len(ids),
            "cases": sum(len(topics[j].cases) for j in ids),
            "sections": len(groups),
            "periods": len(groups[0]),
            "free": free["count"],
        }
        for mode in ["prepared", "match"]:
            cert = solve(
                groups, mode=mode, caps=free["scores"], workers=workers, seconds=seconds
            )
            item[mode] = cert
            row[mode] = {k: cert[k] for k in ("count", "pages", "bound", "optimal")}
        tighten(item, row, groups, workers, seconds)
        for mode in (
            ["feedback", "prepared_feedback"] if rooms is not None else ["feedback"]
        ):
            item[mode] = feedback(
                topics, ids, scenarios, groups, free, workers, seconds, mode
            )
            row[mode] = {
                k: item[mode][k]
                for k in ("count", "bound", "optimal", "nodes", "branches")
            }
            if mode == "prepared_feedback":
                row[mode]["upper"] = min(
                    item[mode]["bound"],
                    row["prepared"]["upper"],
                    item["feedback"]["bound"],
                )
        with gzip.open(out / f"certificate-{ord(op)}.json.gz", "wt") as f:
            json.dump(item, f)
        summary["courses"][op] = row
        print(op, row, flush=True)
        (out / "bounds.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
