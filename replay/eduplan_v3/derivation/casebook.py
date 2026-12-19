"""Exact policy certificates for teaching from an intact worked-case library."""

from collections import Counter, defaultdict
from itertools import combinations

from .core import Graph
from .plan import Planner, members


def pattern(old):
    return "".join(str(y) for i, y in old)


def library(tasks):
    return [t for t in tasks if t.request.cases == t.request.module.cases]


def play(planner, method, marks):
    choose = planner.decision(method)
    s = planner.start
    score = 0
    for _ in marks:
        j = choose(s)
        if not planner.left(s) & (1 << j):
            raise ValueError("Question repeated")
        score += int(
            bool(planner.eligible(*s) & (1 << j)) and (planner.attempts or marks[j])
        )
        s = planner.advance(s, j, marks[j])
    return score


def roots(p):
    return tuple(p.graph.ids[j] for j in p.solve(p.start, "adaptive")[1])


def tree(p, s=None):
    """Save all optimal alternatives and the played branches of one optimal plan."""
    if s is None:
        s = p.start
    if not p.left(s):
        return None
    ids = p.graph.ids
    best, js = p.solve(s, "adaptive")
    choose = js[0]
    actions = [
        {
            "case": ids[j],
            "now": p.gain(s, j),
            "total": p.value(s, j, lambda q: p.solve(q, "adaptive")[0]),
        }
        for j in members(p.left(s))
    ]
    return {
        "papers": p.mass(*s[:2]),
        "best": best,
        "options": actions,
        "chosen": ids[choose],
        "branches": {
            str(int(bool(q[0] & (1 << choose)))): tree(p, q)
            for q in p.branches(s, choose)
        },
    }


def shared_suffix(a, b):
    if a.request != b.request or tuple(x.shape for x in a.history) != tuple(
        x.shape for x in b.history
    ):
        return 0
    count = 0
    for x, y in zip(reversed(a.history), reversed(b.history), strict=True):
        if x != y:
            break
        count += 1
    return count


def certify(head, tasks, reports, examples):
    pool = library(tasks)
    complete = [t for t in pool if t.request.past == t.request.module.past]
    groups = defaultdict(list)
    for t in complete:
        groups[tuple(sorted(t.old))].append(t)
    scored = {}
    openings = {}
    result = dict(
        **head, papers=len(pool), full_history=len(complete), patterns=len(groups)
    )
    for old, group in sorted(groups.items()):
        req = group[0].request
        for source, work in (("common", pool), ("personal", group)):
            papers = [t.marks for t in work]
            p = Planner(Graph(req, old), papers=papers)
            vals = p.optima()
            traces = {k: tuple(play(p, k, r) for r in papers) for k in vals}
            if {k: sum(x) for k, x in traces.items()} != vals:
                raise RuntimeError("Exact totals disagree with live choices")
            strict = vals["adaptive"] > max(vals["myopic"], vals["defer"])
            row = dict(
                **head,
                pattern=pattern(old),
                source=source,
                papers=len(papers),
                **vals,
                strict=int(strict),
                roots=roots(p),
            )
            for method in ("defer", "myopic"):
                diffs = [
                    a - b
                    for a, b in zip(traces["adaptive"], traces[method], strict=True)
                ]
                row[method + "_won"] = sum(d > 0 for d in diffs)
                row[method + "_lost"] = sum(d < 0 for d in diffs)
            reports["casebook"].append(row)
            if source == "common":
                scored[old] = row
                openings[old] = [
                    p.value(
                        p.start, i, lambda q, policy=p: policy.solve(q, "adaptive")[0]
                    )
                    for i in p.ids
                ]
                examples["/".join((head["panel"], head["module"], pattern(old)))] = {
                    "past": old,
                    "results": row,
                    "fixed": [req.cases[i] for i in p.fixed(0, 0)[1]],
                    "priority": [req.cases[i] for i in p.priority()[1]],
                    "tree": tree(p),
                }
            p.release()
    pairs = Counter()
    for a, b in combinations(sorted(groups), 2):
        depth = max(shared_suffix(x, y) for x in groups[a] for y in groups[b])
        if not depth:
            continue
        x, y = scored[a], scored[b]
        different = set(x["roots"]).isdisjoint(y["roots"])
        gap = (
            x["adaptive"]
            + y["adaptive"]
            - max(c + d for c, d in zip(openings[a], openings[b], strict=True))
        )
        if different != (gap > 0):
            raise RuntimeError("Inconsistent memory proof")
        joint = different and bool(x["strict"] or y["strict"])
        pairs.update(matched=1, disjoint=int(different), joint=int(joint))
        reports["memory"].append(
            dict(
                **head,
                first=pattern(a),
                second=pattern(b),
                same_recent=depth,
                common_opening_loss=gap,
                first_roots=x["roots"],
                second_roots=y["roots"],
                disjoint=int(different),
                joint=int(joint),
            )
        )
    result.update(
        strict=sum(v["strict"] for v in scored.values()),
        matched=pairs["matched"],
        disjoint=pairs["disjoint"],
        joint=pairs["joint"],
    )
    reports["design"].append(result)
