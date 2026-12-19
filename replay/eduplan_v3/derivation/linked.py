"""Exhaustive agenda joins on shared assessed questions. Each is opened once."""

from itertools import combinations

from .core import Module


def joined(units):
    for a, b in combinations(units, 2):
        if a.course != b.course or not set(a.cases).intersection(b.cases):
            continue
        past = (set(a.past) | set(b.past)) - set(a.cases) - set(b.cases)
        yield Module(
            a.name + " + " + b.name,
            a.course,
            tuple(sorted(past)),
            tuple(dict.fromkeys(a.rules + b.rules)),
        )


def trial(head, tasks, prior, books, labels, spec, reports, examples):
    """One fitted model per revealed history. No fitting on a new paper."""
    from collections import Counter, defaultdict
    from dataclasses import asdict
    from functools import lru_cache

    from .casebook import library
    from .core import Graph
    from .plan import Planner
    from .session import Teacher, replay, stats

    methods = (
        "catalog",
        "fixed",
        "defer",
        "greedy",
        "myopic",
        "two",
        "adaptive",
        "recent",
    )
    papers = [t.marks for t in library(prior)]
    grouped = defaultdict(list)
    for t in library(tasks):
        grouped[t.request, tuple(sorted(t.old))].append(t)

    @lru_cache(1)
    def recent(request, history):
        return Planner(Graph(request, history), papers=papers)

    totals = defaultdict(Counter)
    for (req, old), group in grouped.items():
        g = req.module.course
        p = Planner(Graph(req, old), papers=papers)
        for t in group:
            outcomes = {}
            for method in methods:

                def get_policy(request, history, p=p, old=old):
                    if history == old:
                        return p
                    return recent(request, history)

                teacher = Teacher(
                    labels[g],
                    spec,
                    get_policy,
                    "adaptive" if method == "recent" else method,
                    last_only=method == "recent",
                )
                trace = replay(t, teacher, books[g], labels[g], spec)
                row = stats(trace)
                # The last outcome need not be in support to make a choice.
                remaining = papers
                for x in trace[:-1]:
                    j = req.cases.index(x.move.case)
                    remaining = [r for r in remaining if r[j] == x.mark]
                row["unseen"] = int(not remaining)
                row["score"] = row["supported"]
                totals[method].update(row)
                reports["_people"][head["panel"], head["cohort"], "linked", t.owner][
                    method
                ] += row["score"]
                outcomes[method] = (row["score"], trace)

            for base in ("myopic", "defer", "recent"):
                val, trace = outcomes["adaptive"]
                b, control = outcomes[base]
                if val == b:
                    continue
                name = "/".join((*head.values(), base, "win" if val > b else "loss"))
                if name not in examples:
                    examples[name] = {
                        "past": old,
                        "cases": req.cases,
                        "marks": t.marks,
                        "waves": t.waves,
                        "adaptive": [asdict(x) for x in trace],
                        "baseline": [asdict(x) for x in control],
                    }
        p.release()
    recent.cache_clear()
    for method, row in totals.items():
        reports["policies"].append(
            {**head, "variant": "linked", "policy": method, **row}
        )
