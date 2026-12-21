"""Compile live work into alternative calculations in the teacher's own plan."""

from .calculations import Slot, evaluate, leaves, render, replace
from .workshop_actor import inspect_card
from .workshop_math import X, amount, expression, traceable, transform


def downstream(plan, source):
    """Substitute x in downstream computations. Never replace x by its answer."""
    depends = {source}
    terms = {}
    for k, node in enumerate(plan.nodes):
        if k == source:
            terms[Slot(k)] = X
            continue
        if not depends.intersection(plan.parents[k]):
            terms[Slot(k)] = node.stated
            continue
        depends.add(k)
        tree = replace(node.tree, terms)
        terms[Slot(k)] = tree
        if list(leaves(tree)).count(X) != 1:
            continue
        try:
            transform(tree)
        except (ZeroDivisionError, ValueError):
            continue
        if evaluate(tree, {0: plan.nodes[source].stated}) != node.stated:
            raise ValueError("Teacher's own plan is inconsistent")
        if source not in plan.parents[k]:
            yield k, tree


def disclosed(plan, view, case, now, opened):
    """A completed method closes a goal. A matching amount alone is insufficient."""
    from .workshop_public import visible

    seen = visible(view["draft"])
    for u, batch in enumerate(view["rounds"][:now], 1):
        row = next(r for r in batch if r["case"] == case)
        seen.extend(visible(row["history"][-1][0]))
        seen.extend(w for w in row["work"] if (u, w["id"]) in opened)
    done = set()
    for w in seen:
        tree = expression(w["calculation"])
        try:
            if evaluate(tree) != amount(w["claimed"]):
                continue
            matches = [k for k in range(len(plan.nodes)) if traceable(tree, plan, k)]
            if len(matches) == 1:
                done.add(matches[0])
        except (ValueError, ZeroDivisionError):
            continue
    return done


def extend(pool, plan, public, done):
    """A subtotal can be used inside a later question without a new numeric guess."""
    seen = set()
    for item in pool:
        if item["target"] not in done:
            yield item
        k = item["source"]
        c = item["claim"]
        if k < 0 or (k, c["turn"], c["index"]) in seen:
            continue
        seen.add((k, c["turn"], c["index"]))
        receipt = public["rounds"][c["turn"] - 1][0]["work"]
        for b, tree in downstream(plan, k):
            if b in done:
                continue
            material = {
                **item["material"],
                "next": render(tree).replace("[1]", "x"),
                "value": str(plan.nodes[b].stated),
            }
            if inspect_card(material, receipt) == "ready":
                yield {**item, "target": b, "material": material}
