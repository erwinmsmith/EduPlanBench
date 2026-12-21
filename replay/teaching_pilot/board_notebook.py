"""Teach a named objective from the learner's own accumulated work.

Use the named goal. Retrieve a supported source from the learner's work.
A proposed role can resolve ambiguity, including an apparent change of method.
No reference solution is present.
"""

from dataclasses import asdict

from .board_actor import RETRACT, Claim, options, select, update
from .calculations import clean, evaluate, literal, render
from .workshop_actor import inspect_card
from .workshop_math import amount, expression, full_setup, method, subtotal


def remember(plan, archive, row, t):
    """Retain explicit subtotals, including ones without their own lesson node."""
    for hit in RETRACT.finditer(clean(row["history"][-1][1])):
        for key, (claim, _) in list(archive.items()):
            if literal(hit[1]) == amount(claim.reported):
                del archive[key]
    for work in row["work"]:
        tree = expression(work["calculation"])
        try:
            value = evaluate(tree)
        except ArithmeticError:
            continue
        move = "use" if value == amount(work["claimed"]) else "recalculate"
        claim = Claim(t, work["id"], work["sentence"], work["claimed"], move)
        for b, node in enumerate(plan.nodes):
            f = subtotal(tree, full_setup(plan, b))
            if f is None:
                continue
            material = {
                "id": claim.index,
                "check": render(tree),
                "move": move,
                "ask": "Use the checked quantity to solve the connected exercise.",
                "next": render(f).replace("[1]", "x"),
                "value": str(node.stated),
            }
            if inspect_card(material, row["work"]) == "ready":
                archive[b, method(tree)] = (claim, material)


def notebook(plan, view, proposals, policy):
    """One active objective per learner. A new decision supersedes the previous one."""
    memory = {}
    archive = {}
    objectives = {}
    issued = set()
    log = []
    for t, batch in enumerate(view["rounds"], 1):
        for row in batch:
            i = row["case"]
            state = memory.setdefault(i, ({}, set(), set()))
            update(
                plan,
                state,
                {"draft": view["draft"], "problem": view["problem"], **row},
                t,
                reading=proposals.get((t, i), {}).get("intent"),
                require_role=True,
            )
            remember(plan, archive.setdefault(i, {}), row, t)
            if (t, i) in proposals:
                decision = proposals[t, i]["intent"]
                if decision is None:
                    objectives.pop(i, None)
                else:
                    objectives[i] = (t, decision["target"])
        recent = policy == "snapshot"
        pool = [
            v
            for v in options(plan, view, memory, issued, t, recent)
            if v["activity"] == "apply"
        ]
        for row in batch:
            i = row["case"]
            for (b, _), (claim, material) in archive[i].items():
                if (
                    (recent and claim.turn != t)
                    or b in memory[i][1]
                    or (i, b) in issued
                ):
                    continue
                pool.append(
                    {
                        "activity": "apply",
                        "claim": asdict(claim),
                        "case": i,
                        "target": b,
                        "source": -1,
                        "leaves": row["end"],
                        "material": material,
                    }
                )
        offers = []
        for row in batch:
            i = row["case"]
            if i not in objectives:
                continue
            turn, goal = objectives[i]
            own = [v for v in pool if v["case"] == i]
            if not own:
                continue
            if policy == "curriculum":
                goal = min(v["target"] for v in own)
            possible = [v for v in own if v["target"] == goal]
            if not possible:
                continue
            # Same deterministic retrieval, irrespective of the goal selection policy.
            v = min(possible, key=lambda v: (-v["claim"]["turn"], v["claim"]["index"]))
            offers.append(
                {
                    **v,
                    "id": len(offers),
                    "assigned": turn,
                    "targets": sorted({a["target"] for a in own}),
                    "sources": len(
                        {(a["claim"]["turn"], a["claim"]["index"]) for a in possible}
                    ),
                }
            )
        pick = select(offers, "due")
        choice = offers[pick] if pick is not None else None
        if choice:
            issued.add((choice["case"], choice["target"]))
            objectives.pop(choice["case"])
        log.append({"chosen": choice, "count": len(offers), "retrieval": policy})
    return log
