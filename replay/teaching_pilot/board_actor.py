"""Teacher-side planning and delayed allocation from public work only."""

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .board_goals import propose
from .board_language import identify
from .board_plan import describe, drafting
from .calculations import NUM, Slot, clean, evaluate, leaves, literal, render, replace
from .workshop_actor import Receipts, choice, dump, inspect_card
from .workshop_math import (
    X,
    amount,
    expression,
    full_setup,
    method,
    relation,
    transform,
)

FIGURE = re.compile(r"(?<![\w.])-?" + NUM + r"(?![\d%]|\.\d)")
BREAK = re.compile(r"\n+|(?<=[?!;])\s+|(?<=\.)\s+(?!\d+\.)")
RETRACT = re.compile(
    r"\b(?:not|isn't|instead of|rather than)\s+(-?" + NUM + r")\b", re.IGNORECASE
)


def numbers(text):
    return [literal(m.group()) for m in FIGURE.finditer(clean(text))]


ASSERTION = re.compile(
    r"\b(?:is|are|was|were|has|have|had|get|got|gives|gave|left|remaining|would|needs?|equals?|total|spent|paid|took|costs?)\b",
    re.IGNORECASE,
)


def verbal(reply):
    """Candidate phrases from the response itself. No reference alignment."""
    for j, line in enumerate(BREAK.split(reply)):
        if "=" in line or "?" in line or RETRACT.search(clean(line)):
            continue
        for n, clause in enumerate(
            re.split(r",\s+|\s+(?:but|so|and)\s+", line, flags=re.IGNORECASE)
        ):
            amounts = numbers(clause)
            if len(amounts) == 1:
                yield j, n, amounts[0], clause.strip()


@dataclass(frozen=True)
class Claim:
    turn: int
    index: int
    text: str
    reported: str
    move: str
    clause: int | None = None


def align(plan, work, *, reading=None, require_role=False):
    """Use only operands and relationships derived by the teacher."""
    observed = expression(work["calculation"])
    scores = {}
    for k in range(len(plan.nodes)):
        expected = full_setup(plan, k)
        if method(expected) == method(observed):
            scores[k] = (
                "use"
                if evaluate(observed) == amount(work["claimed"])
                else "recalculate"
            )
        elif Counter(leaves(expected)) == Counter(leaves(observed)):
            scores[k] = "rebuild"
    exact = [k for k, decision in scores.items() if decision != "rebuild"]
    candidates = exact or list(scores)
    # A wrong operator with the same operands can describe a different
    # quantity altogether. Recover its role from this particular submission.
    if require_role and (not exact or len(exact) > 1):
        if (
            not reading
            or reading["work"] != work["id"]
            or reading["source"] not in candidates
        ):
            return None
        candidates = [reading["source"]]
    if len(candidates) == 1:
        return candidates[0], scores[candidates[0]]
    return None


def update(plan, belief, row, t, *, reading=None, require_role=False):
    """Track public, revocable evidence separately for every role play."""
    current, solved, methods = belief
    prompt, reply = row["history"][-1]
    values = plan.run()
    for hit in RETRACT.finditer(clean(reply)):
        for step, claim in list(current.items()):
            if amount(claim.reported) == literal(hit[1]):
                del current[step]
    for text in (prompt, reply) if t > 1 else (row["draft"], prompt, reply):
        for s in clean(text).split("=")[1:]:
            match = re.match(r"\s*(-?" + NUM + r")", s)
            if match and values.count(literal(match[1])) == 1:
                solved.add(values.index(literal(match[1])))
    for val in numbers(prompt):
        if values.count(val) == 1:
            solved.add(values.index(val))
    statements = []
    for w in row["work"]:
        found = align(plan, w, reading=reading, require_role=require_role)
        if found is None:
            continue
        k, move = found
        statements.append((k, Claim(t, w["id"], w["sentence"], w["claimed"], move)))
        if move == "use":
            methods.add(k)
            solved.add(k)
    for k, claim in statements:
        current[k] = claim
    for j, n, val, line in verbal(reply):
        if (
            values.count(val) != 1
            or val in numbers(row["problem"])
            or val in numbers(prompt)
            or not ASSERTION.search(line)
        ):
            continue
        k = values.index(val)
        if k not in current and k not in methods and k not in solved:
            current[k] = Claim(t, j, line, str(val), "justify", n)


def card(plan, source, target, claim, program=None):
    check = render(full_setup(plan, source))
    if program is None:
        return {
            "move": claim.move,
            "check": check,
            "value": str(plan.nodes[source].stated),
        }
    return {
        "id": claim.index,
        "move": claim.move,
        "check": check,
        "ask": "Use the checked quantity to solve the connected exercise.",
        "next": render(program).replace("[1]", "x"),
        "value": str(plan.nodes[target].stated),
    }


def applications(plan, a, b):
    p, k = sorted((a, b))
    if p not in plan.parents[k]:
        return ()
    program = relation(plan, p, k, a)
    if program is None:
        return ()
    try:
        transform(program)
    except (ZeroDivisionError, ValueError):
        return ()
    # Show how an independent sibling subtotal is derived when possible.
    if a == p and not any(p in plan.parents[h] for h in plan.parents[k]):
        table = {Slot(h): full_setup(plan, h) if h != p else X for h in plan.parents[k]}
        expanded = replace(plan.nodes[k].tree, table)
        if expanded != program:
            return (expanded,)
    return (program,)


def options(plan, view, belief, issued, t, latest=False):
    choices = []
    for row in view["rounds"][t - 1]:
        i = row["case"]
        current, solved, methods = belief[i]
        for a, claim in sorted(current.items()):
            if latest and claim.turn != t:
                continue
            targets = []
            if claim.move != "justify":
                for b in range(len(plan.nodes)):
                    if a == b or b in solved or (i, b) in issued:
                        continue
                    for f in applications(plan, a, b):
                        targets.append(("apply", b, card(plan, a, b, claim, f)))
            if (i, a) not in issued and a not in methods and claim.move != "use":
                activity = "justify" if claim.move == "justify" else "repair"
                targets.append((activity, a, card(plan, a, a, claim)))
            for activity, b, material in targets:
                if activity == "apply":
                    batch = view["rounds"][claim.turn - 1]
                    cited = next(r for r in batch if r["case"] == i)
                    if inspect_card(material, cited["work"]) != "ready":
                        continue
                choices.append(
                    {
                        "id": len(choices),
                        "case": i,
                        "claim": asdict(claim),
                        "source": a,
                        "target": b,
                        "activity": activity,
                        "material": material,
                        "latest": row["history"][-1],
                        "leaves": row["end"],
                    }
                )
    return choices


def select(options, policy):
    if not options:
        return None

    def priority(a):
        time = (a["leaves"], a["claim"]["turn"], a["case"])
        order = a["target"], a["source"]
        return (
            a["activity"] != "apply",
            *(order + time if policy == "sequence" else time + order),
        )

    return min(options, key=priority)["id"]


def teach(view, plan, api, policy):
    memory = {}
    issued = set()
    log = []
    language = {}
    for t, batch in enumerate(view["rounds"], 1):
        for row in batch:
            i = row["case"]
            update(
                plan,
                memory.setdefault(i, ({}, set(), set())),
                {"draft": view["draft"], "problem": view["problem"], **row},
                t,
            )
        offers = options(plan, view, memory, issued, t, policy == "latest")
        fresh = {}
        # Cache the same language judgments for every allocation policy.
        # Past scheduling decisions must not change the available readings.
        for v in options(plan, view, memory, set(), t):
            c = v["claim"]
            ref = (v["case"], c["turn"], c["index"], c["clause"])
            if ref not in language:
                fresh[ref] = Claim(**c)
        if fresh:
            language.update(identify(view, plan, fresh, api))
        visible = []
        for item in offers:
            c = item["claim"]
            ref = (item["case"], c["turn"], c["index"], c["clause"])
            role = language.get(ref, {}).get("identified")
            status = (
                "unsure"
                if role is None
                else "agrees"
                if role == item["source"]
                else "conflicts"
            )
            if item["activity"] == "justify" and status != "agrees":
                continue
            visible.append({**item, "id": len(visible), "meaning": status})
        offers = visible
        key = None
        if policy == "flash" and offers:
            prompt = {
                "problem": view["problem"],
                "time": t,
                "teacher_solution": describe(plan),
                "issued": [[i, k + 1] for i, k in sorted(issued)],
                "offers": [
                    {**v, "source": v["source"] + 1, "target": v["target"] + 1}
                    for v in offers
                ],
            }
            [(key, result)] = api.query("schedule", [prompt])
            pick = choice(result, range(len(offers)))
        else:
            pick = select(offers, policy)
        chosen = offers[pick] if pick is not None else None
        if chosen:
            issued.add((chosen["case"], chosen["target"]))
        log.append(
            {
                "key": key,
                "count": len(offers),
                "chosen": chosen,
                "read": [language[k]["receipt"] for k in fresh if k in language],
            }
        )
    return log


def requested(plan, view, proposals, ordered=False):
    """Bind a named teaching decision. Never redirect a failed choice to a valid goal."""
    log = []
    issued = set()
    memory = {}
    agenda = {}
    for t, batch in enumerate(view["rounds"], 1):
        readings = []
        choices = []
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
            current, solved, _ = state
            pending = agenda.setdefault(i, {})
            for a in list(pending):
                if a not in current or current[a].turn == t:
                    del pending[a]
            proposal = proposals.get((t, i))
            if proposal:
                readings.append({"case": i, **proposal})
            intent = proposal and proposal["intent"]
            if intent:
                a = intent["source"]
                work = next(w for w in row["work"] if w["id"] == intent["work"])
                # The semantic choice determines the source, even if operands differ.
                # The teacher may now correct a misconception about the inputs.
                check = full_setup(plan, a)
                original = expression(work["calculation"])
                if method(original) != method(check):
                    move = "rebuild"
                elif evaluate(check) != amount(work["claimed"]):
                    move = "recalculate"
                else:
                    move = "use"
                claim = Claim(t, work["id"], work["sentence"], work["claimed"], move)
                current[a] = claim
                if move == "use":
                    solved.add(a)
                # Audit public alternatives only after the teacher has committed.
                options_by_target = {}
                pending.pop(a, None)
                for b in range(len(plan.nodes)):
                    if a == b or b in solved or (i, b) in issued:
                        continue
                    programs = applications(plan, a, b)
                    if not programs:
                        continue
                    material = card(plan, a, b, claim, programs[0])
                    if inspect_card(material, row["work"]) == "ready":
                        options_by_target[b] = material
                readings[-1]["available"] = list(options_by_target)
                target = (
                    next(iter(options_by_target), None) if ordered else intent["target"]
                )
                if target in options_by_target:
                    pending[a] = (target, options_by_target[target])
            for a, (b, material) in sorted(pending.items()):
                if b not in solved and (i, b) not in issued:
                    choices.append(
                        {
                            "id": len(choices),
                            "case": i,
                            "source": a,
                            "target": b,
                            "claim": asdict(current[a]),
                            "activity": "apply",
                            "material": material,
                            "leaves": row["end"],
                        }
                    )
        pick = select(choices, "due")
        chosen = choices[pick] if pick is not None else None
        if chosen:
            issued.add((chosen["case"], chosen["target"]))
        log.append({"readings": readings, "count": len(choices), "chosen": chosen})
    return log


NOTEBOOKS = ("notebook", "snapshot", "curriculum")
POLICIES = ("goals", "ordered", *NOTEBOOKS)
PROTOTYPE = ("flash", "sequence", "due", "latest")


def run(views, api, stream=None, policies=POLICIES):
    records = []
    for j, (v, (plan, info)) in enumerate(
        zip(views, drafting(views, api), strict=True)
    ):
        proposals = (
            propose(v, plan, api) if set(POLICIES).intersection(policies) else {}
        )
        row = {"outline": info}
        for p in policies:
            if p in NOTEBOOKS:
                from .board_notebook import notebook

                row[p] = notebook(plan, v, proposals, p)
            elif p in ("goals", "ordered"):
                row[p] = requested(plan, v, proposals, ordered=p == "ordered")
            else:
                row[p] = teach(v, plan, api, p)
        if stream:
            print(dump(row), file=stream, flush=True)
            print("Class", j + 1, "calls saved", len(api.cache), flush=True)
        records.append(row)
    return records


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("public", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--calls", type=int, default=0)
    p.add_argument("--include-prototype", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = Receipts(
        args.out / "answers.jsonl",
        sys.stdin.readline().strip() if args.calls > 0 else None,
        args.calls,
    )
    with (args.out / "board.tmp").open("w", encoding="utf-8") as output:
        modes = (*POLICIES, "flash") if args.include_prototype else POLICIES
        run(
            json.loads(args.public.read_text(encoding="utf-8")),
            client,
            output,
            policies=modes,
        )
    (args.out / "board.tmp").replace(args.out / "board.jsonl")
