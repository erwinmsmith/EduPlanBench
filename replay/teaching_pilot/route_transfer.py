"""Freeze all contacts and compare three ways of preparing the same personal lesson."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .board_language import redact
from .route_actor import shape
from .route_examples import MODES, build
from .route_study import save
from .workshop_actor import Receipts, dump, inspect_card
from .workshop_binding import bind_card
from .workshop_math import expression, method, transform
from .workshop_public import groups
from .workshop_records import check, portable, timeline


def packets(topics, views, details, policy="flash"):
    library = {}
    public = []
    private = []
    for j, (topic, view, row) in enumerate(zip(topics, views, details, strict=True)):
        if topic.unit != row["unit"] or view["problem"] != row["problem"]:
            raise ValueError("Mismatched class")
        examples = list(library.values())
        plan = row["outline"]["plan"]
        names = [redact(n["name"]) for n in plan]
        frames = timeline(topic)
        accepted = set()
        for t, e in enumerate(row[policy]["log"], 1):
            s = e["selection"]
            if s is None:
                continue
            for x in s["audience"]:
                i = x["case"]
                claim = x["claim"]
                u = claim["turn"]
                if not 1 <= u <= t:
                    raise ValueError("Invalid citation")
                history = next(z for z in view["rounds"][t - 1] if z["case"] == i)[
                    "history"
                ]
                cited = next(z for z in view["rounds"][u - 1] if z["case"] == i)["work"]
                work = next(w for w in cited if w["id"] == claim["index"])
                public.append(
                    {
                        "examples": examples,
                        "problem": view["problem"],
                        "plan": plan,
                        "work": work,
                        "objective": names[x["target"]],
                        "names": sorted(names),
                        "source": names[x["source"]]
                        if x["source"] >= 0
                        else "student subtotal",
                        "masked_problem": redact(view["problem"]),
                        "reading": {
                            "prefix": [[redact(q), redact(a)] for q, a in history],
                            "cited_turn": u,
                            "statement": redact(work["sentence"]),
                        },
                    }
                )
                options = frames.get(t, ())
                hit, why = check(
                    topic, options, {"turn": u, "case": i, "card": x["material"]}
                )
                if hit and hit.edge in accepted:
                    hit, why = None, "duplicate"
                private.append((j, t, i, u, options, hit, why, x))
                if hit:
                    accepted.add(hit.edge)
                    library.setdefault(
                        shape(x),
                        {
                            "id": len(library),
                            "masked_problem": redact(view["problem"]),
                            "next": x["material"]["next"],
                            "origin": j,
                        },
                    )
    return public, private


def assess(topics, data, secrets, results, cache):
    rows = [Counter() for _ in topics]
    logs = []
    used = set()
    for entry, private, output in zip(data, secrets, results, strict=True):
        j, t, i, u, options, hit, why, x = private
        totals = rows[j]
        totals["issued"] += 1
        totals["original_pass"] += int(hit is not None)
        available = entry["examples"]
        totals["library_present"] += int(bool(available))
        compatible = [e["id"] for e in available if portable(e, x["material"])]
        supported = bool(compatible and hit)
        totals["compatible"] += int(supported)
        record = {
            "lesson": j,
            "issued": t,
            "case": i,
            "turn": u,
            "original": why,
            "compatible": compatible,
            "selection": output,
            "outcomes": {},
        }
        logs.append(record)
        for mode in MODES:
            choice = output.get(mode, {})
            pick = choice.get("pick")
            used.update(choice[k] for k in ("read", "fill") if k in choice)
            status = "no_library" if not available else "missing"
            if pick is not None:
                old = available[pick]
                if old["origin"] >= j:
                    raise ValueError("Unfinished source class")
                totals[mode + "_selected"] += 1
                totals[mode + "_matched"] += int(supported and pick in compatible)
                try:
                    proposed = bind_card(
                        entry, {pick: old}, {**choice["response"], "pick": pick}
                    )
                    if (
                        not proposed
                        or inspect_card(proposed, [entry["work"]]) != "ready"
                    ):
                        status = "binding"
                    elif not hit:
                        status = "original_invalid"
                    elif pick not in compatible:
                        status = "different_route"
                    else:
                        actual, reason = check(
                            topics[j], options, {"turn": u, "case": i, "card": proposed}
                        )
                        if not actual or actual.edge != hit.edge:
                            status = reason if not actual else "different_target"
                        elif transform(expression(proposed["next"])) != transform(
                            expression(x["material"]["next"])
                        ):
                            status = "wrong_rule"
                        else:
                            status = "accepted"
                            totals[mode + "_accepted"] += 1
                            totals[mode + "_new_constants"] += int(
                                method(expression(old["next"]))
                                != method(expression(proposed["next"]))
                            )
                            record.setdefault("materials", {})[mode] = {
                                "from_lesson": old["origin"],
                                "original_program": old["next"],
                                "card": proposed,
                            }
                except (TypeError, ValueError, ArithmeticError, RecursionError):
                    status = "binding"
            record["outcomes"][mode] = status
        if available:
            totals["reselected_after_pair"] += int(
                output["dialogue"]["pick"] != output["pair"]["pick"]
            )
    total = Counter()
    for row in rows:
        total.update(row)
    for row, topic in zip(rows, topics, strict=True):
        row["unit"] = topic.unit
    summary = {
        "questions": len(rows),
        "totals": dict(total),
        "api": {
            "requests": len(used),
            "roles": dict(Counter(cache[k]["role"] for k in used)),
            **{
                typ: sum(cache[k]["usage"][typ] for k in used)
                for typ in ("prompt_tokens", "completion_tokens")
            },
        },
    }
    return list(map(dict, rows)), logs, summary


if __name__ == "__main__":
    import gzip

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("bank")
    p.add_argument("history", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ledger", type=Path)
    args = p.parse_args()
    with gzip.open(args.history, "rt") as f:
        records = list(map(json.loads, f))
    original, public = groups(args.source, args.bank, len(records))
    data, private = packets(original, public, records)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "examples.json").write_text(dump(data) + "\n")
    if args.ledger:
        api = Receipts(args.ledger)
        rows, log, stats = assess(original, data, private, build(data, api), api.cache)
        save(args.out, rows, log, stats)
        print(stats)
