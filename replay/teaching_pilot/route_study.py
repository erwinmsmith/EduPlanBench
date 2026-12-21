"""Measure the effect of the chosen route on teaching in subsequent classes."""

import argparse
import csv
import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path

from .board_goals import propose
from .board_plan import drafting
from .reasoning_plan import structure
from .route_actor import menu, offers, prompt, shape, signature
from .route_bounds import limits
from .workshop_actor import Receipts, choice, dump
from .workshop_math import expression, instantiate, transform
from .workshop_public import groups, visible
from .workshop_records import check, portable, product, timeline

CONTROLS = ("ordered", "reach", "recent", "last_work", "first_method")


def key(entry, mode):
    x = entry["lead"]
    group = entry["audience"]
    timing = min(p["leaves"] for p in group), x["leaves"]
    baseline = (
        -len(group),
        entry["example"] is None,
        *timing,
        x["target"],
        -x["claim"]["turn"],
        x["case"],
        x["claim"]["index"],
    )
    if mode == "ordered":
        return (x["target"], *baseline)
    if mode == "first_method":
        return (x["target"], x["source"], *baseline)
    if mode == "last_work":
        return (-x["claim"]["turn"], *baseline)
    if mode in ("reach", "recent"):
        return baseline
    raise ValueError(mode)


def decision(mode, slate, view, plan, now, spent, api):
    if not slate:
        return None, None
    if mode == "flash":
        [(receipt, data)] = api.query("route", [prompt(view, plan, slate, now, spent)])
        return choice(data, range(len(slate))), receipt
    return min(range(len(slate)), key=lambda i: key(slate[i], mode)), None


def assign(view, plan, pools, book, mode, api):
    spent = set()
    log = []
    for now, pool in enumerate(pools, 1):
        slate = menu(pool, spent, book, now, mode == "recent")
        picked, receipt = decision(mode, slate, view, plan, now, spent, api)
        selected = slate[picked] if picked is not None else None
        if selected:
            spent.update((x["case"], x["target"]) for x in selected["audience"])
        log.append(
            {
                "choices": len(slate),
                "distinct_routes": len({signature(e["lead"]) for e in slate}),
                "key": receipt,
                "picked": picked,
                "selection": selected,
            }
        )
    return log


def apply_example(example, card):
    """Actually run the older operation tree with the new student's parameters."""
    if not portable(example["card"], card):
        return None
    previous = expression(example["card"]["next"])
    fresh = expression(card["next"])
    actual = instantiate(previous, fresh)
    if transform(actual) != transform(fresh):
        raise AssertionError("Mismatched exercise")
    return {
        "source": example["id"],
        "old": example["card"]["next"],
        "new": card["next"],
    }


def score(topic, frames, log, index, book):
    """All grading and publication happen after the last decision of this class."""
    totals = Counter(
        rounds=len(log),
        workshops=0,
        issued=0,
        accepted=0,
        guided=0,
        historical=0,
        guided_history=0,
        different_structure=0,
        added=0,
        shared=0,
        several_routes=0,
        later=0,
        distinct_cases=0,
    )
    given = set()
    original = set(book)
    pages = []
    for t, e in enumerate(log, 1):
        selection = e["selection"]
        totals["several_routes"] += int(e["distinct_routes"] > 1)
        if not selection:
            continue
        totals["workshops"] += 1
        totals["shared"] += int(len(selection["audience"]) > 1)
        if len({x["case"] for x in selection["audience"]}) != len(
            selection["audience"]
        ):
            raise ValueError("Repeated recipient")
        e["checks"] = []
        for x in selection["audience"]:
            if signature(x) != signature(selection["lead"]):
                raise ValueError("Unrelated worksheet")
            totals["issued"] += 1
            claim = x["claim"]
            card = x["material"]
            a = {"turn": claim["turn"], "case": x["case"], "card": card}
            hit, status = check(topic, frames.get(t, ()), a)
            if hit and hit.edge in given:
                hit, status = None, "duplicate"
            e["checks"].append(status)
            if not hit:
                totals["failed_" + status] += 1
                continue
            given.add(hit.edge)
            item = product(topic, hit, t, card)
            pages.append(item)
            totals["accepted"] += 1
            totals["historical"] += int(hit.turn < t)
            totals["later"] += int(item["later_work"] is not None)
            prior = selection["example"]
            if prior:
                if (
                    prior["lesson"] >= index
                    or prior["problem"] == topic.question
                    or shape(x) not in original
                    or book[shape(x)] != prior
                ):
                    raise ValueError("Example was unavailable")
                used = apply_example(prior, card)
                if not used:
                    raise ValueError("Wrong example")
                totals["guided"] += 1
                totals["guided_history"] += int(hit.turn < t)
                totals["different_structure"] += int(
                    prior["structure"] != structure(topic.lesson)
                )
                item["analogy"] = used
            if shape(x) not in book:
                book[shape(x)] = {
                    "id": len(book),
                    "lesson": index,
                    "turn": t,
                    "case": x["case"],
                    "card": card,
                    "problem": topic.question,
                    "structure": structure(topic.lesson),
                }
                totals["added"] += 1
    totals["distinct_cases"] = len({i for i, _ in given})
    return dict(totals), pages


def prepare(view):
    for t, batch in enumerate(view["rounds"], 1):
        for r in batch:
            r["shown"] = visible(r["history"][-1][0])
            if t == 1:
                r["shown"] += visible(view["draft"])


def study(topics, views, prep, api, modes, bounds=False):
    plans = drafting(views, prep)
    books = {m: {} for m in modes}
    rows = []
    detail = []
    for j, (topic, view, (plan, outline)) in enumerate(
        zip(topics, views, plans, strict=True)
    ):
        prepare(view)
        decisions = propose(view, plan, prep)
        pools = list(offers(plan, view, decisions))
        frames = timeline(topic)
        row = {
            "unit": topic.unit,
            "cases": len(topic.cases),
        }
        if bounds:
            row.update(
                {"best_" + k: v for k, v in limits(topic, frames, pools).items()}
            )
        record = {
            "lesson": j,
            "unit": topic.unit,
            "outline": outline,
            "problem": view["problem"],
            "role_reads": [x["receipt"] for x in decisions.values()],
        }
        for m in modes:
            log = assign(view, plan, pools, books[m], m, api)
            counts, items = score(topic, frames, log, j, books[m])
            row.update({m + "_" + k: v for k, v in counts.items()})
            record[m] = {"log": log, "worksheets": items}
        rows.append(row)
        detail.append(record)
        print("Class", j + 1, "completed", flush=True)
    return rows, detail


def summary(rows, records, modes, prep, api):
    data = {
        "questions": len(rows),
        "cases": sum(x["cases"] for x in rows),
    }
    if rows and "best_free" in rows[0]:
        data["bounds"] = {
            k: sum(x["best_" + k] for x in rows)
            for k in ("written", "priority", "free")
        }
    for m in modes:
        totals = Counter()
        for row in rows:
            totals.update(
                {
                    k.removeprefix(m + "_"): v
                    for k, v in row.items()
                    if k.startswith(m + "_")
                }
            )
        for metric in ("accepted", "guided"):
            totals[metric + "_questions"] = sum(x[m + "_" + metric] > 0 for x in rows)
        data[m] = dict(totals)
    keys = {x["outline"][k] for x in records for k in ("first", "used")}
    keys.update(h for x in records for h in x["role_reads"])
    pre = [prep.cache[k] for k in keys]
    routed = {
        e["key"] for x in records for e in x.get("flash", {}).get("log", []) if e["key"]
    }
    extra = [api.cache[k] for k in routed]
    for label, receipts in (("preparation", pre), ("instruction", extra)):
        data[label] = {
            "calls": len(receipts),
            "model": sorted({r["model"] for r in receipts}),
            **{
                k: sum(r["usage"][k] for r in receipts)
                for k in ("prompt_tokens", "completion_tokens")
            },
        }
    return data


def save(out, rows, records, results):
    out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "routes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval=0)
        w.writeheader()
        w.writerows(rows)
    with gzip.open(out / "routes.jsonl.gz", "wt", encoding="utf-8") as f:
        for record in records:
            print(dump(record), file=f)
    (out / "routes.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("bank")
    parser.add_argument("preparation", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--calls", type=int, default=0)
    parser.add_argument("--bounds", action="store_true")
    a = parser.parse_args()
    if a.calls and not a.receipts:
        parser.error("Specify an instructor ledger")
    prep = Receipts(a.preparation)
    api = (
        Receipts(a.receipts, sys.stdin.readline().strip() if a.calls else None, a.calls)
        if a.receipts
        else None
    )
    modes = (*CONTROLS, "flash") if api else CONTROLS
    rows, records = study(
        *groups(a.source, a.bank, a.limit), prep, api, modes, bounds=a.bounds
    )
    save(a.out, rows, records, summary(rows, records, modes, prep, api))
