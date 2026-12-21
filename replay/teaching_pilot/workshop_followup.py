"""Publish approved examples only after a lesson ends. Then score re-use in later classes."""

import argparse
import csv
import gzip
import json
import os
from collections import Counter
from pathlib import Path

from .reasoning_plan import structure
from .workshop_actor import Receipts, dump, inspect_card, replay
from .workshop_binding import bind_card, plan
from .workshop_public import groups
from .workshop_records import check, product, timeline
from .workshop_study import decisions

MODES = ("advance", "reselect")


def appointment(view, entry, when):
    i = entry["case"]
    batch = view["rounds"][entry["turn"] - 1]
    source = next(x for x in batch if x["case"] == i)
    current = next(x for x in view["rounds"][when - 1] if x["case"] == i)
    return {
        "history": current["history"],
        "work": source["work"][entry["card"]["id"]],
        "cited_turn": entry["turn"],
    }


def publish(topics, views, actions):
    library = []
    certified = []
    public = []
    private = []
    for t, view, record in zip(topics, views, actions, strict=True):
        frames = timeline(t)
        entries = {}
        appointments = []
        sources = []
        for now, event in enumerate(record["events"], 1):
            for write in event["writes"]:
                if "offer" in write:
                    entries[write["offer"]] = {
                        "case": write["case"],
                        "turn": now,
                        "card": write["response"],
                    }
            if event["picked"] is not None:
                p = entries[event["picked"]]
                appointments.append(appointment(view, p, now))
                sources.append((now, p))
        row = {
            "problem": t.question,
            "draft": t.draft,
            "appointments": appointments,
            "examples": [
                {
                    "id": j,
                    "problem": problem,
                    "check": card["check"],
                    "next": card["next"],
                    "value": card["value"],
                }
                for j, (_, problem, card) in enumerate(certified)
            ],
        }
        public.append(row)
        private.append((frames, sources, [shape for shape, _, _ in certified]))
        _, _, items = decisions(t, frames, record, library)
        for item in items:
            certified.append((structure(t.lesson), t.question, item["exercise"]))
    return public, private


def score(topic, public, meta, record):
    frames, sources, shapes = meta
    totals = Counter(slots=len(sources), available=len(sources) if shapes else 0)
    for mode in MODES:
        for metric in ("", "_proposed", "_executable", "_new_structure", "_change"):
            totals[mode + metric] = 0
    totals["shared"] = 0
    # These diagnostics never change the trace or either denominator.
    totals["live_citation"] = 0
    for when, entry in sources:
        address = (entry["case"], entry["turn"], entry["card"]["id"])
        totals["live_citation"] += any(
            o.citation == address for o in frames.get(when, ())
        )
    totals["live_with_library"] = totals["live_citation"] if shapes else 0
    outcomes = {}
    items = []
    if not record["slots"]:
        return totals, items
    catalog = {e["id"]: e for e in public["examples"]}
    if len(record["slots"]) != len(sources):
        raise ValueError("Missing issued appointment")
    for name in MODES:
        done = set()
        outcomes[name] = set()
        for j, slot in enumerate(record["slots"]):
            if name not in slot:
                continue
            result = slot[name]["answer"]
            options = catalog
            if name == "advance":
                fixed = record["prepared"]
                options = {fixed: catalog[fixed]}
            current = public["appointments"][j]
            when, entry = sources[j]
            try:
                card = bind_card(current, options, result)
            except (ValueError, ZeroDivisionError, RecursionError):
                continue
            if not card:
                continue
            totals[name + "_proposed"] += 1
            if inspect_card(card, [current["work"]]) != "ready":
                continue
            totals[name + "_executable"] += 1
            match, _ = check(topic, frames.get(when, ()), {**entry, "card": card})
            if match is None or match.edge in done:
                continue
            done.add(match.edge)
            idx = result["pick"]
            totals[name] += 1
            totals[name + "_new_structure"] += int(
                shapes[idx] != structure(topic.lesson)
            )
            totals[name + "_change"] += int(idx != record["prepared"])
            outcomes[name].add(match.edge)
            items.append(
                {
                    "mode": name,
                    "source": catalog[idx],
                    "record": product(topic, match, when, card),
                }
            )
    totals["shared"] = len(outcomes["advance"] & outcomes["reselect"])
    return totals, items


def run(source, bank, receipts, out, limit=None, bindings=None):
    test, views = groups(source, bank, limit)
    public, private = publish(test, views, replay(views, Receipts(receipts)))
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "appointments.json").write_text(dump(public), encoding="utf-8")
    if bindings is None:
        return {
            "questions": len(test),
            "appointments": sum(len(c["appointments"]) for c in public),
        }
    api = Receipts(bindings)
    results = plan(public, api)
    rows = []
    totals = Counter()
    with gzip.open(out / "T2_bindings.jsonl.gz", "wt", encoding="utf-8") as f:
        for topic, c, meta, result in zip(test, public, private, results, strict=True):
            metrics, items = score(topic, c, meta, result)
            totals.update(metrics)
            rows.append({"unit": topic.unit, **metrics})
            print(dump({"unit": topic.unit, "result": result, "items": items}), file=f)
    names = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "T2_bindings.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        w.writerows([{k: r.get(k, 0) for k in names} for r in rows])
    used = {r["plan"] for r in results}
    used.update(a["key"] for r in results for x in r["slots"] for a in x.values())
    used.discard(None)
    summary = {
        "questions": len(rows),
        "total": dict(totals),
        "requests": len(used),
        "tokens": {
            k: sum(api.cache[h]["usage"][k] for h in used)
            for k in ("prompt_tokens", "completion_tokens")
        },
    }
    (out / "T2_bindings.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bank", "receipts", "out"):
        p.add_argument(name)
    p.add_argument("--limit", type=int)
    p.add_argument("--bindings")
    print(run(**vars(p.parse_args())))
