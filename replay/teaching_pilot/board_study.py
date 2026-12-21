"""Evaluate teacher-authored plans against the unchanged private workshop rules."""

import argparse
import csv
import gzip
import json
import os
from collections import Counter
from pathlib import Path

from .board_actor import NOTEBOOKS, POLICIES, PROTOTYPE, run
from .calculations import evaluate
from .linked_practice import ancestors
from .quantity_return import exchanges, withdrawals
from .reasoning_plan import structure
from .workshop_actor import Receipts, dump
from .workshop_followup import appointment
from .workshop_math import amount, expression, traceable
from .workshop_public import calculations, groups
from .workshop_records import check, diagnosis, product, timeline
from .workshop_study import support


def direct(action):
    return {
        "case": action["case"],
        "turn": action["claim"]["turn"],
        "card": action["material"],
    }


def extra(topic, action, now):
    """A separate outcome for a requested proof or correction. No application credit."""
    claim = action["claim"]
    i = action["case"]
    c = topic.cases[i]
    issued = claim["turn"]
    if not 1 <= issued <= now <= len(c.steps):
        return None
    kind = action["activity"]
    goal = None
    methods = set()
    for t, row in enumerate(exchanges(c.record, topic.lesson)):
        if t > now:
            break
        if t == issued:
            if kind == "justify":
                at = (t, claim["index"], claim["clause"])
            elif kind == "repair":
                pos, _ = calculations(c.record.turns[t - 1][1])[claim["index"]]
                at = (t, *pos)
            else:
                raise ValueError("Unknown exercise")
            entries = [x for x in row if x.at == at]
            if len(entries) != 1:
                return None
            goal = entries[0]
            if (
                goal.step not in ancestors(topic.lesson)
                or amount(claim["reported"]) != goal.calc.stated
            ):
                return None
            if goal.calc.line.strip() != claim["text"].strip():
                return None
            if kind == "justify":
                if (
                    goal.calc.tree is not None
                    or goal.kind != "justify"
                    or goal.mentioned
                ):
                    return None
            elif (
                goal.basis != "math"
                or diagnosis(goal) == "use"
                or diagnosis(goal) != claim["move"]
            ):
                return None
        for e in row:
            if e.kind in ("reuse", "guided"):
                methods.add(e.step)
        if goal is not None:
            if goal.step in methods:
                return None
            if any(
                x.step == goal.step
                and x.at > goal.at
                and (x.calc.stated != goal.calc.stated or x.calc.tree is not None)
                for x in row
            ):
                return None
            if t > issued and list(
                withdrawals(topic.lesson, c.record.turns[t - 1][1], [goal])
            ):
                return None
    if goal is None:
        return None
    setup = expression(action["material"]["check"])
    if not traceable(setup, topic.lesson, goal.step) or evaluate(setup) != amount(
        action["material"]["value"]
    ):
        return None
    return goal.step


def grade(topic, frames, events, *, outcomes=None):
    totals = Counter(
        rounds=len(events),
        waiting=0,
        scheduled=0,
        applications=0,
        live=0,
        accepted=0,
        historical=0,
        explained=0,
        corrections=0,
        repair=0,
        justify=0,
        claimed_cases=0,
        later_work=0,
        unused=0,
        served=0,
        duplicates=0,
    )
    if events and "readings" in events[0]:
        readings = [x for event in events for x in event["readings"]]
        totals["submitted"] = len(readings)
        totals["chosen_pairs"] = sum(x["intent"] is not None for x in readings)
        for x in readings:
            if not x["intent"]:
                continue
            targets = x["available"]
            totals[
                ("no_target", "one_target", "several_targets")[min(len(targets), 2)]
            ] += 1
            if x["intent"]["target"] in targets:
                totals["executable_choice"] += 1
                totals["nonfirst_choice"] += int(x["intent"]["target"] != targets[0])
    elif events and "retrieval" in events[0]:
        totals.update(
            accepted_with_choice=0,
            accepted_nonfirst=0,
            recovered=0,
            subtotal=0,
            several_sources=0,
        )
    elif events:
        totals.update(meaning_agrees=0, meaning_conflicts=0, meaning_unsure=0)
    deliveries = set()
    personal = []
    assisted = []
    appointments = []
    for now, event in enumerate(events, 1):
        action = event["chosen"]
        if action is None:
            totals["waiting"] += 1
            totals["unused"] += int(bool(event["count"]))
            continue
        totals["scheduled"] += 1
        label = action["activity"]
        if label in ("repair", "justify"):
            totals[label] += 1
            goal = extra(topic, action, now)
            if goal is not None and (action["case"], goal) not in deliveries:
                totals["explained" if label == "justify" else "corrections"] += 1
                deliveries.add((action["case"], goal))
                assisted.append({"action": action, "step": goal, "issued": now})
            continue
        if label != "apply":
            raise ValueError("Unknown teaching action")
        p = direct(action)
        appointments.append((now, p))
        totals["applications"] += 1
        hit, reason = check(topic, frames.get(now, ()), p)
        if outcomes is not None:
            outcomes[now] = (
                "duplicate" if hit is not None and hit.edge in deliveries else reason
            )
        if reason != "no_live_link":
            totals["live"] += 1
        if hit is None:
            totals["failed_" + reason] += 1
        elif hit.edge in deliveries:
            totals["duplicates"] += 1
        else:
            deliveries.add(hit.edge)
            totals["accepted"] += 1
            if "meaning" in action:
                totals["meaning_" + action["meaning"]] += 1
            elif "assigned" in action:
                totals["accepted_with_choice"] += int(len(action["targets"]) > 1)
                totals["accepted_nonfirst"] += int(
                    action["target"] != action["targets"][0]
                )
                totals["recovered"] += int(action["claim"]["turn"] < action["assigned"])
                totals["subtotal"] += int(action["source"] == -1)
                totals["several_sources"] += int(action["sources"] > 1)
            elif "readings" in event:
                earlier = events[action["claim"]["turn"] - 1]["readings"]
                reading = next(x for x in earlier if x["case"] == action["case"])
                targets = reading["available"]
                totals["accepted_with_choice"] += int(len(targets) > 1)
                totals["accepted_nonfirst"] += int(action["target"] != targets[0])
            item = product(topic, hit, now, p["card"])
            personal.append(item)
            totals["historical"] += int(hit.turn < now)
            totals["later_work"] += int(item["later_work"] is not None)
    totals["served"] = len({r["case"] for r in personal})
    totals["claimed_cases"] = len({i for i, _ in deliveries})
    return dict(totals), personal, assisted, appointments


def grade_classes(test, views, records):
    rows = []
    log = []
    book = []
    transfer = []
    metadata = []
    for t, v, r in zip(test, views, records, strict=True):
        details = {"unit": t.unit, "problem": t.question, "record": r}
        log.append(details)
        frames = timeline(t)
        limits = support(frames)
        row = {
            "unit": t.unit,
            "eligible": int(bool(t.cases)),
            "cases": len(t.cases),
            "capacity": limits["free"],
            "solved": int(
                bool(t.cases)
                and bool(r["outline"]["plan"])
                and amount(r["outline"]["plan"][-1]["value"])
                == t.lesson.nodes[t.lesson.final].stated
            ),
        }
        rows.append(row)
        for mode in (*POLICIES, *PROTOTYPE):
            if mode not in r:
                continue
            outcomes = {}
            results, items, other, slots = grade(t, frames, r[mode], outcomes=outcomes)
            details.setdefault("outcomes", {})[mode] = outcomes
            if results["accepted"] > limits["free"]:
                raise AssertionError("Too many applications")
            if t.cases:
                row.update({mode + "_" + k: a for k, a in results.items()})
            if mode in POLICIES:
                details[mode + "_items"] = items
            if mode == "flash":
                details.update(items=items, additional=other)
            if mode == "notebook":
                # The actor fixed all appointments before private grading.
                # Only examples from finished questions can enter the next library.
                prompts = [appointment(v, entry, now) for now, entry in slots]
                transfer.append(
                    {
                        "problem": t.question,
                        "draft": t.draft,
                        "appointments": prompts,
                        "examples": [
                            {
                                "id": j,
                                "problem": q,
                                "check": card["check"],
                                "next": card["next"],
                                "value": card["value"],
                            }
                            for j, (_, q, card) in enumerate(book)
                        ],
                    }
                )
                metadata.append((frames, slots, [g for g, _, _ in book]))
                for item in items:
                    book.append((structure(t.lesson), t.question, item["exercise"]))
    return rows, log, transfer, metadata


def stats(rows, records, cache):
    active = [r for r in rows if r["eligible"]]
    summary = {
        "questions": len(rows),
        "eligible": len(active),
        "solved": sum(r["solved"] for r in rows),
        "cases": sum(r["cases"] for r in rows),
        "capacity": sum(r["capacity"] for r in rows),
        "with_applications": sum(r["capacity"] > 0 for r in rows),
    }
    used = {r["outline"][j] for r in records for j in ("first", "used")}
    used.update(e["key"] for r in records for e in r.get("flash", ()) if e["key"])
    used.update(h for r in records for e in r.get("flash", ()) for h in e["read"])
    used.update(
        x["receipt"] for r in records for e in r["goals"] for x in e["readings"]
    )
    summary["api"] = {
        "model": sorted({cache[k]["model"] for k in used}),
        "requests": len(used),
        "roles": dict(Counter(cache[k]["role"] for k in used)),
        "tokens": {
            typ: sum(cache[k]["usage"][typ] for k in used)
            for typ in ("prompt_tokens", "completion_tokens")
        },
    }
    for p in (*POLICIES, *PROTOTYPE):
        if records and p not in records[0]:
            continue
        totals = Counter()
        for row in active:
            totals.update(
                {
                    k.removeprefix(p + "_"): v
                    for k, v in row.items()
                    if k.startswith(p + "_")
                }
            )
        totals["covered_questions"] = sum(row[p + "_accepted"] > 0 for row in active)
        ref = "goals" if p in ("goals", "ordered") else "flash"
        if p in NOTEBOOKS:
            ref = "notebook"
        changes = [r[ref + "_accepted"] - r[p + "_accepted"] for r in active]
        summary[p] = {
            **totals,
            "reference": ref,
            "paired": [
                sum(x > 0 for x in changes),
                changes.count(0),
                sum(x < 0 for x in changes),
            ],
        }
    return summary


def save(out, name, rows, summary, details):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: row.get(k, 0 if row.get("eligible", 1) else "") for k in columns}
            )
    with gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in details:
            print(dump(r), file=f)
    (out / f"{name}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def study(
    source, bank, out, receipts, limit=None, bindings=None, include_prototype=False
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    test, views = groups(source, bank, limit)
    client = Receipts(receipts)
    modes = (*POLICIES, *PROTOTYPE) if include_prototype else POLICIES
    data = run(views, client, policies=modes)
    rows, log, transfer, metadata = grade_classes(test, views, data)
    summary = stats(rows, data, client.cache)
    save(out, "T2_board", rows, summary, log)
    (out / "appointments.json").write_text(dump(transfer), encoding="utf-8")
    if bindings:
        from .workshop_binding import plan
        from .workshop_followup import score

        api = Receipts(bindings)
        selections = plan(transfer, api)
        decisions = []
        totals = Counter()
        packets = []
        for topic, c, meta, r in zip(test, transfer, metadata, selections, strict=True):
            counts, items = score(topic, c, meta, r)
            totals.update(counts)
            decisions.append({"unit": topic.unit, **counts})
            packets.append({"unit": topic.unit, "result": r, "items": items})
        used = {r["plan"] for r in selections if r["plan"]}
        used.update(
            s["key"] for r in selections for pair in r["slots"] for s in pair.values()
        )
        reuse = {
            "questions": len(test),
            "total": dict(totals),
            "requests": len(used),
            "tokens": {
                key: sum(api.cache[h]["usage"][key] for h in used)
                for key in ("prompt_tokens", "completion_tokens")
            },
        }
        save(out, "T2_board_transfer", decisions, reuse, packets)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bank", "out", "receipts"):
        p.add_argument(name)
    p.add_argument("--limit", type=int)
    p.add_argument("--bindings")
    p.add_argument("--include-prototype", action="store_true")
    print(study(**vars(p.parse_args())))
