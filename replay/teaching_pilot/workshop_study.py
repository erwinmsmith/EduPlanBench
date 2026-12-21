"""Private scoring and reachability of worked-example workshops on the intact bank."""

import argparse
import csv
import gzip
import json
import os
from collections import Counter
from functools import cache
from pathlib import Path

from .reasoning_plan import structure
from .workshop_actor import Receipts, dump, replay
from .workshop_public import groups
from .workshop_records import check, portable, product, timeline

ORDERS = ("free", "ordered", "revisit", "prepared")


def attainable(slots, order):
    """Exact hindsight ceiling over the observed windows, never a policy."""
    if order not in ORDERS:
        raise ValueError("Unknown order")
    turns = tuple(tuple(sorted(slot)) for slot in slots if slot)

    @cache
    def count(t, done, threshold):
        if t == len(turns):
            return len(done)
        result = count(t + 1, done, threshold)
        for action in turns[t]:
            if action in done:
                continue
            k = action[1]
            repeated = any(j == k for _, j in done)
            if (
                order == "free"
                or (order == "prepared" and not done)
                or (order in ("revisit", "prepared") and repeated)
            ):
                rank = threshold
            elif k >= threshold:
                rank = k
            else:
                continue
            result = max(result, count(t + 1, done | {action}, rank))
        return result

    return count(0, frozenset(), -1)


def support(frames):
    slots = [{o.edge for o in row} for _, row in sorted(frames.items())]
    scores = {rule: attainable(slots, rule) for rule in ORDERS}
    if (
        not scores["ordered"]
        <= scores["revisit"]
        <= scores["prepared"]
        <= scores["free"]
    ):
        raise AssertionError("Contradictory reachability")
    return {
        "possible": len(set().union(*slots)),
        "contested": sum(len(s) > 1 for s in slots),
        "alternatives": sum(len({k for i, k in s}) > 1 for s in slots),
        **scores,
    }


def decisions(topic, frames, record, library):
    """Only selected actions can contribute to future classes. Keep failed choices in place."""
    totals = Counter(
        accepted=0, compatible_transfer=0, verified_source=0, issued=0, abstained=0
    )
    reasons = Counter()
    waiting = {}
    done = set()
    artifacts = []
    previous = None
    index = record["prepared"]
    if index is not None:
        totals["prepared_example"] += 1
        old, origin, card = library[index]
        if card is not None and old != topic.unit and origin != structure(topic.lesson):
            previous = card
            totals["verified_source"] += 1
    shape = structure(topic.lesson)
    valid_slots = []
    for now, event in enumerate(record["events"], 1):
        for item in event["writes"]:
            totals["author_turns"] += 1
            totals["revised"] += int(item["key"] != item["first"])
            totals["revised_ready"] += int(
                item["key"] != item["first"] and item["status"] == "ready"
            )
            if "offer" in item:
                totals["proposed"] += 1
                proposal = {"case": item["case"], "turn": now, "card": item["response"]}
                waiting[item["offer"]] = proposal
                if check(topic, frames.get(now, ()), proposal)[0]:
                    totals["valid_on_arrival"] += 1
            elif item["status"] == "pass":
                totals["abstained"] += 1
            else:
                totals["calculator_failed"] += 1
        evaluations = {
            idx: check(topic, frames.get(now, ()), p) for idx, p in waiting.items()
        }
        valid_slots.append({m.edge for m, _ in evaluations.values() if m is not None})
        picked = event["picked"]
        if picked is None:
            continue
        proposal = waiting[picked]
        if now > len(topic.cases[proposal["case"]].steps):
            raise ValueError("Departed learner")
        match, outcome = evaluations[picked]
        totals["issued"] += 1
        if match and match.edge in done:
            outcome = "duplicate"
            match = None
        if outcome == "no_live_link":
            origin = proposal["turn"]
            address = proposal["case"], origin, proposal["card"]["id"]
            if any(o.citation == address for o in frames.get(origin, ())):
                totals["expired"] += 1
            elif any(
                o.case == proposal["case"] and o.turn == origin
                for o in frames.get(origin, ())
            ):
                totals["other_equation"] += 1
            elif frames.get(now):
                totals["other_opportunity"] += 1
            else:
                totals["no_opportunity"] += 1
        if match is None:
            reasons[outcome] += 1
            library.append((topic.unit, shape, None))
            continue
        done.add(match.edge)
        card = proposal["card"]
        artifact = product(topic, match, now, card)
        artifact["prepared_index"] = index
        artifact["transfer"] = portable(previous, card)
        artifacts.append(artifact)
        totals["accepted"] += 1
        totals["compatible_transfer"] += int(artifact["transfer"])
        totals["later_work"] += int(artifact["later_work"] is not None)
        totals["delayed"] += int(now > match.turn)
        totals["repaired_input"] += int(match.move != "use")
        totals["subtotal"] += int(match.partial is not None)
        totals["final"] += int(match.target == topic.lesson.final)
        library.append((topic.unit, shape, card))
    totals["offer_ceiling"] = attainable(valid_slots, "free")
    totals["served"] = len({i for i, _ in done})
    totals["no_credit"] = sum(reasons.values())
    if totals["accepted"] > totals["offer_ceiling"] or totals["issued"] != len(
        done
    ) + sum(reasons.values()):
        raise AssertionError("Invalid delivery totals")
    return totals, reasons, artifacts


def ledger(api, records):
    used = set()
    for rec in records:
        used.add(rec["plan_key"])
        for event in rec["events"]:
            used.add(event["decision"])
            for item in event["writes"]:
                used.update((item["key"], item["first"]))
    used.discard(None)
    active = [api.cache[h] for h in used]
    return {
        "model": sorted({r["model"] for r in active}),
        "unique_requests": len(used),
        "earlier_receipts": len(api.cache) - len(used),
        "roles": dict(Counter(r["role"] for r in active)),
        "tokens": {
            k: sum(r["usage"][k] for r in active)
            for k in ("prompt_tokens", "completion_tokens")
        },
        "all_saved_tokens": {
            k: sum(r["usage"][k] for r in api.cache.values())
            for k in ("prompt_tokens", "completion_tokens")
        },
    }


def run(source, bank, out, limit=None, receipts=None, export=False):
    test, public = groups(source, bank, limit)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = None
    scores = {"questions": len(test), "playable": sum(bool(t.cases) for t in test)}
    if receipts:
        api = Receipts(receipts)
        records = replay(public, api)
        scores["inference"] = ledger(api, records)
    rows = []
    library = []
    details = []
    failures = Counter()
    for j, topic in enumerate(test):
        row = {
            "unit": topic.unit,
            "eligible": int(bool(topic.cases)),
            "cases": len(topic.cases),
        }
        rows.append(row)
        if not topic.cases:
            continue
        frames = timeline(topic)
        row.update(support(frames))
        if records is not None:
            totals, why, items = decisions(topic, frames, records[j], library)
            if totals["offer_ceiling"] > row["free"]:
                raise AssertionError("Exceeded valid windows")
            row.update(totals)
            failures.update(why)
            if export:
                details.append(
                    {
                        "unit": topic.unit,
                        "problem": topic.question,
                        "items": items,
                        "reasons": why,
                        "log": records[j],
                    }
                )
    available = [r for r in rows if r["eligible"]]
    columns = list(dict.fromkeys(k for r in rows for k in r))
    for r in available:
        for k in columns:
            r.setdefault(k, 0)
    scores["with_goals"] = sum(bool(r["possible"]) for r in available)
    scores["with_alternatives"] = sum(bool(r["alternatives"]) for r in available)
    scores["lost_by_order"] = {
        k: sum(r[k] < r["free"] for r in available) for k in ORDERS[1:]
    }
    scores["totals"] = {
        k: sum(r[k] for r in available)
        for k in columns
        if k not in ("unit", "eligible")
    }
    if records is not None:
        scores["with_issued_success"] = sum(bool(r.get("accepted")) for r in available)
        scores["reasons"] = dict(failures)
        if export:
            with gzip.open(out / "T2_workshop.jsonl.gz", "wt", encoding="utf-8") as f:
                for row in details:
                    print(dump(row), file=f)
    with (out / "T2_workshop.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out / "T2_workshop.json").write_text(
        json.dumps(scores, indent=2) + "\n", encoding="utf-8"
    )
    return scores


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "bank", "out"):
        parser.add_argument(key)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--export", action="store_true")
    print(run(**vars(parser.parse_args())))
