"""Private verification and live runs of personal MathDial appointments."""

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

from .appointment_actor import conduct, visits
from .board_plan import drafting
from .calculations import evaluate, replace
from .consult_actor import remote_run
from .consult_study import schedule
from .workshop_actor import Receipts, dump, inspect_card
from .workshop_math import X, amount, expression
from .workshop_public import groups, visible
from .workshop_records import check, product, timeline

MODES = ("order", "rotate", "ready", "continue")


def grade(topic, case, record, frames):
    """Issue at visit k+1 using only the first k archived exchanges."""
    earned = set()
    attempted = set()
    issued = {}
    scores = []
    for k, entry in enumerate(record):
        if entry["visit"] != k + 1 or k >= len(topic.cases[case].record.turns):
            raise ValueError("Invalid appointment")
        x = entry["exercise"]
        if not x:
            scores.append({"status": "observe"})
            continue
        if x["target"] in attempted:
            raise ValueError("Repeated objective")
        attempted.add(x["target"])
        c = x["claim"]
        card = x["material"]
        if not 1 <= c["turn"] <= k or card["id"] != c["index"]:
            raise ValueError("Missing earlier student work")
        work = visible(topic.cases[case].record.turns[c["turn"] - 1][1])
        if inspect_card(card, work, composed=True) != "ready":
            raise ValueError("Invalid binder")
        if "previous" in x:
            parent = issued.get(x["previous"])
            if not parent or parent["claim"] != c:
                raise ValueError("Missing earlier worksheet")
            before = parent["material"]
            if (
                any(before[f] != card[f] for f in ("id", "move", "check"))
                or "x" in x["apply"]
                or "y" not in x["apply"]
            ):
                raise ValueError("The handoff changed its source")
            step = expression(x["apply"].replace("y", "x"))
            if replace(step, {X: expression(before["next"])}) != expression(
                card["next"]
            ) or evaluate(step, {0: amount(before["value"])}) != amount(card["value"]):
                raise ValueError("The handoff changed the calculation")
        issued[k + 1] = x
        hit, status = check(
            topic,
            frames.get(k, ()),
            {"case": case, "turn": c["turn"], "card": card},
            composed=True,
        )
        if hit and hit.edge in earned:
            hit, status = None, "duplicate"
        result = {"status": status}
        if hit:
            earned.add(hit.edge)
            item = product(topic, hit, k, card)
            item["appointment"] = k + 1
            if "previous" in x:
                item["worksheet"].update(
                    {
                        "take_result_from_visit": x["previous"],
                        "application": x["apply"],
                        "question": "Call the result of your earlier worksheet y. Apply the new calculation and explain what it measures.",
                    }
                )
            result["work"] = item
        scores.append(result)
    return scores


def build(topics, views, prep, *, handoff=True, alternatives=False):
    plans = drafting(views, prep)
    library = {}
    outcomes = {}
    for j, topic in enumerate(topics):
        if len(topic.cases) < 2:
            continue
        frames = timeline(topic, composed=True)
        library[j] = []
        outcomes[j] = []
        for i in range(len(topic.cases)):
            records = visits(
                views[j], plans[j][0], i, handoff=handoff, alternatives=alternatives
            )
            library[j].append(records)
            outcomes[j].append(grade(topic, i, records, frames))
    return library, outcomes


def statistics(logs, records, scores):
    count = Counter(
        appointments=len(logs),
        issued=0,
        accepted=0,
        continuations=0,
        linked=0,
        delayed=0,
        invalid=0,
    )
    opened = Counter()
    for event in logs:
        j = event["learner"]
        if j is None:
            count["invalid"] += 1
            continue
        opened[j] += 1
        if opened[j] != event["visit"]:
            raise ValueError("Jumped across an unopened reply")
        k = opened[j] - 1
        rec = records[j][k]
        outcome = scores[j][k]
        event.update(booking=rec, grading=outcome)
        x = rec["exercise"]
        if x:
            count["issued"] += 1
            count["continuations"] += "previous" in x
            if outcome["status"] == "accepted":
                count["accepted"] += 1
                count["linked"] += "previous" in x
                count["delayed"] += x["claim"]["turn"] < k
            else:
                count["failed_" + outcome["status"]] += 1
    return count


def run(
    topics, library, outcomes, classes, out, api=None, *, interactive=None, handoff=True
):
    totals = {}
    modes = MODES
    if interactive:
        from .appointment_choices import clinic

        views, plans = interactive
        frames = {
            j: timeline(t, composed=True)
            for j, t in enumerate(topics)
            if len(t.cases) > 1
        }
        modes = ("order", "rotate", "ready", "forward", "final", "latest")
    if api:
        modes = (*modes, "flash")
    room_count = 0
    with gzip.open(out / "visits.jsonl.gz", "wt") as f:
        for op, ids, rosters in classes:
            h = max(len(c.record.turns) for j in ids for c in topics[j].cases)
            problems = [topics[j].question for j in ids]
            for roster, _ in rosters:
                room_count += 1
                for mode in modes:
                    if interactive:
                        log, records = clinic(
                            [views[j] for j in ids],
                            [plans[j] for j in ids],
                            roster,
                            h,
                            mode,
                            api,
                            handoff=handoff,
                        )
                        scores = [
                            grade(topics[j], i, r, frames[j])
                            for j, i, r in zip(ids, roster, records, strict=True)
                        ]
                    else:
                        records = [
                            library[j][i] for j, i in zip(ids, roster, strict=True)
                        ]
                        scores = [
                            outcomes[j][i] for j, i in zip(ids, roster, strict=True)
                        ]
                        log = conduct(problems, records, h, mode, api)
                    stats = statistics(log, records, scores)
                    if interactive:
                        stats["final_objectives"] = sum(
                            e["grading"]["status"] == "accepted"
                            and e["grading"]["work"]["to"]
                            == topics[ids[e["learner"]]].lesson.final
                            for e in log
                            if e["learner"] is not None
                        )
                        stats["several_goals"] = sum(
                            e.get("own_goals", 0) > 1 for e in log
                        )
                        stats["stages_with_options"] = sum(
                            e["teaching_choices"] > 0 for e in log
                        )
                        for name in ("goals", "routes", "citations"):
                            stages = sum(bool(e["new_" + name]) for e in log)
                            stats["stages_new_" + name] = stages
                            stats["sections_repeated_new_" + name] = int(stages > 1)
                        stats["sections_multiple_accepted"] = int(stats["accepted"] > 1)
                        stats["sections_linked"] = int(stats["linked"] > 0)
                        stats["sections_multiple_teachings"] = int(stats["issued"] > 1)
                    totals.setdefault(mode, Counter()).update(stats)
                    print(
                        dump(
                            {
                                "op": op,
                                "ids": ids,
                                "roster": roster,
                                "mode": mode,
                                "rounds": h,
                                "log": log,
                                "stats": stats,
                            }
                        ),
                        file=f,
                    )
    summary = {
        "questions": len(topics),
        "eligible": sum(len(t.cases) > 1 for t in topics),
        "cases": sum(len(t.cases) for t in topics if len(t.cases) > 1),
        "classes": room_count,
        "totals": totals,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def regrade(topics, archive, out):
    """Hold every old consultation action fixed. Replay the original grader first."""
    from .consult_study import grade as mark

    header = json.loads((archive / "summary.json").read_text())
    if header["bank"] != len(topics):
        raise ValueError("Different problem prefix")
    frames = [
        {
            j: timeline(t, composed=flag)
            for j, t in enumerate(topics)
            if len(t.cases) > 1
        }
        for flag in (False, True)
    ]
    totals = {}
    changes = []
    with gzip.open(archive / "actions.jsonl.gz", "rt") as f:
        for idx, line in enumerate(f):
            z = json.loads(line)
            log = z["log"]
            ids = header["courses"][z["topic"]]["problems"]

            def outcomes(log):
                return [x["status"] for event in log for x in event["outcomes"]]

            before = outcomes(log)
            mark(topics, ids, z["roster"], frames[0], log)
            if before != outcomes(log):
                raise ValueError("Recorded baseline did not replay")
            mark(topics, ids, z["roster"], frames[1], log, composed=True)
            stats = totals.setdefault(
                z["mode"],
                Counter(issued=0, was=0, now=0, gained=0, lost=0, duplicates=0),
            )
            for n, (old, new) in enumerate(zip(before, outcomes(log), strict=True)):
                stats["issued"] += 1
                stats["was"] += old == "accepted"
                stats["now"] += new == "accepted"
                stats["duplicates"] += new == "duplicate"
                if (old == "accepted") != (new == "accepted"):
                    stats["gained" if new == "accepted" else "lost"] += 1
                    changes.append(
                        {
                            "row": idx,
                            "exercise": n,
                            "mode": z["mode"],
                            "old": old,
                            "new": new,
                        }
                    )
    result = {"counts": totals, "changes": changes}
    (out / "equivalence.json").write_text(json.dumps(result, indent=2) + "\n")
    return totals


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("bank")
    p.add_argument("preparation", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--rooms", type=Path)
    p.add_argument("--regrade", type=Path)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--independent", action="store_true")
    p.add_argument("--no-handoff", action="store_true")
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--choices", action="store_true")
    p.add_argument("--worker", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.worker and not a.ledger:
        p.error("An external worker needs --ledger")
    if a.curriculum and (not a.independent or a.no_handoff or a.choices):
        p.error("Use --curriculum with --independent only")
    if a.independent and (a.rooms or a.worker or a.ledger):
        p.error("Independent archives are evaluated exactly without live actions")
    topics, views = groups(a.source, a.bank, a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.regrade:
        if (
            a.rooms
            or a.ledger
            or a.worker
            or a.independent
            or a.choices
            or a.no_handoff
        ):
            p.error("Regrading only uses the archived lesson log")
        print(dump(regrade(topics, a.regrade, a.out)))
        raise SystemExit
    interactive = None
    if a.choices and not a.independent:
        interactive = (views, [x[0] for x in drafting(views, Receipts(a.preparation))])
        records = outcomes = None
    elif a.curriculum:
        from .appointment_curriculum import curriculum

        records, outcomes = curriculum(topics, grade)
    else:
        records, outcomes = build(
            topics,
            views,
            Receipts(a.preparation),
            handoff=not a.no_handoff,
            alternatives=a.choices,
        )
    if a.independent:
        from .appointment_plans import study

        study(topics, records, outcomes, a.out)
    else:
        classes = schedule(topics, a.rooms or a.out / "rooms.json")

        def launch(api):
            return run(
                topics,
                records,
                outcomes,
                classes,
                a.out,
                api,
                interactive=interactive,
                handoff=not a.no_handoff,
            )

        if a.worker:
            summary = remote_run(
                a.worker, a.ledger, launch, "clinic" if a.choices else "appointment"
            )
        else:
            summary = launch(Receipts(a.ledger) if a.ledger else None)
        print(dump(summary))
