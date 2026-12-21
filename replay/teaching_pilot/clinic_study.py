"""Run the MathDial classroom with learner-specific review and worked inputs."""

import argparse
import gzip
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .clinic_curriculum import reconnect
from .clinic_plan import MODELS, RULES, SHORT, decision
from .clinic_room import Clinic
from .linked_practice import ancestors
from .solution_board import closure
from .solution_session import personal_score, score
from .solution_study import material, status
from .solution_worker import Sessions
from .workshop_actor import Receipts, choice, dump


def result(board, j):
    record = personal_score(board, j)
    proof = closure(board.personal(j))
    used = set()

    def trace(k):
        if k in used:
            return
        used.add(k)
        for p in proof[k].needs:
            trace(p)

    if record["complete"]:
        trace(board.plan.final)
    sources = {proof[k].basis for k in used}
    record.update(
        bridge=int("bridge" in sources),
        guided=int("guided" in sources),
        grouped=int("group" in sources),
        endpoint=proof[board.plan.final].basis if record["complete"] else None,
    )
    return record


def play(topic, mode, api=None, *, casebook=False):
    if mode not in RULES + MODELS:
        raise ValueError(mode)
    records = [c.record.turns for c in topic.cases]
    if casebook:
        from .casebook_room import Casebook

        board = Casebook(reconnect(topic.lesson), topic.question, records, topic.draft)
    else:
        board = Clinic(reconnect(topic.lesson), topic.question, records)
    hours = max(map(len, records))
    recent = "personal" if mode in SHORT else False
    log = []
    for time in range(hours):
        if all(
            board.plan.final in closure(board.personal(j)) for j in range(len(records))
        ):
            break
        menu = board.menu(recent=recent)
        if not menu:
            break
        key = None
        if len(menu) == 1:
            idx = 0
        elif mode in MODELS:
            view = board.view(topic.draft, menu, hours - time, recent)
            [(key, answer)] = api.query(
                "casebook_teach" if casebook else "clinic_teach", [view]
            )
            idx = choice(answer, range(len(menu)))
        else:
            idx = decision(board, menu, mode, hours - time)
        move = menu[idx] if idx is not None else None
        page = board.teach(move) if move else None
        called = board.advance(move)
        log.append(
            dict(
                period=time + 1,
                key=key,
                id=idx,
                choices=len(menu),
                called=called,
                delivery={
                    str(j): {"period": at, "sources": [x.address for x in packet]}
                    for j, (at, packet) in board.delivered.items()
                },
                move=asdict(move) if move else None,
                question=page,
                board=[
                    dict(**asdict(x), how=how, shared=at)
                    for x, how, at in board.posted.values()
                ],
                **score(board),
            )
        )
    learners = [result(board, j) for j in range(len(records))]
    summary = {k: sum(r[k] for r in learners) for k in learners[0] if k != "endpoint"}
    summary.update(
        periods=len(log),
        exchanges=sum(board.visits),
        invalid=sum(e["id"] is None for e in log),
        follow=sum((e["move"] or {}).get("follow") is not None for e in log),
        extend=sum((e["move"] or {}).get("method") == "extend" for e in log),
        derive=sum((e["move"] or {}).get("method") == "derive" for e in log),
    )
    if casebook:
        from .casebook_text import inconsistent_ratio

        summary["source_conflict"] = int(
            inconsistent_ratio(topic.question, topic.lesson)
        )
        summary["reconciled"] = sum(r["endpoint"] == "reconstruction" for r in learners)
        summary["revisits"] = sum(
            (r["move"] or {}).get("method") == "reconcile" for r in log
        )
    return {
        "unit": topic.unit,
        "mode": mode,
        "hours": hours,
        "reconnected": [
            k
            for k, links in enumerate(board.plan.parents)
            if links != topic.lesson.parents[k]
        ],
        "outside_path": sorted(set(range(len(board.plan.nodes))) - set(board.goals)),
        "pupils": len(records),
        "learners": learners,
        "log": log,
        "summary": summary,
    }


def run(topics, out, api=None, *, casebook=False):
    out.mkdir(parents=True, exist_ok=True)
    modes = RULES + (MODELS if api else ())
    counts = {m: Counter() for m in modes}
    coverage = Counter()
    with gzip.open(out / "lessons.jsonl.gz", "wt", encoding="utf8") as stream:
        for q, t in enumerate(topics, 1):
            done = []
            for m in modes:
                if status(t) == "ready":
                    row = play(t, m, api, casebook=casebook)
                    counts[m].update(row["summary"])
                    n = row["summary"]["complete"]
                    counts[m]["groups_solved"] += int(n > 0)
                    counts[m]["all_solved"] += int(n == len(t.cases))
                    done.append(n)
                else:
                    row = {
                        "unit": t.unit,
                        "mode": m,
                        "pupils": len(t.cases),
                        "learners": [],
                        "log": [],
                        "summary": {},
                    }
                print(dump(dict(q=q, status=status(t), **row)), file=stream)
            coverage[
                "ineligible"
                if not done
                else "all_zero"
                if not any(done)
                else "equal_positive"
                if len(set(done)) == 1
                else "different"
            ] += 1
    report = {
        "questions": len(topics),
        "coverage": coverage,
        "updated_graphs": sum(reconnect(t.lesson) != t.lesson for t in topics),
        "with_extra_steps": sum(
            len(ancestors(reconnect(t.lesson))) < len(t.lesson.nodes)
            for t in topics
            if status(t) == "ready"
        ),
        "status": Counter(status(t) for t in topics),
        "records": sum(t.raw_count for t in topics),
        "eligible_records": sum(len(t.cases) for t in topics if status(t) == "ready"),
        "totals": counts,
    }
    if casebook:
        report["casebook"] = True
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "bank", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--calls", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--casebook", action="store_true")
    args = parser.parse_args()
    if (
        (args.limit is not None and args.limit < 1)
        or args.workers < 1
        or args.calls < 0
        or (args.calls and not args.ledger)
    ):
        parser.error("Check the question and worker counts, call budget and ledger")
    topics = material(args.source, args.bank)[: args.limit]
    if args.calls:
        api = Sessions(args.ledger, sys.stdin.readline().strip(), args.calls)

        def lesson(q, t):
            return dict(
                question=q,
                **{
                    m: play(t, m, api, casebook=args.casebook)["summary"]["complete"]
                    for m in MODELS
                },
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [
                pool.submit(lesson, q, t)
                for q, t in enumerate(topics, 1)
                if status(t) == "ready"
            ]
            try:
                for job in as_completed(jobs):
                    print(dump(job.result()), flush=True)
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
    summary = run(
        topics,
        args.out,
        Receipts(args.ledger) if args.ledger else None,
        casebook=args.casebook,
    )
    print(dump(summary))


if __name__ == "__main__":
    main()
