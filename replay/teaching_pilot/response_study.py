"""Prospective arithmetic scaffolds, observed returns and the next instructional decision."""

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

from .board_plan import drafting
from .calculations import Slot, evaluate, leaves, replace
from .consult_actor import remote_run
from .consult_study import schedule
from .response_actor import Pupil, teach
from .response_sheet import Notebook, Page, equivalent, match_role, submissions, unfold
from .workshop_actor import Receipts, dump
from .workshop_public import groups


def certify(page, public, private, handoff=True):
    """Check this question before the learner answers. Never inform the actor."""
    own = public.plan
    ref = private.plan
    if page not in public.menu(handoff=handoff) and page not in public.menu(
        handoff=handoff, recent=True
    ):
        raise ValueError("Action did not come from the prefix")
    k = match_role(own, page.target, ref)
    if k is None:
        return None, "unmatched_quantity"
    if page.revises:
        if k not in private.pending or private.pending[k][0] != page.revises:
            return None, "no_open_question"
    elif (
        k in private.pending
        or k in private.answers
        or (k in private.active and private.active[k].outcome != "revise")
    ):
        return None, "already_addressed"
    available = private.available(handoff=handoff)
    inputs = []
    mapping = {}
    for s in page.inputs:
        i = match_role(own, s.step, ref)
        entry = available.get(i)
        if not entry or entry.position != s.position or entry.value != s.value:
            return None, "unverified_input"
        inputs.append(entry)
        mapping[Slot(s.step)] = Slot(i)
    if len(set(mapping.values())) != len(mapping):
        return None, "ambiguous_input"
    if page.correction:
        err = private.active.get(k)
        if (
            not err
            or err.outcome != "revise"
            or err.position != page.correction.position
        ):
            return None, "unverified_repair"
    bound = replace(page.formula, mapping)
    slots = {x for x in leaves(bound) if isinstance(x, Slot)}
    if slots != set(mapping.values()):
        return None, "missing_input"
    expanded = replace(bound, {Slot(s.step): unfold(ref, s.step) for s in inputs})
    if not equivalent(expanded, unfold(ref, k)):
        return None, "wrong_relation"
    if evaluate(bound, {s.step: s.value for s in inputs}) != ref.nodes[k].stated:
        return None, "wrong_result"
    return Page(
        k,
        bound,
        tuple(inputs),
        private.active.get(k) if page.correction else None,
        page.revises,
    ), "posed"


def mark(topic, case, plan, actions, *, handoff=True):
    record = topic.cases[case].record
    if len(actions) > len(record.turns):
        raise ValueError("Pupil has left")
    private = Notebook(topic.lesson)
    public = Notebook(plan)
    observed = submissions(topic.lesson, topic.question, record.turns)
    readback = submissions(plan, topic.question, record.turns)
    notes = []
    for n, proposal in enumerate(actions, 1):
        item = {"status": "listen"}
        notes.append(item)
        if proposal:
            if proposal.revises:
                item["revises"] = proposal.revises
            page, status = certify(proposal, public, private, handoff)
            item["status"] = status
            if page:
                if page.revises:
                    original = notes[page.revises - 1]
                    item["status"] = "reduced"
                    original.setdefault("updated", []).append(n)
                private.post(page)
                item.update(
                    goal=page.target,
                    submitted=n,
                    inputs=[s.export() for s in page.inputs],
                    prior_pages=[
                        private.answers[s.step][0]
                        for s in page.inputs
                        if s.step in private.answers and private.answers[s.step][1] == s
                    ],
                    repair=bool(page.correction),
                )
            public.post(proposal)
        public.release(next(readback))
        private.release(next(observed))
    for n, s in private.failures.items():
        notes[n - 1].update(status=s.outcome, response=s.export())
    for k, (n, s) in private.answers.items():
        notes[n - 1].update(
            status="complete", response=s.export(), final=k == topic.lesson.final
        )
    for n, item in enumerate(notes, 1):
        if item["status"] == "posed":
            item["status"] = "withdrawn" if n in private.retracted else "unanswered"
        if item.get("updated"):
            item["followup_sources"] = [
                j for u in item["updated"] for j in notes[u - 1].get("prior_pages", [])
            ]
    return notes


def summarize(log):
    stats = Counter(
        periods=len(log),
        issued=0,
        complete=0,
        final=0,
        applications=0,
        after_return=0,
        linked_complete=0,
        older=0,
        delayed=0,
        words=0,
        invalid=0,
    )
    pupils = set()
    repeated = Counter()
    for event in log:
        stats["exchanges"] += len(event["returns"])
        if event["learner"] is None:
            stats["invalid" if event["selected"] is None else "await"] += 1
            continue
        note = event["assessment"]
        status = note["status"]
        if note.get("revises"):
            stats["revisions"] += 1
        else:
            stats["issued"] += status != "listen"
        stats["status_" + status] += 1
        if note.get("inputs"):
            stats["applications"] += 1
            stats["after_return"] += bool(note["prior_pages"])
            stats["older"] += any(
                s["turn"] < event["visit"] - 1 for s in note["inputs"]
            )
        if status == "complete":
            stats["complete"] += 1
            stats["final"] += note["final"]
            stats["delayed"] += note["response"]["turn"] > event["visit"]
            stats["linked_complete"] += bool(
                note["prior_pages"] or note.get("followup_sources")
            )
            stats["revised_complete"] += bool(note.get("updated"))
            stats["words"] += note["response"]["basis"] in ("name", "question")
            stats["operand"] += note["response"]["basis"] == "operand"
            pupils.add(event["learner"])
            repeated[event["learner"]] += 1
    stats["revision_periods"] = sum(e["revision_options"] > 0 for e in log)
    stats["learners_answered"] = len(pupils)
    stats["learners_repeated"] = sum(v > 1 for v in repeated.values())
    return stats


def run(
    topics,
    views,
    plans,
    classes,
    out,
    api=None,
    *,
    handoff=True,
    parallel=True,
    revise=True,
):
    out.mkdir(exist_ok=True, parents=True)
    totals = {}
    sections = 0
    policies = ["order", "final", "latest", "respond"]
    if api:
        policies.append("flash")
    with gzip.open(out / "sessions.jsonl.gz", "wt") as f:
        for op, ids, rosters in classes:
            periods = max(len(c.record.turns) for j in ids for c in topics[j].cases)
            for roster, _ in rosters:
                sections += 1
                for mode in policies:
                    pupils = [
                        Pupil(views[j], plans[j], i)
                        for j, i in zip(ids, roster, strict=True)
                    ]
                    log = teach(
                        pupils,
                        periods,
                        mode,
                        api,
                        handoff=handoff,
                        parallel=parallel,
                        revise=revise,
                    )
                    notes = [
                        mark(topics[j], i, plans[j], p.actions, handoff=handoff)
                        for j, i, p in zip(ids, roster, pupils, strict=True)
                    ]
                    for event in log:
                        if event["learner"] is not None:
                            event["assessment"] = notes[event["learner"]][
                                event["visit"] - 1
                            ]
                    stats = summarize(log)
                    totals.setdefault(mode, Counter()).update(stats)
                    print(
                        dump(
                            {
                                "group": op,
                                "ids": ids,
                                "roster": roster,
                                "mode": mode,
                                "section": sections,
                                "log": log,
                                "stats": stats,
                            }
                        ),
                        file=f,
                    )
    result = {
        "questions": len(topics),
        "eligible": sum(len(t.cases) > 1 for t in topics),
        "dialogues": sum(len(t.cases) for t in topics if len(t.cases) > 1),
        "sections": sections,
        "handoff": handoff,
        "parallel": parallel,
        "revision": revise,
        "totals": totals,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("bank")
    p.add_argument("preparation", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--rooms", type=Path)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--no-handoff", action="store_true")
    p.add_argument("--serial", action="store_true")
    p.add_argument("--fixed-pages", action="store_true")
    p.add_argument("--worker", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.worker and not a.ledger:
        p.error("Use a private ledger for remote work")
    topics, views = groups(a.source, a.bank, a.limit)
    plans = [r[0] for r in drafting(views, Receipts(a.preparation))]
    a.out.mkdir(exist_ok=True, parents=True)
    classes = schedule(topics, a.rooms or a.out / "rooms.json")

    def launch(api):
        return run(
            topics,
            views,
            plans,
            classes,
            a.out,
            api,
            handoff=not a.no_handoff,
            parallel=not a.serial,
            revise=not a.fixed_pages,
        )

    result = (
        remote_run(a.worker, a.ledger, launch, "response_sheet")
        if a.worker
        else launch(Receipts(a.ledger) if a.ledger else None)
    )
    print(dump(result))
