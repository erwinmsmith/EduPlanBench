"""MOOCCubeX V7 workbook variant of the existing T1 replay.

A decision consists of a project stage and the examples to prepare for it.
Correctness concerns runnable teaching material, never a simulated student.
"""

import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from zipfile import ZipFile

from .. import engine
from . import project
from .contrasts import BANK, show, validate
from .skills import REF, TITLES, VIDEOS

ORDER = tuple(project.STAGES)
COURSE = "C_707456"
METHODS = (
    "all",
    "fixed",
    "fixed_skip",
    "current",
    "latest_skill",
    "summary",
    "history",
    "history_skip",
)


def read(folder):
    if folder.is_file():
        with ZipFile(folder) as archive:
            cases = json.loads(archive.read("sql_cases.json"))
            catalog = json.loads(archive.read("catalog.json"))[COURSE]
    else:
        cases = json.loads((folder / "sql_cases.json").read_text())
        catalog = json.loads((folder / "catalog.json").read_text())[COURSE]
    assignments = {
        x["q"]: x["exercise"] for x in catalog["bank"].values() if x["q"] in REF
    }
    if set(assignments) != set(REF):
        raise ValueError("Use the original V7 course catalog")
    for case in cases:
        rows = case["items"]
        if len({q for t, q, y in rows}) != len(rows) or any(
            q not in REF or y not in (0, 1) for t, q, y in rows
        ):
            raise ValueError("Unexpected question or duplicate response")
    return cases, assignments


def split(items):
    # Same release convention as V7 sqlpilot.released. Tied answers stay together.
    times = defaultdict(set)
    for t, q, _ in items:
        times[REF[q]].add(t)
    visible = []
    reserved = []
    for row in sorted(items):
        t, q, _ = row
        slots = times[REF[q]]
        (reserved if len(slots) > 1 and t == max(slots) else visible).append(tuple(row))
    return visible, reserved


def prerequisites(stage):
    return sorted(
        set(re.findall(r'\b(?:FROM|JOIN)\s+"?(\w+)', project.STAGES[stage]))
        & set(ORDER)
    )


def task():
    catalog = [
        {
            "lesson": k,
            "requires": prerequisites(k),
            "activity": TITLES[k],
            "clip": "V_" + VIDEOS[k],
            "segment": project.ARCHIVE[k],
        }
        for k in ORDER
    ]
    return {
        "track": 1,
        "goal": "sort",
        "catalog": catalog,
        "public": {"subject": COURSE, "mode": "SQL project"},
        "private": {"required": list(ORDER)},
    }


def can_show(question, example):
    evidence = show(question, example)
    return bool(evidence and evidence["distinguishes"])


# Equivalent teaching inputs are interchangeable. An opaque item ID alone
# never discharges a requirement. All candidates are public before replay.
@cache
def examples(stage):
    unique = {}
    for q, card in sorted(BANK.items()):
        if REF[q] == stage:
            unique.setdefault((card.schema, card.rows), q)
    return tuple(unique.values())


def covers(q, packet):
    return any(can_show(q, x) for x in packet)


@cache
def minimum(stage, questions):
    if not questions:
        return ()
    pool = examples(stage)
    for n in range(1, len(pool) + 1):
        for choice in itertools.combinations(pool, n):
            if all(covers(q, choice) for q in questions):
                return choice
    raise ValueError("Cannot demonstrate one or more contrasts")


def fixed(stage):
    return minimum(stage, tuple(q for q in sorted(BANK) if REF[q] == stage))


def memory(rows, method, assignments):
    if not rows or method in ("all", "fixed"):
        return set()
    if method == "current":
        # All assignments at the most recent observation time. No arbitrary tie breaking.
        last = max(t for t, q, y in rows)
        active = {assignments[q] for t, q, y in rows if t == last}
        rows = [row for row in rows if assignments[row[1]] in active]
    if method == "latest_skill":
        latest = {REF[q]: t for t, q, y in sorted(rows)}
        rows = [(t, q, y) for t, q, y in rows if latest[REF[q]] == t]
    if method == "summary":
        # Streaming sufficient statistic. Does not store questions, grades or timestamps.
        signatures = set()
        for t, q, y in rows:
            if not y:
                signatures.add(signature(q))
        return {q for q in BANK if signature(q) in signatures}
    return {q for _, q, y in rows if not y}


@cache
def signature(q):
    return tuple(x for x in examples(REF[q]) if can_show(q, x))


def choose(stage, needed, method):
    active = tuple(sorted(q for q in needed if REF[q] == stage))
    if method == "all":
        return examples(stage)
    if method == "fixed":
        return fixed(stage)
    if method == "fixed_skip":
        # Strong template: consult all currently known gaps and delete any
        # unnecessary example, without changing the order or introducing new inputs.
        base = fixed(stage)
        for n in range(len(base) + 1):
            for packet in itertools.combinations(base, n):
                if all(covers(q, packet) for q in active):
                    return packet
        raise ValueError("The fixed plan is incomplete")
    return minimum(stage, active)


def plan(rows, method, assignments):
    if method not in METHODS:
        raise ValueError("Unknown controller")
    need = memory(rows, method, assignments)
    if method == "history_skip":
        # Allow skills with a more recent successful check to leave the review plan.
        need = memory(rows, "latest_skill", assignments)
        return {s: choose(s, need, "fixed_skip") for s in ORDER}
    return {s: choose(s, need, method) for s in ORDER}


POLICIES = ("no_inventory", "inventory", "fixed_inventory")


def stream(rows, method):
    if method not in POLICIES:
        raise ValueError("Unknown policy")
    saved = {stage: set() for stage in ORDER}
    # Reuse is optional. Scoring counts both deliveries and distinct table designs.
    total = Counter(reused=0, issued=0, distinct=0, repeated=0, requests=0)
    for _, batch in itertools.groupby(sorted(rows), key=lambda r: r[0]):
        errors = {q for _, q, y in batch if not y}
        for stage in ORDER:
            active = {q for q in errors if REF[q] == stage}
            if not active:
                continue
            total["requests"] += len(active)
            available = set() if method == "no_inventory" else saved[stage]
            pending = {q for q in active if not covers(q, available)}
            total["reused"] += len(active) - len(pending)
            packet = choose(
                stage,
                pending,
                "fixed_skip" if method == "fixed_inventory" else "history",
            )
            if method == "fixed_inventory" and not set(packet).issubset(fixed(stage)):
                raise ValueError("Edited a fixed plan")
            if not all(covers(q, available.union(packet)) for q in active):
                raise ValueError("An unsupported teaching request was passed")
            total["issued"] += len(packet)
            total["repeated"] += len(saved[stage].intersection(packet))
            saved[stage].update(packet)
    total["distinct"] = sum(map(len, saved.values()))
    return total


def execute(t, state, action, examples_chosen, requirements):
    """Reject unsound teaching packets before the existing T1 stage transition."""
    if type(action) != int or not 0 <= action < len(t["catalog"]):
        return engine.apply(t, state, action), []
    stage = t["catalog"][action]["lesson"]
    row = t["catalog"][action]
    if stage in state["evidence"] or set(row["requires"]) - set(state["evidence"]):
        return engine.apply(t, state, action), []
    if any(type(x) != int or x not in examples(stage) for x in examples_chosen):
        return engine.apply(t, state, None), []
    missing = [
        q
        for q in sorted(requirements)
        if REF[q] == stage and not covers(q, examples_chosen)
    ]
    if missing:
        state.update(
            step=state["step"] + 1,
            feedback=BANK[missing[0]].topic,
            wrong=True,
            latest_success=False,
            last_id=action,
        )
        return "needs_example", missing
    if not project.useful(stage, project.minimal(stage)):
        raise ValueError("Core project task failed")
    return engine.apply(t, state, action), []


def workbook(rows, method, assignments):
    t = task()
    requirements = {q for _, q, y in rows if not y}
    packets = plan(rows, method, assignments)
    # The initial proposal and a monotone repair for each unresolved obligation
    # are sufficient. This is a termination bound, not an experimental budget.
    state = engine.launch(t, len(ORDER) + len(requirements))
    trace = []
    revisions = 0
    added = 0
    defects = 0
    for i, stage in enumerate(ORDER):
        packet = list(packets[stage])
        while True:
            status, missing = execute(t, state, i, packet, requirements)
            trace.append({"choice": i, "status": status, "progress": state["progress"]})
            if status == "progress":
                break
            if status != "needs_example":
                raise ValueError(status)
            if tuple(packet) == packets[stage]:
                defects += len(missing)
            # The repair controller sees just the first unresolved exercise,
            # never the remaining private list or any future response.
            public_topics = tuple(
                q
                for q, card in sorted(BANK.items())
                if REF[q] == stage and card.topic == state["feedback"]
            )
            example = minimum(stage, public_topics)[0]
            if example in packet:
                raise ValueError("Nonproductive correction")
            packet.append(example)
            added += 1
            revisions += 1
    if not engine.end(state) or state["progress"] != 1:
        raise ValueError("Unfinished plan")
    project.goal()
    return {
        "first_valid": int(revisions == 0),
        "unaddressed": defects,
        "extra_reviews": revisions,
        "first_examples": sum(map(len, packets.values())),
        "examples": sum(map(len, packets.values())) + added,
        "final_stage_count": len(state["accepted"]),
    }


def future_check(visible, held, method, assignments):
    """A different question on the same skill, strictly after the available work.
    This measures whether the teaching inputs are reusable, not a treatment effect.
    """
    stats = defaultdict(int)
    for t, q, y in held:
        prior = [r for r in visible if r[0] < t]
        packet = plan(prior, method, assignments)[REF[q]]
        stats["correct" if y else "incorrect"] += 1
        stats["ready_correct" if y else "ready_incorrect"] += int(covers(q, packet))
        stats["stage_offered_correct" if y else "stage_offered_incorrect"] += int(
            bool(packet)
        )
    return stats


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def public_order(pub):
    order = []
    visited = set()

    def visit(node):
        if node in visited:
            return
        visited.add(node)
        item = next(c for c in pub["catalog"] if c["lesson"] == node)
        for parent in item["requires"]:
            visit(parent)
        order.append(node)

    visit(pub["goal"])
    return order


def audit_legacy(path):
    """Shadow baseline on unchanged V3 task IDs. An ordinary graph walk sees no private fields."""
    bank = path / "T1.jsonl"
    meta = json.loads((path / "T1.json").read_text())
    if hashlib.sha256(bank.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Unexpected task bank")
    summary = defaultdict(lambda: defaultdict(int))
    for line in bank.read_text().splitlines():
        t = json.loads(line)
        pub = engine.public_problem(t)
        order = public_order(pub)
        state = engine.launch(t, engine.C["main_budget"]["1"])
        while not engine.end(state):
            engine.perturb(t, state)
            if engine.end(state):
                break
            # The fixed lesson order is never recomputed. Skip accepted and disabled copies.
            choice = next(
                (
                    i
                    for node in order
                    if node not in state["evidence"]
                    for i, r in enumerate(pub["catalog"])
                    if r["lesson"] == node and i not in state["blocked"]
                ),
                None,
            )
            if choice is None:
                break
            engine.apply(t, state, choice)
        rec = summary[t["group"]]
        rec["tasks"] += 1
        rec["finished"] += int(state["progress"] == 1)
        rec["steps"] += state["step"]
    return [dict(mode=mode, **s) for mode, s in sorted(summary.items())]


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--v7", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    args = parser.parse_args()
    validate()
    cases, assignments = read(args.v7)
    groups = [split(c["items"]) for c in cases]
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = []
    for policy in POLICIES:
        total = Counter()
        for v, _ in groups:
            total.update(stream(v, policy))
        inventory.append({"policy": policy, **total})
    write(args.output / "stream.csv", inventory)
    records = []
    for method in METHODS:
        count = defaultdict(int)
        for visible, held in groups:
            for report in [
                workbook(visible, method, assignments),
                future_check(visible, held, method, assignments),
            ]:
                for k, n in report.items():
                    count[k] += n
        records.append(dict(policy=method, learners=len(groups), **count))
    write(args.output / "plans.csv", records)
    errors = [q for v, h in groups for _, q, y in v if y == 0]
    old = {5824744, 5824747, 5824782, 5824783, 5824786, 5824788, 5824796}
    write(
        args.output / "audit.csv",
        [
            {
                "visible": sum(len(v) for v, h in groups),
                "held": sum(len(h) for v, h in groups),
                "incorrect": len(errors),
                "distinct_issues": len(set(errors)),
                "original_option_branches": sum(q in old for q in errors),
                "runnable_analogues": sum(can_show(q, q) for q in errors),
            }
        ],
    )
    write(
        args.output / "materials.csv",
        [
            {
                "question": q,
                "stage": REF[q],
                "video": "V_" + VIDEOS[REF[q]],
                "segment": str(project.ARCHIVE[REF[q]]),
                "topic": card.topic,
                "example": json.dumps(card.rows, ensure_ascii=False),
                "reference": card.correct,
                "foil": card.contrast,
                "correct_output": json.dumps(show(q, q)["answer"], ensure_ascii=False),
                "foil_output": json.dumps(
                    show(q, q)["alternative"], ensure_ascii=False
                ),
                "feedback": card.feedback,
            }
            for q, card in sorted(BANK.items())
        ],
    )
    if args.bank:
        write(args.output / "legacy.csv", audit_legacy(args.bank))


if __name__ == "__main__":
    main()
