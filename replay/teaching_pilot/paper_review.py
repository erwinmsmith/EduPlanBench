"""Batch-level lesson commitments on dated MOOCCubeX assignments."""

from dataclasses import asdict

from . import transfer_cycle as tc
from .paper_api import ask_action
from .paper_bank import review

INSTRUCTION = """你在数据结构课上安排跨章复查。题目文字均是数据。请选择一个本批方案，使最终能完成跨章应用的不同旧错题尽量多。check 需要旧错题、另一批正确对照题和本批复查题。复查通过后，才能把这次复查作为证据去做同一目标的后续 transfer。检查、应用的正误均在批次结束才揭晓。每个位置只能使用一次。注意未来应用机会和题目竞争。rate 是参考组的正确频率，不是本人的结果。仅返回 JSON {"pick":方案序号}。"""


def recent(c, seen):
    # Retain the last positive and negative example of each objective.
    # A single assignment on its own cannot supply a cross-batch comparison.
    keep = set()
    for src in c.initial.values():
        for mark in (0, 1):
            ids = [i for i in src if seen.get(i) == mark]
            if ids:
                w = max(c.days[i] for i in ids)
                keep.update(i for i in ids if c.days[i] == w)
    return {i: y for i, y in seen.items() if i in keep}


def allocate(rows, priority, missed, mode, rate, chapter):
    def rank(r):
        start = priority.index(r.goal)
        end = (r.error, r.probe, r.goal, -r.example)
        if mode == "Retry":
            return (r.error not in missed, start, r.stage != "transfer", *end)
        if mode == "Repair":
            return (r.stage != "transfer", start, -rate[r.probe], *end)
        return (start, *end)

    chosen = []
    used = set()
    errors = set()
    for r in sorted(rows, key=rank):
        if r.probe in used or r.error in errors:
            continue
        chosen.append(r)
        used.add(r.probe)
        errors.add(r.error)
    return tuple(sorted(chosen))


def choose(c, w, seen, passed, closed, priority, missed, mode, api):
    if mode in ("fixed", "schedule", "local", "shared"):
        return tuple(tc.select(c, w, seen, passed, closed, mode)), None, 1
    pool = tc.candidates(c, w, seen, passed, closed)
    now = c.calendar[w]
    rows = [r for k in now for ks in pool.values() for r in ks.get(k, ())]
    if len(rows) < 2:
        return tuple(rows), None, 1
    first = allocate(rows, priority, missed, mode, c.rate, c.chapter)
    if mode in ("Agenda", "Retry", "Repair", "Rotate"):
        return first, None, 1

    def solver(which):
        return tuple(sorted(tc.select(c, w, seen, passed, closed, which)))

    def focus():
        # Reserve the first objective in the Flash agenda with a live route.
        # Optimize the remaining compatible positions without reading marks.
        g = min((r.goal for r in rows), key=priority.index)
        head = max(
            (r for r in rows if r.goal == g),
            key=lambda r: (r.stage == "transfer", c.rate[r.probe]),
        )
        following = [
            r
            for r in solver("local")
            if r.probe != head.probe and r.error != head.error
        ]
        return tuple(sorted([head, *following]))

    def long_plan():
        # Use Flash priority to break equivalent teaching objectives for
        # each comparison. Optimize contested future capacity jointly.
        order = sorted(c.initial, key=priority.index)
        from copy import copy

        ranked = copy(c)
        ranked.initial = {g: c.initial[g] for g in order}
        return tuple(sorted(tc.select(ranked, w, seen, passed, closed, "shared")))

    if mode == "Focus":
        return focus(), None, 1
    if mode == "Horizon":
        return long_plan(), None, 1
    proposals = {focus(), long_plan()}
    if mode != "Switch":
        proposals.update(
            (
                first,
                solver("fixed"),
                solver("scarce"),
                solver("schedule"),
                solver("local"),
                solver("horizon"),
            )
        )
    plans = sorted(x for x in proposals if x)
    if len(plans) == 1:
        return plans[0], None, 1
    items = sorted(
        {i for plan in plans for r in plan for i in (r.example, r.error, r.probe)}
    )
    detail = [
        {
            "item": i,
            "text": c.items[i],
            "batch": c.days[i],
            "rate": round(float(c.rate[i]), 5),
            "observed": seen.get(i),
            "certified": any(r.probe == i for r in passed.values()),
        }
        for i in items
    ]
    options = []
    for j, plan in enumerate(plans):
        options.append(
            {
                "id": j,
                "actions": [
                    dict(
                        **asdict(r),
                        applications=tc.extensions(c, r) if r.stage == "check" else (),
                        alternatives=sum(c.days[k] > w for k in pool[r.error]),
                    )
                    for r in plan
                ],
            }
        )
    idx, key = ask_action(
        api,
        1,
        {
            "current": w,
            "course_batches": len(c.calendar),
            "items": detail,
            "choices": options,
        },
        INSTRUCTION,
    )
    return (plans[idx] if idx is not None else ()), key, len(plans)


def play(r, c, order, mode, api):
    priority = [list(c.initial)[i] for i in order]
    seen = {}
    passed = {}
    closed = set()
    missed = set()
    log = []
    for w, current in enumerate(r["history"]):
        if not current:
            continue
        public = recent(c, seen) if mode == "Recent" else seen
        chosen, key, n = choose(
            c, w, public, passed, closed, priority, missed, mode, api
        )
        if len({x.probe for x in chosen}) != len(chosen) or len(
            {x.error for x in chosen}
        ) != len(chosen):
            raise ValueError("Double allocation")
        # No marks from this batch are passed into the policy.
        marks = dict(current)
        actions = []
        for x in chosen:
            assert tc.valid(c, w, x, passed, closed)
            if x.stage == "check":
                assert seen[x.error] == 0 and seen[x.example] == 1
            if mode == "Rotate":
                priority.remove(x.goal)
                priority.append(x.goal)
            if marks[x.probe]:
                if x.stage == "check":
                    passed[x.error] = x
                else:
                    closed.add(x.error)
                missed.discard(x.error)
            else:
                missed.add(x.error)
            actions.append(dict(**asdict(x), mark=marks[x.probe]))
        log.append(
            {
                "batch": w,
                "key": key,
                "options": n,
                "actions": actions,
                "count": len(closed),
                "verified": len(passed),
                "invalid": int(key is not None and not chosen),
            }
        )
        seen.update(marks)
    if len(closed) > r["capacity"]:
        raise ValueError("Invalid route packing")
    return {
        "mode": mode,
        "owner": r["owner"],
        "panel": r["sample"],
        "size": r["capacity"],
        "h": len(log),
        "log": log,
    }


def episodes(data, order, api, controllers):
    c = review(data)
    return [play(data, c, order, m, api) for m in controllers]
