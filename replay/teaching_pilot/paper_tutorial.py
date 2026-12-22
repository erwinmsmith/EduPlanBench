"""Nine implemented teachers in the multi-visit MathDial classroom."""

from dataclasses import asdict

from .casebook_room import INSTRUCTION
from .clinic_plan import decision
from .clinic_study import result
from .paper_api import ask_action
from .paper_bank import room, steps


def choose(b, topic, menu, remaining, order, retry, mode, api):
    if mode in ("order", "final", "plan", "reserve"):
        return decision(b, menu, mode, remaining), None, len(menu)
    if len(menu) == 1:
        return 0, None, 1
    recent = "personal" if mode == "Recent" else False
    if mode in ("Live", "Recent"):
        idx, key = ask_action(
            api, 2, b.view(topic.draft, menu, remaining, recent), INSTRUCTION
        )
        return idx, key, len(menu)

    active = [
        j for j in order if j not in b.delivered and any(m.pupil == j for m in menu)
    ]
    focus = next((j for j in retry if j in active), None) if mode == "Retry" else None
    if focus is None:
        focus = next(iter(active), None)
    ids = [i for i, m in enumerate(menu) if m.pupil == focus] or list(range(len(menu)))

    def select(indices, rule):
        return indices[decision(b, [menu[i] for i in indices], rule, remaining)]

    def local():
        return select(ids, "plan")

    def foresight():
        # A handout for another learner, or an input they can share, can
        # preempt the priority learner. Rank the subset over the remaining time.
        eligible = [
            i
            for i, m in enumerate(menu)
            if i in ids
            or m.method not in ("ask", "listen", "wait")
            or b.cue(m.pupil) is not None
            and m.pupil not in b.working
        ]
        return select(eligible, "reserve")

    if mode == "Switch":
        options = sorted({local(), foresight()})
        if len(options) == 1:
            return options[0], None, 1
        idx, key = ask_action(
            api,
            2,
            b.view(topic.draft, [menu[i] for i in options], remaining),
            INSTRUCTION,
        )
        return (options[idx] if idx is not None else None), key, len(options)
    if mode == "Focus":
        return local(), None, len(ids)
    if mode == "Horizon":
        return foresight(), None, len(menu)
    if mode == "Repair":
        ready = [i for i, m in enumerate(menu) if b.preview(m).get("return_now")]
        if ready:
            who = next(j for j in order if any(menu[i].pupil == j for i in ready))
            ids = [i for i in ready if menu[i].pupil == who]
    elif mode == "Retry" and retry:
        return select(ids, "final"), None, len(ids)
    return select(ids, "order"), None, len(ids)


def play(topic, agenda, mode, api, quarter=4):
    b = room(topic)
    h = steps(max(map(len, b.records)), quarter)
    order = list(agenda)
    retry = []
    log = []
    for step in range(h):
        if len(b.delivered) == len(order):
            break
        menu = b.menu(recent="personal" if mode == "Recent" else False)
        if not menu:
            break
        i, key, n = choose(b, topic, menu, h - step, order, retry, mode, api)
        m = menu[i] if i is not None else None
        before = set(b.delivered)
        old = set(b.posted)
        player = m.pupil if m else -1
        work = b.teach(m) if m else None
        called = b.advance(m)
        if player >= 0:
            if mode == "Rotate":
                order.remove(player)
                order.append(player)
            if player in retry:
                retry.remove(player)
            if player not in b.delivered and not set(b.posted) - old:
                retry.insert(0, player)
        log.append(
            {
                "period": step + 1,
                "idx": i,
                "key": key,
                "options": n,
                "legal": len(menu),
                "move": asdict(m) if m else None,
                "lesson": work,
                "called": called,
                "added": [
                    asdict(x) for a, (x, _, _) in b.posted.items() if a not in old
                ],
                "delivered": sorted(set(b.delivered) - before),
                "withdrawn": sorted(before - set(b.delivered)),
                "count": len(b.delivered),
            }
        )
    scores = [result(b, j) for j in range(len(order))]
    packets = [
        {"pupil": j, "period": at, "lines": [asdict(x) for x in packet]}
        for j, (at, packet) in sorted(b.delivered.items())
    ]
    assert sum(x["complete"] for x in scores) == len(packets)
    for packet in packets:
        known = set()
        for r in packet["lines"]:
            assert set(r["needs"]) <= known
            known.add(r["step"])
        assert packet["lines"][-1]["pupil"] == packet["pupil"]
    return {
        "mode": mode,
        "h": h,
        "size": len(order),
        "unit": topic.unit,
        "log": log,
        "scores": scores,
        "packets": packets,
    }


def episodes(data, order, api, controllers, quarter=4):
    return [play(data, order, m, api, quarter) for m in controllers]
