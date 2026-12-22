"""Execute the original named baselines against the frozen grading environments."""

from dataclasses import asdict

import numpy as np

from . import named_world as world
from . import transfer_cycle as tc
from .clinic_study import result
from .named_policy import Agent
from .paper_bank import public_head, review, room, steps, term
from .paper_tables import measure


def batch(r, a):
    c = review(r)
    seen = {}
    cert = {}
    closed = set()
    log = []
    labels = list(c.lessons)
    h = sum(bool(day) for day in r["history"])
    a.setup(
        dict(
            horizon=h,
            objectives=labels,
            calendar=[
                dict(
                    id=j,
                    goal=g,
                    lesson=c.lessons[g],
                    check_batches=[c.days[i] for i in c.initial[g]],
                    application_batches=[c.days[i] for i in c.final[g]],
                )
                for j, g in enumerate(labels)
            ],
            returns=[i for i, d in enumerate(c.calendar) if d],
        )
    )
    initial = a.trace
    for w, current in enumerate(r["history"]):
        if not current:
            continue
        state, moves = world.course(c, w, seen, cert, closed)
        ids = a.act(state)
        chosen = [moves[i] for i in ids]
        marks = dict(current)
        out = []
        for x in chosen:
            assert tc.valid(c, w, x, cert, closed)
            if x.stage == "check":
                assert seen[x.error] == 0 and seen[x.example] == 1
            if marks[x.probe]:
                if x.stage == "check":
                    cert[x.error] = x
                else:
                    closed.add(x.error)
            out.append(dict(**asdict(x), mark=marks[x.probe]))
        entry = dict(
            batch=w,
            options=len(moves),
            actions=out,
            count=len(closed),
            verified=len(cert),
        )
        a.observe(
            dict(
                batch=w,
                marks=[[x.probe, marks[x.probe]] for x in chosen],
                failed=any(not marks[x.probe] for x in chosen),
                closed=len(closed),
            ),
            entry,
        )
        seen.update(marks)
        log.append(entry)
    assert len(closed) <= r["capacity"]
    return dict(
        mode=a.name,
        owner=r["owner"],
        panel=r["sample"],
        size=r["capacity"],
        h=h,
        setup=initial,
        log=log,
    )


def tutorial(topic, quarter, a):
    b = room(topic)
    h = steps(max(map(len, b.records)), quarter)
    a.setup(dict(horizon=h, opening=world.tutorial(b, topic.draft, [], h).info))
    initial = a.trace
    log = []
    for step in range(h):
        if len(b.delivered) == len(b.records):
            break
        menu = b.menu()
        if not menu:
            break
        state = world.tutorial(b, topic.draft, menu, h - step)
        ids = a.act(state)
        i = ids[0] if ids else None
        m = menu[i] if ids else None
        before = set(b.delivered)
        old = set(b.posted)
        work = b.teach(m) if m else None
        called = b.advance(m)
        added = [asdict(x) for k, (x, _, _) in b.posted.items() if k not in old]
        delivered = sorted(set(b.delivered) - before)
        lost = sorted(before - set(b.delivered))
        entry = dict(
            period=step + 1,
            idx=i,
            options=len(menu),
            legal=len(menu),
            move=asdict(m) if m else None,
            lesson=work,
            called=called,
            added=added,
            delivered=delivered,
            withdrawn=lost,
            count=len(b.delivered),
        )
        # Reuse the public rendering to keep student numbers redacted everywhere.
        view = b.view(topic.draft, [], h - step - 1)
        replies = {
            str(j + 1): view["group"][j]["history"][-1]
            for j in called
            if view["group"][j]["history"]
        }
        a.observe(
            dict(
                delivered=[j + 1 for j in delivered],
                withdrawn=[j + 1 for j in lost],
                added=len(added),
                replies=replies,
                failed=bool(lost) or not (added or delivered or replies),
            ),
            entry,
        )
        log.append(entry)
    scores = [result(b, j) for j in range(len(b.records))]
    packets = [
        dict(pupil=j, period=k, lines=[asdict(x) for x in seq])
        for j, (k, seq) in sorted(b.delivered.items())
    ]
    for pkt in packets:
        known = set()
        for line in pkt["lines"]:
            assert set(line["needs"]) <= known
            known.add(line["step"])
        assert pkt["lines"][-1]["pupil"] == pkt["pupil"]
    return dict(
        mode=a.name,
        h=h,
        size=len(b.records),
        unit=topic.unit,
        log=log,
        setup=initial,
        scores=scores,
        packets=packets,
    )


def practice(data, tape, a):
    t = term(data)
    seed = int(
        np.random.SeedSequence(data[0]["seed"]).generate_state(2, dtype=np.uint64)[tape]
    )
    classroom = t.classroom(seed)
    belief = [p.prior.copy() for p in t.parts]
    used = np.zeros(len(t.queues), dtype=int)
    log = []
    gain = 0.0
    a.setup(
        dict(
            horizon=len(t.dates),
            targets=[g for p in t.parts for g in p.goals],
            queues=[
                dict(id=j, **public_head(t, j, 0, belief)) for j in range(len(used))
            ],
        )
    )
    initial = a.trace
    for n, day in enumerate(t.dates):
        state, queues = world.practice(t, belief, used, len(t.dates) - n)
        ids = a.act(state)
        j = queues[ids[0]]
        op = t.option(j, int(used[j]))
        item = op.update.task.item
        z = t.owners[j]
        skills = [t.parts[z].skills[k] for k in op.update.task.axes]
        delta = float(belief[z] @ op.grade)
        predicted = float(belief[z] @ op.value)
        y = int(classroom.assign(item))
        belief[z] = op.update.advance(belief[z][None, :], [y])[0]
        gain += delta
        entry = dict(
            day=day,
            item=item,
            queue=j,
            skills=skills,
            mark=y,
            forecast=predicted,
            increment=delta,
            count=gain,
            options=len(queues),
        )
        a.observe(dict(mark=y, skills=skills, failed=not bool(y)), entry)
        used[j] += 1
        log.append(entry)
    end = classroom.finish()
    assert np.isclose(end["gain"], gain) and len(set(x["item"] for x in log)) == len(
        log
    )
    assert all(
        np.allclose(p, q) for p, q in zip(classroom._belief, belief, strict=True)
    )
    return dict(
        mode=a.name,
        tape=tape,
        h=len(log),
        size=t.goals,
        prior=float(t.prior),
        posterior=float(end["expected_correct"]),
        log=log,
        setup=initial,
    )


def run(track, data, q, mode, api, tape=0):
    a = Agent(mode, track, api)
    if track == 1:
        row = batch(data, a)
    elif track == 2:
        row = tutorial(data, q, a)
    else:
        row = practice(data, tape, a)
    measure(track, row)
    return row
