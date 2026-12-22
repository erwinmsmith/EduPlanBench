"""Paired online practice in the learner-wide, joint KT classroom."""

import numpy as np

from .course_practice import follow_up
from .paper_api import ask_action
from .paper_bank import public_head, term

INSTRUCTION = """Select one practice item to maximize expected end-of-course accuracy across all joint targets. Each item affects its own skills, including other targets that share them. Every date permits a single exercise. Stock includes this item. success estimates its probability of a correct practice reply, change forecasts the increment in the SUM of public target probabilities after this exercise, coverage counts affected target pairs. The exam items and future marks are hidden. Consider future opportunities, using the practice history provided. Return only JSON {"pick":integer} using the id of the selected option."""


def choose(t, belief, used, priority, memory, mode, api, remaining):
    # Only the public forecast and practice-response model enter action selection.
    live = [j for j in priority if used[j] < t.sizes[j]]
    if len(live) == 1 or mode in ("Agenda", "Rotate"):
        return live[0], None, 1, 0

    def skills(j):
        return {t.parts[t.owners[j]].skills[k] for k in t.queues[j][used[j]].axes}

    if mode == "Retry":
        if memory and not memory[-1]["mark"]:
            prev = set(memory[-1]["skills"])
            common = [j for j in live if skills(j) & prev]
            if common:
                return (
                    min(common, key=lambda j: (len(skills(j)), -len(prev & skills(j)))),
                    None,
                    len(common),
                    0,
                )
        return live[0], None, len(live), 0

    score = np.full(len(used), -np.inf)
    for j in live:
        score[j] = float(belief[t.owners[j]] @ t.option(j, used[j]).value)
    if mode in ("greedy", "preplan", "scheduled", "online"):
        if mode in ("online", "preplan") and remaining > 1:
            score = follow_up(
                t,
                [p[None, :] for p in belief],
                used[None, :],
                score[None, :],
                condition=mode == "online",
            )[0]
        return max(live, key=score.__getitem__), None, len(live), 0
    if mode == "Repair":
        # Reject decreases according to a public prediction only.
        viable = next((j for j in live if score[j] >= 0), None)
        return (
            viable if viable is not None else max(live, key=score.__getitem__),
            None,
            len(live),
            0,
        )

    if mode in ("Focus", "Horizon", "Switch"):
        target = skills(live[0])
        group = [j for j in live if skills(j) & target]
        local = max(group, key=score.__getitem__)
        if mode == "Focus":
            return local, None, len(group), 0
        projection = score
        if remaining > 1:
            projection = follow_up(
                t,
                [p[None, :] for p in belief],
                used[None, :],
                score[None, :],
                condition=True,
            )[0]
        far = max(live, key=projection.__getitem__)
        if mode == "Horizon" or far == local:
            return far, None, (len(live) if mode == "Horizon" else 1), 0
        live = [local, far]
    options = sorted(live)
    menu = [
        dict(id=idx, **public_head(t, j, int(used[j]), belief))
        for idx, j in enumerate(options)
    ]
    idx, key = ask_action(
        api,
        3,
        {
            "remaining": remaining,
            "targets": [goal for part in t.parts for goal in part.goals],
            "practice": memory,
            "choices": menu,
        },
        INSTRUCTION,
    )
    # The environment requires one valid exercise per date, even after invalid JSON.
    if idx is None:
        return live[0], key, len(menu), 1
    return options[idx], key, len(menu), 0


def play(t, agenda, mode, api, seed, tape):
    room = t.classroom(seed)
    order = list(agenda)
    public = [p.prior.copy() for p in t.parts]
    marginal = public.copy()
    last = public.copy()
    used = np.zeros(len(t.queues), dtype=int)
    memory = []
    log = []
    gain = 0.0
    for n, day in enumerate(t.dates):
        short = mode == "Recent"
        fixed = mode in ("preplan", "scheduled")
        j, key, options, invalid = choose(
            t,
            last if short else marginal if fixed else public,
            used,
            order,
            memory[-1:] if short else memory,
            mode,
            api,
            len(t.dates) - n,
        )
        a = int(used[j])
        op = t.option(j, a)
        item = op.update.task.item
        z = t.owners[j]
        skills = [t.parts[z].skills[k] for k in op.update.task.axes]
        delta = float(public[z] @ op.grade)
        predicted = float(public[z] @ op.value)
        y = int(room.assign(item))
        public[z] = op.update.advance(public[z][None, :], [y])[0]
        if fixed:
            marginal[z] = op.update.advance(marginal[z][None, :])[0]
        if short:
            # Integrate all previous marks given the selected exercise sequence,
            # then condition solely on the most recent realized response.
            last = marginal.copy()
            last[z] = op.update.advance(marginal[z][None, :], [y])[0]
            marginal[z] = op.update.advance(marginal[z][None, :])[0]
        gain += delta
        memory.append({"skills": skills, "mark": y})
        log.append(
            {
                "day": day,
                "item": item,
                "queue": j,
                "skills": skills,
                "mark": y,
                "forecast": predicted,
                "increment": delta,
                "count": gain,
                "key": key,
                "options": options,
                "invalid": invalid,
            }
        )
        used[j] += 1
        if mode == "Rotate":
            order.remove(j)
            order.append(j)
    finish = room.finish()
    assert len({e["item"] for e in log}) == len(t.dates)
    assert np.isclose(finish["gain"], gain) and all(
        np.allclose(a, b) for a, b in zip(room._belief, public, strict=True)
    )
    return {
        "mode": mode,
        "tape": tape,
        "h": len(t.dates),
        "size": t.goals,
        "prior": float(t.prior),
        "posterior": float(finish["expected_correct"]),
        "log": log,
    }


def episodes(data, order, api, controllers):
    t = term(data)
    # The two matched response tapes are shared across all nine teachers.
    seeds = [
        int(seed)
        for seed in np.random.SeedSequence(data[0]["seed"]).generate_state(
            2, dtype=np.uint64
        )
    ]
    return [
        play(t, order, m, api, seed, i)
        for m in controllers
        for i, seed in enumerate(seeds)
    ]
