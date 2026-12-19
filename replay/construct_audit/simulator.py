"""Hidden-state trajectory simulation. Only public training calibrations are supplied to controllers."""

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path


class Simulation:
    """Read frozen V4 JSON files. No task data or prompts are bundled."""

    def __init__(self, folder: Path):
        def load(name):
            return json.loads((folder / (name + ".json")).read_text())

        self.D = load("T3")
        self.items = load("items")
        self.models = {k: load(k) for k in ("pooled", "action")}

    def run3(self, *args, **kwargs):
        return _run(self.models, self.items, *args, **kwargs)


def chance(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:13], 16) / 2**52


@lru_cache(None)
def tape(tid, rep):
    root = tid + "|" + str(rep) + "|v4"
    # Every KC has a separate pre-drawn stream shared by all controllers.
    return [[chance(f"{root}|{k}|{j}") for j in range(55)] for k in range(12)]


def filt(m, p, i, y):
    if y is not None:
        a, b = m["E"][i]
        if not y:
            a = 1 - a
            b = 1 - b
        p = p * b / (p * b + (1 - p) * a)
    a, b = m["T"][m["B"][i]]
    return a * (1 - p) + b * p


def initialize(t, m):
    prior = []
    for c in t["kcs"]:
        p = m["pi"][t["group"]]
        for q, y in c["hist"]:
            p = filt(m, p, q, y)
        prior.append(p)
    return prior


def forecast(z, probes):
    # Match the original interpreter's left-to-right accumulation exactly.
    total = 0.0
    for j, v in zip(z, probes):
        total += v[j]
    return total / len(z)


def _run(G, M, t, rep, name, policy, h=20, planner=None, freeze=False, keep=False):
    m = G[name]
    pub = G["pooled"]
    u = tape(t["id"], rep)
    a = initialize(t, m)
    p = initialize(t, pub)
    z = [int(x[0] < v) for x, v in zip(u, a)]
    depth = [0] * 12
    pools = [r["pool"] for r in t["kcs"]]
    probes = [
        [sum(m["E"][i][j] for i in r["probe"]) / len(r["probe"]) for j in [0, 1]]
        for r in t["kcs"]
    ]
    assert all(set(r["probe"]).isdisjoint(r["pool"]) for r in t["kcs"])
    prior = forecast(z, probes)
    z0 = z[:]
    rng = random.Random(t["id"] + str(rep))
    trace = []
    plans = []
    events = []
    queue = []
    valid = 0
    ans = 0
    sc = 0.0
    up = down = 0
    err = 0
    choices = []
    cursor = 0
    for j in range(h):
        available = [k for k in range(12) if depth[k] < len(pools[k])]
        assert available
        qidx = {k: pools[k][depth[k]] for k in available}
        feedback = policy not in ("KTblind", "Blind", "Open")
        if planner:
            if (
                policy == "Event"
                and queue
                and events
                and (events[-1][1] != 1 or queue[0] not in available)
            ):
                queue = []
            if not queue:
                width = min(4, h - j)
                view = {
                    "remaining": h - j,
                    "table": [
                        [
                            k,
                            round(p[k], 3),
                            len(pools[k]) - depth[k],
                            round(M["rate"][qidx[k]], 3),
                        ]
                        for k in available
                    ],
                    "recent": events[-8:],
                }
                got, meta = planner(view, width)
                plans.append(meta)
                queue = got if got is not None else [-1] * width
            k = queue.pop(0)
        elif policy == "Fixed":
            while cursor % 12 not in available:
                cursor += 1
            k = cursor % 12
            cursor += 1
        elif policy == "Repeat":
            k = 0
        elif policy == "Random":
            k = rng.choice(available)
        elif policy == "Greedy":
            k = max(
                available,
                key=lambda k: sum(
                    v * w for v, w in zip(pub["E"][qidx[k]], (1 - p[k], p[k]))
                ),
            )
        elif policy in ["KT", "KTblind"]:
            k = min(available, key=lambda k: (p[k], k))
        else:
            raise ValueError(policy)
        choices.append(k)
        if k in qidx:
            i = qidx[k]
            valid += 1
            b = z[k]
            ix = depth[k]
            depth[k] += 1
            y = int(u[k][1 + 2 * ix] < m["E"][i][b])
            ans += y
            if not freeze:
                z[k] = int(u[k][2 + 2 * ix] < m["T"][m["B"][i]][b])
            if z[k] > b:
                up += 1
            if z[k] < b:
                down += 1
            p[k] = filt(pub, p[k], i, y if feedback else None)
            events.append([k, y if feedback else None])
            if keep:
                trace.append([k, i, y, b, z[k], p[k]])
        else:
            err += 1
            events.append([k, "invalid"])
            if keep:
                trace.append([k, "invalid"])
        sc += forecast(z, probes)
    final = forecast(z, probes)
    return {
        "id": t["id"],
        "stratum": t["group"],
        "rep": rep,
        "world": name,
        "freeze": freeze,
        "policy": policy,
        "h": h,
        "pre": prior,
        "post": final,
        "gain": 100 * (final - prior),
        "area": 100 * (sc / h - prior),
        "learned": up,
        "lost": down,
        "net": sum(z) - sum(z0),
        "nvalid": valid,
        "correct": ans,
        "invalid": err,
        "signature": hashlib.sha256(bytes(k + 1 for k in choices)).hexdigest()[:12],
        "trace": trace,
        "plans": plans,
    }
