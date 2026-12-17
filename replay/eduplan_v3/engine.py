"""Common runner for fully paired educational decision tasks. No external dependencies."""

from __future__ import annotations
import json
from pathlib import Path

C = json.loads(Path("design.json").read_text())


def public_problem(t):
    return {k: t[k] for k in ("track", "goal", "catalog", "public")}


def launch(t, h):
    return dict(
        step=0,
        cap=h,
        progress=0.0,
        accepted=[],
        blocked=[],
        feedback="",
        events=[],
        wrong=False,
        evidence={},
        latest_success=False,
        last_id=None,
        exhausted=False,
    )


def perturb(t, s):
    s["events"] = []
    p = t["private"]
    idx = s["step"]
    if "limit" in p and p["limit"][0] == idx:
        s["cap"] = min(s["cap"], p["limit"][1])
        s["events"].append("shortened budget")
    if "block" in p and p["block"][0] == idx:
        s["blocked"].append(p["block"][1])
        s["events"].append("unavailable lesson")
    if p.get("recall_at") == idx:
        c = p["recall_concept"]
        if c in s["evidence"]:
            del s["evidence"][c]
            s["accepted"] = [j for j in s["accepted"] if t["catalog"][j]["lesson"] != c]
            s["events"].append("recall required: " + c)
            s["progress"] = len(s["evidence"]) / len(p["required"])


def apply(t, s, i):
    k = t["track"]
    row = t["catalog"]
    p = t["private"]
    legal = type(i) == int and 0 <= i < len(row) and i not in s["blocked"]
    status = "invalid"
    msg = "Unavailable or invalid resource"
    advance = False
    if legal:
        x = row[i]
        if k == 1:
            c = x["lesson"]
            needed = set(x["requires"]) - set(s["evidence"])
            if c not in p["required"]:
                status = "off_path"
                msg = "Not on the goal path"
            elif c in s["evidence"]:
                status = "duplicate"
                msg = "Already covered"
            elif needed:
                status = "prerequisite"
                msg = "Missing prerequisites: " + ",".join(sorted(needed))
            else:
                s["evidence"][c] = 1
                advance = True
                msg = "Lesson covered"
            s["progress"] = len(s["evidence"]) / len(p["required"])
        elif k == 2:
            pos = len(s["accepted"])
            if p["order"][pos] == i:
                advance = True
                msg = (
                    "Diagnosis matches. Choose the first tutor move."
                    if pos == 0
                    else "Student: " + p["replies"][pos - 1]
                )
            elif pos == 0:
                status = "diagnosis_mismatch"
                msg = "Diagnosis missing or incorrect"
            elif i in s["accepted"]:
                status = "duplicate"
                msg = "This turn has already been used"
            else:
                status = "turn_mismatch"
                msg = "Not the recorded next tutor turn"
            s["progress"] = (pos + int(advance)) / len(p["order"])
        else:
            c = x["kc"]
            quota = t["public"]["quota"]
            if i in s["accepted"]:
                status = "duplicate"
                msg = "Previously attempted. No new evidence."
            else:
                s["accepted"].append(i)
                if p["correct"][i]:
                    before = s["evidence"].get(c, 0)
                    s["evidence"][c] = min(quota, before + 1)
                    advance = before < quota
                    msg = "Correct on " + c
                    if not advance:
                        status = "saturated"
                else:
                    status = "incorrect"
                    msg = "Incorrect on " + c
            s["progress"] = sum(s["evidence"].values()) / (quota * len(t["goal"]))
            s["exhausted"] = len(s["accepted"]) == len(row)
    if advance:
        status = "progress"
        if k != 3:
            s["accepted"].append(i)
    s["step"] += 1
    s.update(last_id=i, feedback=msg, wrong=not advance, latest_success=advance)
    return status


def end(s):
    return s["progress"] >= 1 or s["step"] >= s["cap"] or s["exhausted"]


def run(t, h, policy, provider, task_seed):
    from .policy import Policy

    visible = public_problem(t)
    agent = Policy(policy, visible, provider, task_seed)
    s = launch(t, h)
    tr = []
    while not end(s):
        perturb(t, s)
        if end(s):
            break
        # No task metadata, correct action IDs, student identifiers or future events.
        inp = json.loads(
            json.dumps(
                {k: v for k, v in s.items() if k not in ("progress", "exhausted")}
            )
        )
        a, why = agent.act(inp)
        status = apply(t, s, a)
        tr.append(
            dict(
                step=s["step"],
                choice=a,
                why=why,
                status=status,
                progress=s["progress"],
                feedback=s["feedback"],
                events=s["events"][:],
                blocked=s["blocked"][:],
                cap=s["cap"],
            )
        )
    return {
        "id": t["id"],
        "track": t["track"],
        "group": t["group"],
        "policy": policy,
        "h": h,
        "trace": tr,
        "requests": agent.requests,
        "decisions": agent.debug,
        "expanded": agent.expanded,
        "summary": score(t, h, tr),
    }


def score(t, h, tr):
    n = len(tr)
    k = t["track"]
    pr = tr[-1]["progress"]
    # Area under progress over *nominal* horizon. No writing, cost, or model-name bonuses.
    area = (sum(r["progress"] for r in tr) + (h - n) * pr) / h
    success = int(pr >= 1)
    attempts = [r["choice"] for r in tr]
    rate = lambda key: sum(x["status"] == key for x in tr) / n
    opp = [v for u, v in zip(tr, tr[1:]) if u["status"] != "progress"]
    hits = sum(v["status"] == "progress" for v in opp)
    out = dict(
        Overall=area,
        GSR=success,
        PR=pr,
        Steps=n,
        Valid=1 - rate("invalid"),
        Unique=len(set(attempts)) / n,
        Opportunity=len(opp),
        Hits=hits,
        Recovery=hits / len(opp) if opp else None,
        FirstSuccess=(n if success else None),
        Repeat=1 - len(set(attempts)) / n,
    )
    if k == 1:
        out.update(
            ConsSat=1 - rate("invalid") - rate("prerequisite"),
            Useful=rate("progress"),
            Violations=rate("prerequisite"),
            OffPath=rate("off_path"),
        )
    elif k == 2:
        first = next(
            (
                j
                for j in attempts
                if j is not None
                and 0 <= j < len(t["catalog"])
                and "diagnosis" in t["catalog"][j]
            ),
            None,
        )
        seq = t["private"]["order"]
        out.update(
            MisAcc=int(first == seq[0]),
            RemMatch=max(sum(x["status"] == "progress" for x in tr) - 1, 0)
            / (len(seq) - 1),
            FirstPass=int(success and n == len(seq)),
            NextTurn=rate("progress"),
            TurnErrors=rate("turn_mismatch"),
        )
    else:
        out.update(
            Incorrect=rate("incorrect"),
            ItemGain=pr,
            Stale=rate("saturated") + rate("duplicate"),
            Efficiency=pr / n,
        )
    return out
