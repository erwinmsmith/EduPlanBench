"""Check the method-specific execution path without disclosing any learner data."""

import gzip
import json
from collections import Counter
from pathlib import Path

from .named_policy import NAMES


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inspect_run(track, row):
    """Counts model invocations in the trajectory, including cache hits and setup."""
    name = row["mode"]
    require(name in NAMES, "Unknown method")
    result = Counter(episodes=1)

    def register(events):
        roles = []
        for e in events:
            kind = e["event"]
            if kind == "call":
                roles.append(e["role"])
                result["call." + e["role"]] += 1
                result["calls"] += 1
            elif kind == "solver":
                result["solver." + e["status"]] += 1
            else:
                result[kind] += 1
        return roles

    initial = register(row["setup"])
    require(
        initial == (["schedule"] if name == "One-shot" and row["h"] else []),
        "Invalid initial plan",
    )
    for step in row["log"]:
        events = step["events"]
        roles = register(events)
        require(
            [e["key"] for e in events if e["event"] == "call"] == step["calls"],
            "Receipt ordering",
        )
        out = [e["ids"] for e in events if e["event"] == "executed"]
        require(len(out) == 1, "One environment step required")
        pick = out[0]
        if track == 2:
            require(
                pick == ([] if step["idx"] is None else [step["idx"]]),
                "Wrong tutorial move",
            )
        elif track == 1:
            require(len(pick) == len(step["actions"]), "Wrong course batch")
        else:
            require(len(pick) == 1, "Expected one practice attempt")
        result["invalid_steps"] += step["invalid"]
        if name == "One-shot":
            require(not roles, "The static calendar was revised")
        if step["options"] <= 1:
            continue
        result["decisions"] += 1
        if name == "One-shot":
            require(
                any(x["event"] == "bind" for x in events), "Missing calendar binding"
            )
        elif name == "CoT":
            require(roles == ["demonstrate"], "Missing demonstration")
        elif name == "Step-by-step":
            require(roles == ["reason", "extract"], "Missing extraction")
        elif name == "ReAct":
            require(roles == ["act"], "Broken ReAct step")
        elif name == "LLM+P":
            plans = [x for x in events if x["event"] == "solver"]
            require(
                plans and roles == ["pddl"] * len(plans), "Missing PDDL translation"
            )
            if not step["invalid"]:
                last = plans[-1]
                require(
                    last["status"] == "solved" and last["problem"],
                    "No accepted PDDL solution",
                )
                legal = [int(op[5:]) for op in last["plan"] if op.startswith("teach")]
                require(
                    pick == (sorted(legal) if track == 1 else legal[:1]),
                    "Action differs from planner",
                )
                result["solver_bound"] += 1
        elif name == "LATS" and not step["invalid"]:
            commits = [x for x in events if x["event"] == "commit_search"]
            backup = [x for x in events if x["event"] == "backup"]
            require(
                len(commits) == 1 and backup and "evaluate" in roles,
                "Search did not back up",
            )
            require(
                commits[0]["total"] == len(backup)
                and list(commits[0]["choice"]) == pick,
                "Search action mismatch",
            )
            require(
                [x["root_visits"] for x in backup] == list(range(1, len(backup) + 1)),
                "Visit counts",
            )
            result["search_bound"] += 1
            result["multi_step_search"] += int(any(x["depth"] > 1 for x in backup))
        elif name == "Plan-and-Act":
            require(roles and roles[0] in ("plan", "replan"), "Missing planner")
            if not step["invalid"]:
                require(
                    roles[-1] == "execute"
                    and any(e["event"] == roles[0] for e in events),
                    "Missing plan or executor",
                )
        elif name == "ReAcTree":
            require("node" in roles, "No active agent node")
            for event in events:
                if event["event"] == "expand":
                    result["expand." + event["flow"]] += 1
        elif name == "HiAgent":
            require("memory_action" in roles, "Missing subgoal controller")
            require(
                roles.count("summarize")
                == sum(e["event"] == "archive" for e in events),
                "Missing subgoal summary",
            )
    return result


def report(root, quarters=None, matched=False, limit=None):
    """In matched mode retain units with all methods and both practice streams."""
    totals = {name: Counter() for name in NAMES}
    included = {}
    for q in quarters or [1, 2, 3, 4]:
        for t in (1, 2, 3):
            base = Path(root) / f"q{q}" / f"T{t}"
            if not base.exists():
                continue
            blocks = {}
            for m in NAMES:
                for k in range(2 if t == 3 else 1):
                    blocks[m, k] = {
                        int(p.name.split(".")[0]): p
                        for p in (base / m).glob(f"*.{k}.json.gz")
                        if limit is None or int(p.name.split(".")[0]) <= limit
                    }
            shared = set.intersection(*(set(x) for x in blocks.values()))
            included[f"q{q}.T{t}"] = len(shared)
            for (m, k), block in blocks.items():
                for i in sorted(shared if matched else block):
                    path = block[i]
                    obj = json.loads(gzip.decompress(path.read_bytes()))
                    row = obj["run"]
                    require(
                        (
                            obj["id"],
                            obj["quarter"],
                            obj["track"],
                            row["mode"],
                            row.get("tape", 0),
                        )
                        == (i, q, t, m, k),
                        f"Wrong trajectory {path}",
                    )
                    try:
                        totals[m].update(inspect_run(t, row))
                    except ValueError as exc:
                        raise ValueError(f"{path}: {exc}") from exc
    return dict(
        matched=matched,
        limit=limit,
        complete_units=included,
        episodes=sum(v["episodes"] for v in totals.values()),
        agents=totals,
    )
