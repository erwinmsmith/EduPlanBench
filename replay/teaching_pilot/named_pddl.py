"""LLM+P on a receding, deterministic abstraction of the public environment.

The domain is grounded by the environment. The language model translates a
teaching request to a complete problem in that domain. Only the planner binds
operators. For a stochastic class, re-ground after an observed transition.
"""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import BoundedSemaphore

PROBLEM = """Translate the teaching problem to a PDDL problem for our grounded
lesson domain. The available effects are listed per action in the operator
dictionary. The fixed domain already contains the resource preconditions.
Project a useful set of compatible instructional goals for the current deadline.
Use only listed goal predicates. Try to combine as many compatible objectives
as you can. Select outcomes, never an action id. Every problem starts active.
Only active is initially true. Example: two errors at separate positions
can be checked and later applied. The desired outcomes are done1, done7.
Return JSON {"pddl":"(define (problem lesson) (:domain edu) (:init (active)) (:goal (and (done1) (done7))))"}.
Use that exact syntax with the desired predicates for this problem."""

# Capacity limits bound solver resources, never classroom time or scores.
SLOTS = BoundedSemaphore(3)


def ground(s):
    preds = {"active"}
    operators = []
    effects = {}
    bindings = {}

    def add(name, pre, gain, locks=(), prior=()):
        preds.update(pre + gain + list(locks) + list(prior))

        def atom(k):
            return "(" + k + ")"

        req = " ".join(map(atom, pre)) + "".join(
            " (not " + atom(x) + ")" for x in locks
        )
        eff = " ".join(map(atom, gain + list(locks)))
        operators.append(
            f"(:action {name} :parameters () :precondition (and {req}) :effect (and {eff}))"
        )

    def bind(row, goals, locks):
        i = row["id"]
        name = "teach" + str(i)
        add(name, ["active"], goals, locks)
        effects[str(i)] = goals.copy()
        bindings[name] = i

    if s.track == 1:
        for r in s.choices:
            e = str(r["error"])
            i = str(r["id"])
            busy = ["error" + e, "slot" + str(r["probe"])]
            if r["stage"] == "transfer":
                bind(r, ["done" + e], busy)
            else:
                bind(r, ["checked" + e, "route" + i], busy)
                for k in r["later"]:
                    add(
                        "apply" + i + "at" + str(k),
                        ["route" + i],
                        ["done" + e],
                        ["slot" + str(k)],
                    )
                    effects[str(i)].append("done" + e)
        desc = "Aim for doneE for each attainable error E. Check routes need a later application. A slot and an error are each exclusive. Prioritize likely transfers. checkedE is intermediate."
    elif s.track == 2:
        remaining = s.info["remaining"]
        for r in s.choices:
            person = str(r.get("learner", 0))
            q = r.get("quantity") or "general"
            g = []
            if r.get("return_now"):
                g.append("delivered" + person)
            g += ["share" + x for x in r.get("new_shared_inputs", ())]
            if r.get("new_assignment"):
                g.append("task" + person + r["new_assignment"])
            if not g:
                g = ["work" + person + re.sub("[^a-z]", "", r["action"]) + q]
            bind(r, g, ["used" + str(r["id"])])
        # These are visibly supported implications, not hypothetical student replies.
        for learner in s.info["group"]:
            j = str(learner["learner"])
            deps = learner["missing_for_current_work"]
            req = [
                "share" + q
                for q in deps
                if q != s.info["goal"] and q not in s.info["complete"]
            ]
            if req and all(q in preds for q in req):
                add("prepare" + j, req, ["prepared" + j])
                effects["prepare" + j] = ["prepared" + j]
        desc = f"Budget {remaining} periods. Deliver and prepare individual solutions or create useful assignments. preparedJ needs the shared inputs missing for learner J. Every operator takes a period. Use at most this many periods."
    else:
        for r in s.choices:
            g = ["skill" + str(k) for k in r["skills"]]
            if len(g) > 1:
                g += ["pair" + "x".join(map(str, r["skills"]))]
            bind(r, g, ["used" + str(r["id"])])
        desc = f"Choose a set of skills to practise in {s.info['remaining']} dates. Skill coverage is an intermediate objective. Use forecasts and the learner targets to favor likely gains. Each practice operator uses one date."
    domain = (
        "(define (domain edu) (:requirements :strips :negative-preconditions) (:predicates "
        + " ".join("(" + p + ")" for p in sorted(preds))
        + ")\n"
        + "\n".join(operators)
        + ")"
    )
    return domain, bindings, effects, desc


def valid(text, effects):
    if not isinstance(text, str):
        return None
    x = "".join(text.lower().split())
    m = re.fullmatch(
        r"\(define\(problemlesson\)\(:domainedu\)\(:init\(active\)\)\(:goal\(and((?:\([a-z][a-z0-9]*\))+)\)\)\)",
        x,
    )
    if not m:
        return None
    goals = re.findall(r"\(([a-z][a-z0-9]*)\)", m[1])
    if not set(goals) <= set(g for a in effects.values() for g in a):
        return None
    return (
        "(define (problem lesson) (:domain edu) (:init (active)) (:goal (and "
        + " ".join("(" + g + ")" for g in dict.fromkeys(goals))
        + ")))"
    )


def downward(domain, problem):
    fd = Path(os.environ.get("EDUPLAN_DOWNWARD", "fd/fast-downward.py")).resolve()
    if not fd.is_file():
        raise FileNotFoundError(fd)
    with SLOTS, tempfile.TemporaryDirectory(prefix="edu-fd-") as td:
        d = Path(td)
        (d / "domain.pddl").write_text(domain)
        (d / "p.pddl").write_text(problem)
        cmd = [
            sys.executable,
            str(fd),
            "--alias",
            "seq-opt-fdss-1",
            "--search-time-limit",
            "30s",
            "--plan-file",
            "plan",
            "domain.pddl",
            "p.pddl",
        ]
        try:
            res = subprocess.run(
                cmd, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=55
            )
        except subprocess.TimeoutExpired:
            return [], "timeout"
        plans = []
        for p in d.glob("plan*"):
            path = re.findall(r"^\(([a-z0-9]+)\s*\)", p.read_text(), re.MULTILINE)
            if path:
                plans.append(path)
        if plans:
            return min(plans, key=lambda x: (len(x), x)), "solved"
        if res.returncode in (10, 11, 12, 20, 21, 22, 23, 24):
            return [], "no-plan-" + str(res.returncode)
        raise RuntimeError(
            "Fast Downward failed "
            + str(res.returncode)
            + " "
            + res.stdout.decode(errors="replace")[-450:]
        )


def select(agent, state):
    domain, mapping, effects, desc = ground(state)
    request = dict(observation=state.info, operator_effects=effects, requirements=desc)
    prompt = PROBLEM
    if state.track == 2:
        prompt = (
            prompt.replace(
                "two errors at separate positions\ncan be checked and later applied",
                "two learners can receive their own handouts",
            )
            .replace("done1", "delivered1")
            .replace("done7", "delivered2")
        )
    if state.track == 3:
        prompt = (
            prompt.replace(
                "two errors at separate positions\ncan be checked and later applied",
                "practice offers skills 1 and 7",
            )
            .replace("done1", "skill1")
            .replace("done7", "skill7")
        )
    prompt += " Aim for the next coherent teaching milestone within available time. Limit the goal predicates to those reachable together. If the solver reports failure, translate just ONE of the listed reachable outcome predicates."
    for retry in range(3):
        r = agent.call("pddl", prompt, request)
        problem = valid(r.get("pddl"), effects)
        plan, status = downward(domain, problem) if problem else ([], "syntax")
        ids = [mapping[a] for a in plan if a in mapping]
        ids = ids if state.track == 1 else ids[:1]
        if (
            status == "solved"
            and state.track != 1
            and len(plan) > state.info["remaining"]
        ):
            status = "exceeds-deadline"
        agent.record(
            "solver",
            alias="seq-opt-fdss-1",
            problem=problem,
            domain_sha256=hashlib.sha256(domain.encode()).hexdigest(),
            plan=plan,
            status=status,
        )
        if (
            ids
            and state.legal(ids)
            and (state.track == 1 or len(plan) <= state.info["remaining"])
        ):
            return tuple(sorted(ids))
        if retry == 1:
            # Re-translate the failed problem, keeping the same action space.
            prompt = 'Translate one reachable near-term education goal to a PDDL problem. Select exactly one listed predicate from the remaining effects, replacing PRED below. JSON {"pddl":"(define (problem lesson) (:domain edu) (:init (active)) (:goal (and (PRED))))"}.'
        request = dict(
            request,
            correction={
                "status": status,
                "problem": r.get("pddl"),
                "advice": "Choose fewer compatible listed goals that fit the deadline. No route or action id. Use the exact example syntax.",
            },
        )
    return None
