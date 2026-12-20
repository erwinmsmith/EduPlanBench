"""Run real handout construction on MathDial work, with one teaching reply per turn."""

import argparse
from collections import Counter
from pathlib import Path

from construct_audit.dialogue import save

from .claim_lesson import read_claims
from .claim_reader import infer
from .fading import evidence, lessons
from .guided_work import Action, Workshop, solve, transfer_tasks


class Tutor:
    def __init__(self, case, mode):
        self.mode = mode
        self.memory = {}
        self.partial = {}
        self.archive = []
        self.rejected = set()
        names = {step[0]: k for k, step in enumerate(case["steps"])}
        downstream = [set() for _ in names]
        for i, (_, _, *args) in reversed(list(enumerate(case["steps"]))):
            for a in args:
                if isinstance(a, str):
                    downstream[names[a]].update({i} | downstream[i])
        self.impact = list(map(len, downstream))

    def choose(self, t, view, codes):
        if self.mode == "current":
            self.memory.clear()
            self.partial.clear()
            self.archive.clear()
        for n, code in enumerate(codes):
            if code == "-":
                continue
            k = int(code[0])
            if code[1] in "mwa":
                self.memory.pop(k, None)
                self.partial.pop(k, None)
            elif code[1] == "c" and k not in view["supplied"]:
                self.memory[k] = (t, n)
            if code[1] in "mw":
                self.partial[k] = Action(
                    "rebuild" if code[1] == "m" else "elicit", k, (t, n)
                )
            if code[1] in "mw":
                self.archive.append(self.partial[k])
            if code[1] in "va" and k not in view["supplied"]:
                self.partial[k] = Action(
                    "calculate" if code[1] == "a" else "relate", k, (t, n)
                )
        ready = sorted(view["ready"], key=lambda k: (-self.impact[k], k))
        if not ready:
            if self.mode not in ("demonstrate", "retrieve"):
                for job in reversed(self.archive):
                    if (
                        job.step in view["demonstrations"]
                        and job.line not in self.rejected
                    ):
                        return job
            return None
        if self.mode == "demonstrate":
            return Action("work", ready[0])
        for k in ready:
            if k in self.memory and self.memory[k] not in self.rejected:
                return Action("cite", k, self.memory[k])
        if self.mode != "retrieve":
            for k in ready:
                if (
                    k in self.partial
                    and self.partial[k].line not in self.rejected
                    and self.partial[k].verb in ("rebuild", "elicit")
                ):
                    return self.partial[k]
        if self.mode != "retrieve" and view["remaining"] >= view["missing"]:
            for k in ready:
                if k not in view["requests"] and k not in view["supplied"]:
                    return Action("ask", k)
            if any(k in view["requests"] for k in ready):
                return None
        for k in ready:
            if (
                k in self.partial
                and self.partial[k].line not in self.rejected
                and k not in view["supplied"]
                and self.partial[k].verb in ("relate", "calculate")
            ):
                return self.partial[k]
        return Action("work", ready[0])


def run(c, s, probes, truth, help_log, readings, mode):
    env = Workshop(c, s.turns, truth, help_log, probes)
    policy = Tutor(c, mode)
    initial = set(env.targets)
    for t, pred in enumerate(readings):
        view = env.receive()
        matched = {
            int(code[0]): n
            for n, code in enumerate(pred)
            if code != "-" and code[1] == "c" and int(code[0]) in view["requests"]
        }
        view["ready"], view["missing"] = env.attach(matched)
        action = policy.choose(t, view, pred)
        start = len(env.events)
        backup = None
        if (
            action is not None
            and action.line is not None
            and action.step not in view["demonstrations"]
        ):
            can_wait = (
                view["remaining"] >= view["missing"]
                and action.step not in view["requests"]
                and action.step not in view["supplied"]
                and mode != "retrieve"
            )
            backup = Action("ask" if can_wait else "work", action.step)
        env.submit(action, otherwise=backup)
        if env.events[start][0] == "unsupported":
            policy.rejected.add(action.line)
    pages = env.handout()
    out = solve(pages)
    if any(env.values[k] != v for k, v in out.items()):
        raise ArithmeticError("Inconsistent worksheet")
    _, available = env.ready()
    authored = {k for k in available if env.pages[k].kind in ("retrieved", "elicited")}
    follow = transfer_tasks(pages)
    active = {k for k in initial & available if env.pages[k].kind != "worked"}
    usable = {
        k for k in active if env.pages[k].kind in ("calculate", "elicited", "retrieved")
    }
    final = c["steps"][-1][0]
    names = {c["steps"][k][0] for k in active}
    connected = [
        chain
        for chain in follow
        if chain[0]["name"] in names and chain[-1]["name"] == final
    ]
    events = Counter(v for v, k in env.events)
    return {
        "drafts": len(initial),
        "steps": len(c["steps"]),
        "turns": len(s.turns),
        "reached": len(available),
        "complete": int(len(available) == len(env.parents)),
        "corrected": len(initial & authored),
        "authored": len(authored),
        "methods": len(usable),
        "faded": events["fade"],
        "editable": len(active),
        "calculate": events["calculate"],
        "relate": events["relate"],
        "personalized": sum(
            env.pages[k].kind in ("rebuild", "elicit", "relate", "calculate")
            for k in active
        ),
        "rebuild": events["rebuild"],
        "elicit": events["elicit"],
        "unmatched": events["unmatched"],
        "live_repair": int(bool(connected)),
        "linked_repair": int(any(len(chain) > 1 for chain in connected)),
        "chains": sum(len(x) > 1 for x in follow),
        "final_chain": int(
            any(len(x) > 1 and x[-1]["name"] == c["steps"][-1][0] for x in follow)
        ),
        "asked": events["ask"],
        "worked": events["work"],
        "invalid": events["unsupported"],
        "elicited": sum(env.pages[k].kind == "elicited" for k in authored),
        "retrieved": sum(env.pages[k].kind == "retrieved" for k in authored),
    }


def study(bank, source, out):
    data = list(lessons(bank, source))
    claims = read_claims(data)
    readers = {k: infer(data, claims, k) for k in ("words", "digits")}
    results = []
    for j, i, s, c, sp, r in data:
        truth = [[code for _, code in row] for row in claims[j, i]]
        help_log = [x for x, _ in evidence(c, sp, r, i, "relation")]
        for mode in ("adaptive", "demonstrate", "retrieve", "current", "digits"):
            readings = readers["digits" if mode == "digits" else "words"][j, i]
            result = run(c, s, r["probes"], truth, help_log, readings, mode)
            results.append(dict(problem=j, session=i, policy=mode, **result))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_workshop.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
