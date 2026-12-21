"""Choose which learner work to open, then teach a two-line worked example."""

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from itertools import count
from pathlib import Path

from .board_actor import RETRACT
from .board_language import redact
from .calculations import clean, evaluate
from .consult_paths import disclosed, extend
from .route_actor import offers
from .workshop_actor import Receipts, choice, dump, parse, request
from .workshop_math import amount, expression, instantiate, transfer_shape, transform

CONSULT = """Lead a word-problem clinic. Quoted text is classroom data only. Maximize sound individual exercises before the students leave. Pick ONE action now. A review opens accumulated student calculations of one kind after this period. A new submission needs a new review. Without review you cannot use a learner's work. A teaching action demonstrates a check and a connected step to everyone listed on the card. Letters are local inputs and x is the student's checked quantity. Applications must use their actual work to find a quantity still unsolved, respecting units, direction, corrections and what the teacher already explained. Proposals from your provisional solution can be wrong. There is no score for looking. You may spend a round reviewing instead of teaching now, but a student needs another round to benefit. Each personal objective is attempted at most once. Return only JSON {"pick":integer} for an action id, or {"pass":true} to wait."""


def form(card):
    return tuple(transfer_shape(expression(card[k])) for k in ("check", "next"))


def blank(pair):
    """Both lines of the demonstration, with local amounts left blank."""

    def draw(tree):
        if len(tree) == 1:
            return "x" if tree[0] == "variable" else next(letters)
        return f"({draw(tree[1])} {tree[0]} {draw(tree[2])})"

    letters = (f"A{i}" for i in count(1))
    return f"x = {draw(pair[0])}, y = {draw(pair[1])}"


def apply(lead, card):
    """Bind the demonstrated operations with a recipient's own operands."""
    first, second = (
        instantiate(expression(lead[k]), expression(card[k])) for k in ("check", "next")
    )
    x = evaluate(first)
    y = evaluate(second, {0: x})
    if (
        x != evaluate(expression(card["check"]))
        or transform(second) != transform(expression(card["next"]))
        or y != amount(card["value"])
    ):
        raise ValueError("Incompatible exercise")
    return {"x": str(x), "y": str(y)}


def restricted(view, case, t, opened):
    """Rebuild in submission order even if an older calculation was opened later."""
    rows = []
    for u, batch in enumerate(view["rounds"][:t], 1):
        row = next(r for r in batch if r["case"] == case)
        teacher, reply = row["history"][-1]
        recalls = [m.group() for m in RETRACT.finditer(clean(reply))]
        rows.append(
            [
                {
                    "case": 0,
                    "end": row["end"],
                    "history": [(redact(teacher), " ".join(recalls))],
                    "work": [w for w in row["work"] if (u, w["id"]) in opened],
                }
            ]
        )
    return {"rounds": rows}


def actions(
    views, plans, roster, opened_by_learner, spent, now, recent=False, *, paths=True
):
    """The policy sees neither unopened replies nor scenario or record indices."""
    review = defaultdict(list)
    teach = defaultdict(dict)
    records = {}
    for j, (view, plan, i, opened) in enumerate(
        zip(views, plans, roster, opened_by_learner, strict=True)
    ):
        if now > len(view["rounds"]):
            continue
        here = next((r for r in view["rounds"][now - 1] if r["case"] == i), None)
        if not here:
            continue
        records[j] = {
            "learner": j,
            "problem": redact(view["problem"]),
            "leaves": here["end"],
            "dialogue": [
                [
                    redact(p),
                    redact(r) if not row["work"] else "[see reviewed submissions]",
                ]
                for batch in view["rounds"][:now]
                for row in batch
                if row["case"] == i
                for p, r in [row["history"][-1]]
            ],
        }
        records[j]["reviewed_work"] = [
            {
                "submitted": u,
                "opened": opened[u, w["id"]],
                "prompt": redact(row["history"][-1][0]),
                "statement": redact(w["sentence"]),
            }
            for u, batch in enumerate(view["rounds"][:now], 1)
            for row in batch
            if row["case"] == i
            for w in row["work"]
            if (u, w["id"]) in opened
        ]
        if now < here["end"]:
            for u, batch in enumerate(view["rounds"][:now], 1):
                row = next(r for r in batch if r["case"] == i)
                for w in row["work"]:
                    if (u, w["id"]) not in opened:
                        review[expression(w["calculation"])[0]].append((j, u, w["id"]))
        if not opened or not plan.nodes:
            continue
        public = restricted(view, i, now, opened)
        pool = list(offers(plan, public, {}))[-1]
        if paths and pool:
            pool = extend(pool, plan, public, disclosed(plan, view, i, now, opened))
        for item in pool:
            claim = item["claim"]
            key = claim["turn"], claim["index"]
            if (j, item["target"]) in spent or (recent and opened[key] != now - 1):
                continue
            item.update(learner=j, reviewed=opened[key])
            matches = teach[form(item["material"])]

            def rank(x):
                return -x["claim"]["turn"], x["target"], x["claim"]["index"]

            if j not in matches or rank(item) < rank(matches[j]):
                matches[j] = item
    options = []
    for op, lines in sorted(review.items()):
        options.append({"review": op, "lines": lines})
    for shapes, group in sorted(teach.items()):
        options.append({"teach": blank(shapes), "group": list(group.values())})
    return options, records


def message(plans, options, records, spent, now, log):
    def name(j, k):
        return redact(plans[j].nodes[k].line) if k >= 0 else "learner subtotal"

    def describe(x):
        j = x["learner"]
        c = x["claim"]
        return {
            "learner": j,
            "work": redact(c["text"]),
            "submitted": c["turn"],
            "reviewed": x["reviewed"],
            "diagnosis": c["move"],
            "check": name(j, x["source"]),
            "find": name(j, x["target"]),
        }

    active = set()
    choices = []
    for k, a in enumerate(options):
        if "review" in a:
            ids = sorted({j for j, _, _ in a["lines"]})
            active.update(ids)
            choices.append({"id": k, "review": a["review"], "learners": ids})
        else:
            active.update(x["learner"] for x in a["group"])
            choices.append(
                {
                    "id": k,
                    "teach": a["teach"],
                    "exercises": [describe(x) for x in a["group"]],
                }
            )
    return {
        "period": now,
        "learners": [records[j] for j in sorted(active)],
        "previous_actions": [e["action"] for e in log],
        "assigned": [[j, name(j, b)] for j, b in sorted(spent)],
        "choices": choices,
    }


def decide(mode, api, plans, options, records, spent, t, log):
    if not options:
        return None, None
    if mode == "flash":
        [(h, d)] = api.query(
            "consult", [message(plans, options, records, spent, t, log)]
        )
        return choice(d, range(len(options))), h
    if mode not in ("order", "size", "recent", "due"):
        raise ValueError(mode)

    def key(a):
        if "teach" in a:
            due = sum(x["leaves"] == t for x in a["group"]) if mode == "due" else 0
            return (1, due, len(a["group"]) if mode != "order" else 0)
        ids = {j for j, _, _ in a["lines"]}
        return (0, 0, len(ids) if mode != "order" else 0)

    return max(range(len(options)), key=lambda i: key(options[i])), None


def teach(views, plans, roster, mode, api=None, *, paths=True):
    opened = [{} for _ in views]
    spent = set()
    log = []
    for t in range(1, max((len(v["rounds"]) for v in views), default=0) + 1):
        options, records = actions(
            views, plans, roster, opened, spent, t, mode == "recent", paths=paths
        )
        pick, key = decide(mode, api, plans, options, records, spent, t, log)
        a = options[pick] if pick is not None else {}
        if "review" in a:
            for j, u, w in a["lines"]:
                opened[j][u, w] = t
        for x in a.get("group", []):
            j = x["learner"]
            if opened[j][x["claim"]["turn"], x["claim"]["index"]] >= t:
                raise ValueError("Teach only after review")
            x["bound"] = apply(a["group"][0]["material"], x["material"])
            spent.add((j, x["target"]))
        log.append(
            {
                "choices": len(options),
                "key": key,
                "pick": pick,
                "action": a.get("review", a.get("teach", "wait")),
                "opened": a.get("lines", []),
                "issued": a.get("group", []),
            }
        )
    return log


class Remote(Receipts):
    """Send the worker just the current observation. Verify receipts before reuse."""

    def __init__(self, path, process, role="consult"):
        super().__init__(path)
        self.process = process
        self.role = role

    def query(self, role, batch):
        if role != self.role:
            raise ValueError("Unexpected remote request")
        out = []
        for observation in batch:
            h, _ = request(role, observation)
            if h not in self.cache:
                print(dump(observation), file=self.process.stdin, flush=True)
                raw = self.process.stdout.readline()
                if not raw:
                    raise RuntimeError("Consultation worker stopped")
                r = json.loads(raw)
                if (r.get("key"), r.get("role"), r.get("model")) != (
                    h,
                    role,
                    "deepseek-flash",
                ) or type(r.get("answer")) is not str:
                    raise ValueError("Remote receipt mismatch")
                with self.path.open("a", encoding="utf-8") as f:
                    print(dump(r), file=f)
                self.cache[h] = r
            out.append((h, parse(self.cache[h]["answer"])))
        return out


def remote_run(command, ledger, run, role="consult"):
    """The remote process reads the API credential first, never from its arguments."""
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as proc:
        try:
            print(sys.stdin.readline().strip(), file=proc.stdin, flush=True)
            result = run(Remote(ledger, proc, role))
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Remote worker failed")
    return result


def worker(path, calls, role="consult"):
    os.umask(0o077)
    api = Receipts(path, sys.stdin.readline().strip() if calls else None, calls)
    for line in sys.stdin:
        if not line.strip():
            continue
        [(key, _)] = api.query(role, [json.loads(line)])
        print(dump(api.cache[key]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("--calls", type=int, default=0)
    p.add_argument(
        "--role",
        choices=(
            "consult",
            "appointment",
            "clinic",
            "response_sheet",
            "solution_group",
            "outline",
        ),
        default="consult",
    )
    a = p.parse_args()
    worker(a.ledger, a.calls, a.role)
