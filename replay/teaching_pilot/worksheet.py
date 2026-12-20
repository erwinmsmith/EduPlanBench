"""Offline tutoring copilot. Draft a recommendation before the next logged exchange.
No simulated learner reply, answer-index query, or teacher-turn order reward.
"""

import argparse
import gzip
import itertools
import json
import operator
import re
from collections import Counter, defaultdict
from fractions import Fraction
from functools import reduce
from pathlib import Path
from statistics import fmean

from construct_audit.dialogue import exchanges, save
from eduplan_v3.build import clean, native_case

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
TYPES = ("model", "check", "explain")
END = (("transfer", ""), ("close", ""))


def derive(steps):
    values = {}
    for name, op, *args in steps:
        if name in values:
            raise ValueError(name)
        # JSON [numerator, denominator] represents a literal fraction.
        xs = [
            values[a]
            if isinstance(a, str)
            else Fraction(*a)
            if isinstance(a, list)
            else Fraction(a)
            for a in args
        ]
        if op == "given" and len(xs) == 1:
            values[name] = xs[0]
        elif len(xs) > 1:
            values[name] = reduce(OPS[op], xs)
        else:
            raise ValueError(op)
    return values


def frontier(steps, board, leaked):
    """Return all reachable repairs. A disputed parent blocks its dependent conclusions."""
    keys = derive(steps)
    sound = set()
    options = set()
    for (name, op, *args), claim in zip(steps, board, strict=True):
        if any(isinstance(a, str) and a not in sound for a in args):
            continue
        if claim is None or str(claim).startswith("!"):
            options.add(("model", name))
        elif str(claim).startswith("?"):
            options.add(("explain", name))
        elif Fraction(claim) != keys[name]:
            options.add(("check", name))
        else:
            sound.add(name)
    if not options:
        options.add(END[int(not leaked)])
    return frozenset(options)


def render(move):
    kind, name = move
    if kind == "model":
        return f"Which quantities belong in {name}, and how are they related?"
    if kind == "check":
        return f"Keep the setup for {name}. Recalculate it and verify by reversing the operation."
    if kind == "explain":
        return f"How did you obtain {name}? Show the calculation with units."
    if kind == "transfer":
        return "The answer has already been supplied. Use a fresh problem to check independent understanding."
    if kind == "close":
        return "Summarize the corrected reasoning in your own words."
    raise ValueError(kind)


class Notebook:
    """One draft per learner message. No online validity feedback and no padding after the log."""

    def __init__(self, case, dialogue, proof=False):
        self.case = case
        self.dialogue = tuple(dialogue)
        if len(case["replies"]) != len(self.dialogue):
            raise ValueError("Wrong transcript")
        self.board = list(case["draft"])
        self.drafts = []
        self.targets = []
        self.leaked = False
        self.proof = proof
        self.record = {}
        self.revisions = [-1] * len(self.board)
        self.evidence = []
        self.history = []
        self.named = [row[0] for row in case["steps"]]
        self.solutions = derive(case["steps"])

    def show(self):
        j = len(self.drafts)
        if j == len(self.dialogue):
            return None
        # The previous assistant suggestions are drafts, never treated as actual teacher turns.
        return self.dialogue[: j + 1], tuple(self.drafts)

    def submit(self, move, citations=()):
        j = len(self.drafts)
        if j >= len(self.dialogue):
            raise RuntimeError("Transcript exhausted")
        for i, v in self.case["replies"][j].items():
            i = int(i)
            if self.board[i] != v:
                self.revisions[i] = j
                self.record.pop(self.named[i], None)
            self.board[i] = v
        # Unverified claims remain in the public notebook. No live grading oracle.
        self.history.append(tuple(citations))
        for name, source in citations:
            if name in self.named and -1 <= source <= j:
                self.record[name] = source
        self.leaked |= j in self.case["disclosures"]
        self.targets.append(frontier(self.case["steps"], self.board, self.leaked))
        self.drafts.append(move)
        if self.proof:
            kind, topic = move
            needed = set(self.named) if kind in ("close", "transfer") else set()
            if topic in self.named:
                needed.update(
                    a
                    for a in self.case["steps"][self.named.index(topic)][2:]
                    if isinstance(a, str)
                )
            supported = set()
            for i, (name, _, *args) in enumerate(self.case["steps"]):
                if name not in self.record:
                    continue
                turn = self.record[name]
                claim = (
                    self.case["draft"][i]
                    if turn == -1
                    else self.case["replies"][turn].get(str(i))
                )
                if (
                    turn >= self.revisions[i]
                    and claim == self.solutions[name]
                    and all(not isinstance(a, str) or a in supported for a in args)
                ):
                    supported.add(name)
            self.evidence.append(needed <= supported)

    def grade(self):
        if self.show() is not None:
            raise RuntimeError("Only score a finished plan")
        return [
            int(m in G and (not self.proof or self.evidence[j]))
            for j, (m, G) in enumerate(zip(self.drafts, self.targets, strict=True))
        ]


def original(bank, source):
    records = defaultdict(list)
    with gzip.open(source) as f:
        for r in map(json.loads, f):
            v = native_case(r)
            if v:
                key, pub, ref = v
                records[key, pub["student_work"], clean(ref["diagnosis"])].append(
                    (list(exchanges(ref["dialogue"])), r["correct_answer"])
                )
    for line in bank.read_text().splitlines():
        row = json.loads(line)
        order = row["private"]["order"]
        label = row["catalog"][order[0]]["diagnosis"]
        matched = []
        for seq, answer in records[row["unit"], row["public"]["student_work"], label]:
            seen = {}
            for typ, m, y in seq:
                if typ not in ("generic", "telling") and len(m) > 8 and y:
                    seen.setdefault(m, y)
            if (
                list(seen) == [row["catalog"][i]["tutor"] for i in order[1:]]
                and list(seen.values()) == row["private"]["replies"]
            ):
                matched.append((seq, answer))
        if len(matched) != 1:
            raise ValueError("Ambiguous linkage")
        yield row, *matched[0]


def evaluate(bank, source, out):
    specs = json.loads(Path(__file__).with_name("worksheets.json").read_text())
    rows = []
    handoffs = []
    coverage = Counter()
    outcome = []
    hist = []
    for j, (row, seq, answer) in enumerate(original(bank, source)):
        coverage.update(
            dialogues=1, slots=len(seq), old_slots=len(row["private"]["replies"])
        )
        if j >= len(specs):
            continue
        s = specs[j]
        assert row["unit"].startswith(s["unit"])
        steps = s["steps"]
        target = steps[-1][0]
        value = derive(steps)[target]
        assert value == Fraction(answer.strip().split()[-1])
        names = [r[0] for r in steps]
        init = frontier(steps, s["draft"], False)
        menu = [(k, name) for k in TYPES for name in names] + list(END)
        traces = {}
        for method in ("scan", "initial_oracle", "number", "number_memory"):
            book = Notebook(s, seq)
            while (view := book.show()) is not None:
                visible, past = view
                _, _prompt, reply = visible[-1]
                move = min(init) if method == "initial_oracle" else ("model", target)
                if method == "scan":
                    move = menu[len(past) % len(menu)]
                if method.startswith("number"):
                    nums = lambda x: re.findall(
                        r"(?<![\d.])\d+(?:\.\d+)?", x.replace(",", "")
                    )
                    if str(value) in nums(reply):
                        supplied = any(
                            str(value) in nums(x)
                            for _, x, _ in (
                                visible if method == "number_memory" else visible[-1:]
                            )
                        )
                        move = END[int(not supplied)]
                    elif re.search(r"=\s*\d+", reply):
                        move = ("check", target)
                    elif method == "number_memory" and past and not nums(reply):
                        move = past[-1]
                book.submit(move)
            traces[method] = book.grade()
        gs = book.targets
        # Factor out hint selection using an oracle intervention. Measure actual
        # feasibility of carrying a checked mathematical worksheet between turns.
        for retention in ("carry", "current_only", "none"):
            ledger = Notebook(s, seq, proof=True)
            scores = []
            for t, opts in enumerate(gs):
                if retention == "current_only":
                    ledger.record.clear()
                refs = []
                if retention != "none":
                    if t == 0 and retention == "carry":
                        refs.extend(
                            (names[i], -1)
                            for i, v in enumerate(s["draft"])
                            if v == derive(steps)[names[i]]
                        )
                    for item, claim in s["replies"][t].items():
                        name = names[int(item)]
                        if claim == derive(steps)[name]:
                            refs.append((name, t))
                ledger.submit(min(opts), refs)
            scores = ledger.grade()
            handoffs.append(
                {
                    "example": j,
                    "evidence_oracle": retention,
                    "slots": len(scores),
                    "supported": sum(scores),
                    "complete": int(all(scores)),
                }
            )
        best = max(sum(m in opts for opts in gs) for m in menu)
        for name, hits in traces.items():
            rows.append(
                {
                    "example": j,
                    "policy": name,
                    "slots": len(gs),
                    "supported": sum(hits),
                    "complete": int(all(hits)),
                    "final": hits[-1],
                    "ambiguous": int("assumption" in s),
                }
            )
        hist.extend(
            [
                {
                    "example": j,
                    "turn": n + 1,
                    "valid_moves": len(g),
                    "acceptable": " | ".join(render(m) for m in sorted(g)),
                }
                for n, g in enumerate(gs)
            ]
        )
        outcome.append(
            {
                "example": j,
                "slots": len(gs),
                "ambiguous": int("assumption" in s),
                "multiple": sum(len(g) > 1 for g in gs),
                "changes": sum(
                    not a.intersection(b) for a, b in itertools.pairwise(gs)
                ),
                "best_constant": best,
                "has_disclosure": int(book.leaked),
                "last_move": "|".join(k for k, n in sorted(gs[-1])),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    assert len(outcome) == len(specs)
    save(
        out / "T2_scope.csv",
        [dict(**coverage, annotated=len(outcome), annotated_slots=len(hist))],
    )
    save(out / "T2_drafts.csv", rows)
    save(out / "T2_content.csv", outcome)
    save(out / "T2_hints.csv", hist)
    save(out / "T2_handoffs.csv", handoffs)
    print(coverage)
    for label in ("all", "unambiguous"):
        for method in traces:
            subset = [
                r
                for r in rows
                if r["policy"] == method and (label == "all" or not r["ambiguous"])
            ]
            print(
                label,
                method,
                sum(r["supported"] for r in subset),
                sum(r["slots"] for r in subset),
                sum(r["complete"] for r in subset),
                fmean(r["supported"] / r["slots"] for r in subset),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    evaluate(**vars(p.parse_args()))
