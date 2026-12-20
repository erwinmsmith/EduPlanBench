"""Prepare a correction using the learner's latest quantitative reasoning."""

import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from construct_audit.signals import sha

from .dispatch import initial, inspect_steps
from .followup_text import digits

# Project annotations. Each code describes the focal quantitative conclusion of
# a sentence. A quotation need not be a correct or complete answer to the problem.
ACTIONS = {"c": "reuse", "v": "justify", "w": "elicit", "m": "model", "a": "recompute"}


def sentences(text):
    return [s for s in re.split(r"(?<=[.?!])\s+", text) if digits(s)]


def read_claims(data):
    rows = json.loads(Path(__file__).with_name("claim_labels.json").read_text())
    claims = {}
    for j, i, s, c, *_ in data:
        row = rows[c["unit"]][i]
        quotes = [(t, z) for t, (_, y) in enumerate(s.turns) for z in sentences(y)]
        if sha(json.dumps(quotes, ensure_ascii=False)) != row["digest"]:
            raise ValueError("Different source or segmentation")
        result = [[] for _ in s.turns]
        for (t, q), code in zip(quotes, row["labels"].split(), strict=True):
            if code != "-" and (
                not re.fullmatch("[0-9][cvwma]", code)
                or int(code[0]) >= len(c["steps"])
            ):
                raise ValueError("Unknown claim")
            result[t].append((q, code))
        claims[j, i] = result
    if sum(map(len, rows.values())) != len(data):
        raise ValueError("Unexpected session inventory")
    return claims


@dataclass(frozen=True)
class Repair:
    skill: int
    action: str
    line: tuple
    example: tuple | None


class Notebook:
    """Carry an unsupported claim until a correction or a new claim about that quantity."""

    def __init__(self, case):
        self.case = case
        self.state = [(a, (-1, k)) for k, (a, _) in enumerate(initial(case))]
        self.demo = {}
        self.shown = set()

    def observe(self, t, claims, supplied=()):
        self.shown.update(supplied)
        for n, code in enumerate(claims):
            self.apply(t, n, code)

    def apply(self, t, n, code):
        if code == "-":
            return
        k, verb = int(code[0]), code[1]
        if k in self.shown and verb in ("v", "c"):
            if self.state[k][0] != "reuse":
                self.state[k] = ("transfer", (t, n))
            return
        if verb == "v" and self.state[k][0] == "reuse":
            # Repeating a correct value does not invalidate its earlier derivation.
            return
        self.state[k] = (ACTIONS[verb], (t, n))
        if verb == "c":
            self.demo[k] = (t, n)

    def issue(self):
        ready = inspect_steps(self.case, self.state)[0]
        return tuple(
            Repair(
                k,
                action,
                self.state[k][1],
                self.demo.get(k)
                if action in ("model", "recompute", "elicit")
                else None,
            )
            for k, action in ready
        )


def plan(case, history, *, latest=False, past=None, help_log=None):
    """Rows are immutable submitted prefixes. No teacher answer or live grade is returned."""
    notebook = Notebook(case)
    for t, turn in enumerate(history):
        shown = () if help_log is None else help_log[t]
        if latest:
            notebook = Notebook(case)
        if past is not None:
            # The same sentence in the latest turn can be seen in full before
            # becoming part of a different historical view.
            now = Notebook(case)
            now.state = notebook.state.copy()
            now.demo = notebook.demo.copy()
            now.shown = notebook.shown.copy()
            now.observe(t, turn, shown)
            yield now.issue()
            notebook.observe(t, past[t], shown)
        else:
            notebook.observe(t, turn, shown)
            yield notebook.issue()


def choices(case, history, help_log=None):
    """Any still-current quote and any earlier valid demonstration can support a card."""
    book = Notebook(case)
    sources = {k: {key} for k, (_, key) in enumerate(book.state)}
    examples = defaultdict(set)
    for t, row in enumerate(history):
        if help_log is not None:
            book.shown.update(help_log[t])
        for n, code in enumerate(row):
            if code == "-":
                continue
            k = int(code[0])
            old, ref = book.state[k]
            book.apply(t, n, code)
            action, latest = book.state[k]
            if latest != ref:
                if action != old or ref[0] == -1:
                    sources[k] = set()
                sources[k].add(latest)
            if book.demo.get(k) == (t, n):
                examples[k].add((t, n))
        options = []
        for job in book.issue():
            valid = examples[job.skill] if job.example is not None else {None}
            options.append(
                [
                    replace(job, line=q, example=r)
                    for q in sorted(sources[job.skill])
                    for r in valid
                ]
            )
        yield frozenset(itertools.product(*options))


def hindsight(sets):
    def fit(rows):
        return max(Counter(x for row in rows for x in row).values(), default=0)

    return fit(sets), max(fit(sets[:k]) + fit(sets[k:]) for k in range(len(sets) + 1))


PROMPTS = {
    "model": "Identify which quantities belong in the relationship and rebuild it before calculating.",
    "elicit": "Show which quantities you used and how you obtained this result.",
    "recompute": "Keep the setup and check the arithmetic against your stated result.",
    "check": "Check the calculation in your draft.",
    "justify": "Explain why this value follows from the information in the question.",
    "transfer": "Demonstrate this method on a fresh example before using it independently.",
}


def assignment(case, dialogue, repairs):
    """Render actionable material from the visible prefix alone."""

    def source(key):
        if key is None:
            return None
        t, n = key
        if t == -1 and 0 <= n < len(case["steps"]):
            raw = case["draft"][n]
            return None if raw is None else str(raw).lstrip("!?")
        if t < 0 or t >= len(dialogue) or n < 0:
            raise ValueError("Inaccessible learner evidence")
        return sentences(dialogue[t][1])[n]

    return [
        {
            "quantity": case["steps"][x.skill][0],
            "action": x.action,
            "instruction": PROMPTS[x.action],
            "revisit": source(x.line),
            "compare": source(x.example),
        }
        for x in repairs
    ]


def first_change(proposals, *, actions_only=False):
    """Spend a single update when the visible recommendation first changes."""
    first = None
    switched = False
    for proposed in proposals:
        if first is None:
            first = proposed
        before = tasks(first) if actions_only else first
        after = tasks(proposed) if actions_only else proposed
        if not switched and before != after:
            first = proposed
            switched = True
        yield first


def limited_review(proposals, references):
    """Commit the first actual proposal. Allow one refresh at any later turn.

    The second plan is computed from the available prefix at the chosen turn.
    Choosing the turn in hindsight gives a ceiling for this family of updates.
    """
    if len(proposals) != len(references) or not proposals:
        raise ValueError("Need one submission per visible turn")

    def score(at):
        return sum(
            proposals[0 if t < at else at] in valid
            for t, valid in enumerate(references)
        )

    return score(0), max(map(score, range(len(proposals))))


def tasks(issued):
    return tuple((r.skill, r.action) for r in issued)


def best_static(seq):
    return max(Counter(seq).values(), default=0)


def best_switch(seq):
    return max(best_static(seq[:k]) + best_static(seq[k:]) for k in range(len(seq) + 1))


def unavoidable(groups):
    return sum(len(v) - best_static(v) for v in groups.values())


def audit(case, turns, help_log=None):
    labels = [[code for _, code in line] for line in turns]
    target = list(plan(case, labels, help_log=help_log))
    options = list(choices(case, labels, help_log))
    if any(main not in valid for main, valid in zip(target, options, strict=True)):
        raise ArithmeticError("Lost reference assignment")
    static, once = hindsight(options)
    agenda = list(map(tasks, target))
    current = defaultdict(list)
    for line, aim in zip(turns, agenda, strict=True):
        current[tuple(z for z, _ in line)].append(aim)
    return (
        {
            "turns": len(turns),
            "sentences": sum(map(len, turns)),
            "claims": sum(z != "-" for row in labels for z in row),
            "errors": sum(z[-1] in "maw" for row in labels for z in row),
            "agenda_changes": sum(a != b for a, b in itertools.pairwise(agenda)),
            "has_repair": sum(bool(row) for row in target),
            "uses_past": sum(
                any(0 <= r.line[0] < t or (r.example and r.example[0] < t) for r in row)
                for t, row in enumerate(target)
            ),
            "comparisons": sum(
                any(r.example is not None for r in row) for row in target
            ),
            "current_min": unavoidable(current),
            "static_valid": static,
            "once_valid": once,
            "transfer": sum(any(x.action == "transfer" for x in row) for row in target),
            "static": best_static(agenda),
            "once": best_switch(agenda),
        },
        target,
        options,
    )
