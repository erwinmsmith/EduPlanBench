"""Construct a shared discussion of distinct solution attempts on the same draft."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from construct_audit.dialogue import save

from .calculations import compile_lesson
from .lesson_return import ReturnTutor, Work
from .linked_practice import Assignment, Card, ancestors, work_text
from .quantity_return import Evidence, exchanges
from .repair_stream import transcripts


@dataclass(frozen=True, order=True)
class Discussion:
    """Which attempt illustrates an input in which other solution?"""

    step: int
    child: int
    example: int
    recipient: int
    previous: Work | None = None


def prompt(entry):
    if entry is None:
        return "example"
    if entry.kind in ("guided", "justify"):
        return "justify"
    if entry.kind == "reuse":
        return "transfer"
    return "recheck"


def previous(work, k, attempt):
    """What did this particular solution establish before making the application?"""
    carried = dict(attempt.carried)
    if k in carried:
        return work.get(carried[k])
    related = [e for e in work.values() if e.step == k and e.at < attempt.at]
    return max(related, key=lambda e: e.at, default=None)


def sources(lesson, work):
    """No cross-case attribution. The common draft cannot supply a peer example."""
    proofs = defaultdict(dict)
    uses = defaultdict(dict)
    relevant = set(ancestors(lesson))
    for i, row in enumerate(work):
        for e in row.values():
            if not e.at[0] or e.step not in relevant:
                continue
            if e.kind == "reuse" and e.basis == "math":
                proofs[e.step][i] = e
            if e.basis == "math":
                for parent in lesson.parents[e.step]:
                    key = (parent, e.step)
                    if i not in uses[key] or parent in dict(e.carried):
                        uses[key][i] = e
    for (k, j), recipients in uses.items():
        for a, x in proofs[k].items():
            for b, y in recipients.items():
                if a != b:
                    before = previous(work[b], k, y)
                    yield (
                        Discussion(k, j, a, b, Work.of(before) if before else None),
                        x,
                        y,
                    )


@dataclass(frozen=True)
class Example:
    topic: Discussion
    proof: Evidence
    attempt: Evidence
    round: int
    earlier: Evidence | None
    inputs: tuple

    def exercise(self, lesson):
        """The supplied example leaves the partner application to the learner."""
        k, j = self.topic.step, self.topic.child
        pages = {}
        method = prompt(self.earlier)
        texts = {
            "recheck": "Check your earlier value against this worked example. Rebuild the calculation and compare the consequences of both inputs.",
            "justify": "You already stated this amount. Give a derivation before using it again.",
            "transfer": "Your earlier derivation matches the example. Apply the result to the next question.",
            "example": "Show how this example supplies an input for the next calculation.",
        }

        # Namespace the two sources, even when two transcripts have identical
        # sentence coordinates. The original claims remain separate.
        def remap(e, kind):
            return replace(
                e,
                kind=kind,
                carried=tuple((axis, ("attempt", at)) for axis, at in e.carried),
            )

        origin = self.earlier or self.proof
        pages[k] = Card(
            k,
            {
                "transfer": "reuse",
                "justify": "justify",
                "example": "rebuild",
                "recheck": "inspect",
            }[method],
            ("origin", origin.at),
        )
        pages[j] = Card(j, "rebuild", ("attempt", self.attempt.at))
        archive = {
            pages[k].source: remap(origin, pages[k].kind),
            pages[j].source: remap(self.attempt, pages[j].kind),
        }
        archive.update({("attempt", e.at): e for e in self.inputs})
        for step in ancestors(lesson):
            if step <= j:
                continue
            parent = next(
                (p for p in lesson.parents[step] if p in pages and p >= j), None
            )
            if parent is not None:
                pages[step] = Card(step, "apply", parent=parent)
        book = Assignment(lesson, pages, archive)
        book.comparisons[k] = [
            {
                "question": texts[method],
                "action": method,
                "example": work_text(self.proof),
                "application": work_text(self.attempt),
            }
        ]
        return book


class Conference:
    """One shared worked example per submission round. Never merge learner states."""

    def __init__(self, records):
        if not records:
            raise ValueError("Missing cases")
        first = records[0]
        self.lesson = compile_lesson(first.problem, first.answer)
        if not self.lesson.linked or any(
            (r.problem, r.answer, r.draft) != (first.problem, first.answer, first.draft)
            or not r.turns
            for r in records
        ):
            raise ValueError("Need a shared question, solution and draft")
        self._records = records
        self._readers = [exchanges(r, self.lesson) for r in records]
        self._work = [{e.at: e for e in next(reader)} for reader in self._readers]
        self.time = 0
        self.rounds = max(len(r.turns) for r in records)
        self.board = {}
        self.available = set()
        self.pending = False
        self.invalid = 0

    def receive(self):
        if self.pending:
            raise RuntimeError("Discuss the current round first")
        if self.time == self.rounds:
            return None
        self.time += 1
        self.pending = True
        turns = {}
        for i, r in enumerate(self._records):
            if self.time <= len(r.turns):
                turns[i] = r.turns[self.time - 1]
                self._work[i].update((e.at, e) for e in next(self._readers[i]))
        self.available.update(
            (a.recipient, a.step, a.child)
            for a, _, _ in sources(self.lesson, self._work)
            if a.recipient in turns
        )
        return {
            "remaining": {i: len(self._records[i].turns) - self.time for i in turns},
            "round": self.time,
            "exchanges": turns,
            "board": tuple(self.board.values()),
        }

    def teach(self, action):
        if not self.pending:
            raise RuntimeError("No submissions")
        self.pending = False
        if action is None:
            return
        key = (action.recipient, action.step, action.child)
        if (
            key in self.board
            or not 0 <= action.recipient < len(self._records)
            or self.time > len(self._records[action.recipient].turns)
        ):
            self.invalid += 1
            return
        for topic, x, y in sources(self.lesson, self._work):
            if replace(topic, previous=None) == replace(action, previous=None):
                # Any valid worked example yields an application. A supported
                # personal comparison also brings the original attempt onto the board.
                row = self._work[topic.recipient]
                earlier = (
                    previous(row, topic.step, y)
                    if topic.previous == action.previous
                    else None
                )
                deps = tuple(
                    row[ref] for e in (earlier, y) if e for _, ref in e.carried
                )
                self.board[key] = Example(action, x, y, self.time, earlier, deps)
                return self.board[key]
        self.invalid += 1

    def workbook(self, case):
        """Combine discussions for this case only. The learner rebuilds each
        application once, including any that later serve as prerequisite inputs."""
        if not 0 <= case < len(self._records):
            raise ValueError("Unknown case")
        pages = {}
        quotes = {}
        discussions = defaultdict(list)
        for ex in self.board.values():
            if ex.topic.recipient != case:
                continue
            book = ex.exercise(self.lesson)
            for k, card in book._pages.items():
                old = pages.get(k)
                if old and (
                    old.source and old.source[0] == "attempt" or card.kind == "apply"
                ):
                    continue
                if card.source is not None:
                    ref = (ex.round, card.source)
                    quotes[ref] = book._archive[card.source]
                    card = replace(card, source=ref)
                pages[k] = card
            for ref, event in book._archive.items():
                if ref[0] == "attempt":
                    quotes[ref] = event
            for k, items in book.comparisons.items():
                discussions[k].extend(items)
        result = Assignment(self.lesson, pages, quotes)
        result.comparisons = dict(discussions)
        return result

    def score(self):
        if self.pending or self.time != self.rounds:
            raise RuntimeError("Incomplete discussion")
        cases = set()
        delayed = missing = gap = carry = 0
        for (recipient, k, _), ex in self.board.items():
            cases.add(recipient)
            a, b = ex.proof.at[0], ex.attempt.at[0]
            delayed += a != b
            gap += abs(a - b) > 1
            carry += k in dict(ex.attempt.carried)
            missing += not any(
                e.step == k and e.kind == "reuse" and e.at < ex.attempt.at
                for e in self._work[recipient].values()
            )
        continuations = {}
        for (i, k, _), ex in self.board.items():
            continuations[i, k] = ex.round
        return {
            "opportunities": len(self.available),
            "discussions": len(self.board),
            "cases": len(cases),
            "different_round": delayed,
            "intervening": gap,
            "missing_method": missing,
            "carried": carry,
            "personal": sum(ex.earlier is not None for ex in self.board.values()),
            "specific": sum(
                ex.earlier is not None and ex.earlier.at[0] > 0
                for ex in self.board.values()
            ),
            **{
                kind: sum(prompt(ex.earlier) == kind for ex in self.board.values())
                for kind in ("recheck", "justify", "transfer")
            },
            "linked": sum(
                continuations.get((i, j), 0) > ex.round
                for (i, _, j), ex in self.board.items()
            ),
            "invalid": self.invalid,
        }


def run(records, mode):
    room = Conference(records)
    teachers = [
        ReturnTutor(
            room.lesson,
            r.problem,
            r.draft,
            "numbers" if mode == "numbers" else "history",
        )
        for r in records
    ]
    while (view := room.receive()) is not None:
        turn = view["round"]
        if mode == "current":
            for i, teacher in enumerate(teachers):
                posted = {
                    e.at: e
                    for ex in view["board"]
                    for who, e in (
                        (ex.topic.example, ex.proof),
                        (ex.topic.recipient, ex.attempt),
                        (ex.topic.recipient, ex.earlier),
                        *((ex.topic.recipient, w) for w in ex.inputs),
                    )
                    if who == i and e is not None
                }
                teacher.history = teacher.draft | dict(sorted(posted.items()))
        for i, (question, reply) in view["exchanges"].items():
            teachers[i].update(turn, question, reply)
        histories = [a.history for a in teachers]
        proposals = []
        for action, x, y in sources(room.lesson, histories):
            k = action.step
            i = action.recipient
            if i not in view["remaining"] or (i, k, action.child) in room.board:
                continue
            if mode == "ordered":
                rank = (action,)
            else:
                has_method = any(
                    e.step == k and e.kind == "reuse" and e.at < y.at
                    for e in histories[i].values()
                )
                rank = (
                    view["remaining"][i],
                    k not in dict(y.carried),
                    prompt(action.previous) != "recheck",
                    prompt(action.previous) != "justify",
                    has_method,
                    not any(r == i and child == k for r, _, child in room.board),
                    any(r == i for r, _, _ in room.board),
                    y.at[0],
                    action,
                )
            proposals.append((rank, action))
        room.teach(min(proposals)[1] if proposals else None)
    return room


def study(source, out, bank=None, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Empty study")
    groups = {}
    for rec in transcripts(source, bank):
        if rec.unit not in groups:
            if limit is not None and len(groups) >= limit:
                continue
            groups[rec.unit] = []
        if rec.turns and compile_lesson(rec.problem, rec.answer).linked:
            groups[rec.unit].append(rec)
    rows = []
    for number, records in enumerate(groups.values()):
        if not records:
            continue
        row = {
            "problem": number,
            "bank": int(any(r.bank for r in records)),
            "sessions": len(records),
            "rounds": max(len(r.turns) for r in records),
        }
        for mode in ("history", "current", "numbers", "ordered"):
            values = run(records, mode).score()
            row["opportunities"] = values.pop("opportunities")
            row.update({mode + "_" + k: v for k, v in values.items()})
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_conference.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--limit", type=int)
    study(**vars(p.parse_args()))
