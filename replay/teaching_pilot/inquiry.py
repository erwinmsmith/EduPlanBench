"""Pick a quantity before a reply, then respond to that learner's work."""

from dataclasses import dataclass

from .active_questions import Worksheet, worked_line
from .calculations import canonical
from .linked_practice import Assignment, Card, work_text
from .quantity_return import Evidence, exchanges
from .reasoning_class import (
    MOVES,
    Clinic,
    Page,
    Workshop,
    contrasts,
    exchange,
    sentences,
    support,
)


@dataclass(frozen=True)
class Claim:
    step: int
    entry: Evidence | None
    activity: str


def claims(row, steps):
    """Index actual assertions, not shared vocabulary. Abstain on conflicting work in one sentence."""
    grouped = {}
    for e in row:
        if e.step not in steps:
            continue
        if e.calc.tree is None:
            move = "reconstruct"
        elif e.kind in ("reuse", "guided"):
            move = "interpret"
        else:
            move = "audit"
        grouped.setdefault((e.at[1], e.step), []).append(Claim(e.step, e, move))
    for (sentence, k), items in grouped.items():
        if len({fingerprint(c) for c in items}) == 1:
            yield sentence, k, items[0]


def fingerprint(claim):
    calc = claim.entry.calc
    return (canonical(calc.tree), calc.stated)


def comparison(old, new):
    """Describe a documented difference, without inferring mastery."""
    a, b = fingerprint(old), fingerprint(new)
    if a == b:
        return "same"
    if a[0] is None or b[0] is None:
        if a[1] != b[1]:
            return "amount"
        return "supply_method" if a[0] is None else "state_result"
    return "method" if a[0] != b[0] else "arithmetic"


ACTIVITIES = (*MOVES, "locate")


def opportunities(case, lesson, t, row, steps):
    """A grounded question may start an inquiry. The return needs a learner assertion."""
    out = {(j, k): c for j, k, c in claims(row, steps)}
    if t:
        observed = {(e.at[1], e.step) for e in row}
        roles = case.steps[t - 1].roles
        if "telling" not in roles and {"probing", "focus"}.intersection(roles):
            q, r = exchange(case, t)
            for j, line in sentences(r).items():
                for k, moves in support(
                    lesson, (), q, line, case.record.problem
                ).items():
                    if "interpret" in moves and (j, k) not in observed:
                        out.setdefault((j, k), Claim(k, None, "locate"))
    return out


def change(old, new):
    """Admit new work, never a repeated amount or a reworded formula."""
    if new.entry is None:
        return None
    if old.entry is None:
        return "formulate" if new.entry.calc.tree is not None else None
    kind = comparison(old, new)
    return None if kind in ("same", "state_result") else kind


class Inquiry(Clinic):
    def __init__(self, topic):
        super().__init__(topic)
        self._streams = [exchanges(c.record, self.lesson) for c in topic.cases]
        self._entries = {}
        self._waiting = False
        self.focus = None
        self._sent = {}
        self._links = {}
        self.revisions = {}
        self._versions = {}
        self.agenda = []

        for i, stream in enumerate(self._streams):
            self._read(i, 0, next(stream))

    def _read(self, i, t, row):
        for (j, k), c in opportunities(
            self._topic.cases[i], self.lesson, t, row, self.steps
        ).items():
            self._entries[i, t, j, k] = c
            self._evidence.setdefault((i, (t, j)), {})[k] = (c.activity,)
            self._claims[i, t, j] = tuple(e for e in row if e.at[1] == j)
            if t and (i, k) in self.pages and c.entry is not None:
                opening = self.pages[i, k]
                kind = change(self._entry(i, k, opening), c)
                if kind and opening.issued < t:
                    revised = Page(t, j, t, c.activity)
                    self.revisions.setdefault((i, k), (opening, revised, kind))
                versions = self._versions.setdefault((i, k), [])
                latest = versions[-1] if versions else opening
                if change(self._entry(i, k, latest), c):
                    versions.append(Page(t, j, t, c.activity))
        for j in sentences(exchange(self._topic.cases[i], t)[1]):
            self._evidence.setdefault((i, (t, j)), {})

    def observe(self):
        if self._waiting or self._due:
            raise RuntimeError("Finish this workshop first")
        if self.time == max(self.ends):
            return None
        self._waiting = True
        t = self.time + 1
        return {
            "problem": self._topic.question,
            "draft": self._topic.draft,
            "time": t,
            "ends": self.ends,
            "pages": {key: v.issued for key, v in self.pages.items()},
            "connected": tuple(self.connected),
            "returned": tuple(self.revisions),
            "batch": {
                i: (exchange(c, t)[0], "")
                for i, c in enumerate(self._topic.cases)
                if self.ends[i] >= t
            },
        }

    def receive(self):
        raise RuntimeError("Use observe, commit, then teach")

    def commit(self, k):
        if not self._waiting or self._due:
            raise RuntimeError("Observe the current questions first")
        if k is not None and k not in self.steps:
            raise ValueError("Unknown focus")
        self.focus = k
        self.agenda.append(k)
        self.time += 1
        self._waiting = False
        self._due = True
        batch = {}
        for i, case in enumerate(self._topic.cases):
            if self.ends[i] >= self.time:
                self._read(i, self.time, next(self._streams[i]))
                batch[i] = exchange(case, self.time)
        return batch

    def teach(self, action):
        if not self._due:
            raise RuntimeError("No decision due")
        if action is not None and (
            not isinstance(action, Workshop) or action.step != self.focus
        ):
            raise ValueError("The workshop must use the announced quantity")
        citations = action.citations if action else ()
        if len(dict(citations)) != len(citations):
            raise ValueError("One activity per case")
        for i, (t, j, move) in citations:
            if (
                (i, (t, j)) not in self._evidence
                or t <= 0
                or self.ends[i] < self.time
                or move not in ACTIVITIES
            ):
                raise ValueError(
                    "Use an observed personal statement from a present case"
                )
        accepted = []
        k = self.focus
        for i, (t, j, move) in citations:
            c = self._entries.get((i, t, j, k))
            if not c or c.activity != move:
                continue
            page = Page(t, j, self.time, move)
            closed = False
            if c.entry is not None:
                for h in self.adjacent[k]:
                    key = i, min(h, k), max(h, k)
                    first = self.pages.get((i, h))
                    if first and first.issued < t and key not in self.connected:
                        self.connected[key] = self.time
                        self.replies[key] = h, page
                        self._links[key] = first
                        closed = True
            # A historical assertion can finish an inquiry, never start one retroactively.
            if t == self.time and (i, k) not in self.pages:
                self.pages[i, k] = page
            if closed or t == self.time:
                self._sent[i, k, self.time] = page
                accepted.append(i)
        self._due = False
        self.history.append((action, tuple(accepted)))
        return tuple(accepted)

    def _entry(self, i, k, page):
        return self._entries[i, page.turn, page.sentence, k]

    def comparison(self, i, k, page):
        claim = self._entry(i, k, page)
        if claim.entry is None:
            line = sentences(exchange(self._topic.cases[i], page.turn)[1])[
                page.sentence
            ]
            ref = self.lesson.nodes[k].line
            return {
                "move": "locate",
                "task": "Identify which quantity the question asks about. Compare its conditions with those in the submitted explanation.",
                "resource": {"statement": line, "conditions": contrasts(ref, line)},
                "reference": ref,
            }
        prompts = {
            "interpret": "Which quantity is obtained here? Explain what each input represents and where this result can be used.",
            "audit": "Check the setup and the computed amount separately. Trace each input back to the problem or an earlier step.",
            "reconstruct": "What does this stated amount refer to? Reconstruct the missing calculation from the problem.",
        }
        return {
            "move": page.move,
            "reference": self.lesson.nodes[k].line,
            "resource": {"work": work_text(claim.entry)},
            "task": prompts[page.move],
        }

    def prior(self, i, k, page):
        """Most recent distinct earlier version. A repeated first draft is one version."""
        current = self._entry(i, k, page)
        if current.entry is None:
            return None
        candidates = [
            (t, j, c)
            for (a, t, j, h), c in self._entries.items()
            if a == i
            and h == k
            and t < page.turn
            and c.entry is not None
            and fingerprint(current) != fingerprint(c)
        ]
        return max(candidates, default=None)

    def edit(self, i, k, page):
        old = self.prior(i, k, page)
        if not old:
            return None
        t, j, c = old
        return {
            "turn": t,
            "sentence": j,
            "previous": work_text(c.entry),
            "change": comparison(c, self._entry(i, k, page)),
            "task": "Compare these two submissions. Identify what changed and check the new reasoning against the problem.",
        }

    def latest_version(self, i, h, first, reply):
        return next(
            (
                pg
                for pg in reversed(self._versions.get((i, h), ()))
                if first.turn < pg.turn < reply.turn
            ),
            first,
        )

    def part(self, i, h, page):
        question, answer = exchange(self._topic.cases[i], page.turn)
        return {
            "step": h,
            "turn": page.turn,
            "issued": page.issued,
            "sentence": page.sentence,
            "question": question,
            "claim": sentences(answer)[page.sentence],
            "lesson": self.comparison(i, h, page),
            "revision": self.edit(i, h, page),
        }

    def revision(self, i, k):
        a, b, kind = self.revisions[i, k]
        return {
            "case": i,
            "target": k,
            "change": kind,
            "first": self.part(i, k, a),
            "second": self.part(i, k, b),
            "task": "Check the new setup against the original reasoning. Derive the amount independently.",
        }

    def revision_book(self, i, k):
        if (i, k) not in self.revisions:
            raise ValueError("No new work on this question")
        return Assignment(self.lesson, {k: Card(k, "formulate")}, {})

    def verify_revision(self, i, k):
        a, b, _ = self.revisions[i, k]
        if not 0 < a.turn == a.issued < b.turn <= self.ends[i]:
            raise AssertionError("Incorrect revision chronology")
        book = self.revision_book(i, k)
        question = book.questions()[k]
        setup, value = worked_line(self.lesson, k)
        if book.answer(k, value, setup="") or not book.answer(k, value, setup=setup):
            raise AssertionError("Incorrect revision key")
        return {"question": question, "setup": setup, "value": str(value)}

    def alternate(self, i, p, k):
        start, reply = self.replies[i, p, k]
        original = self._links[i, p, k]
        page = self.latest_version(i, p, original, reply) if start == p else reply
        current = self._entry(i, p, page)
        prior = self.prior(i, p, page)
        for c in [current, prior[2]] if prior else [current]:
            if c.entry is None:
                continue
            alt = Worksheet(
                self._topic.question, (), "", k, self.lesson, c.entry, c.entry
            ).alternate()
            if alt:
                return alt
        return None

    def review(self, i, p, k):
        start, reply = self.replies[i, p, k]
        other = k if start == p else p
        first = self._links[i, p, k]
        updated = self.latest_version(i, start, first, reply)
        return {
            "case": i,
            "input": p,
            "application": k,
            "first": self.part(i, start, first),
            "updated": self.part(i, start, updated) if updated != first else None,
            "second": self.part(i, other, reply),
            "task": "Use the corrected input in the later calculation."
            if start == p
            else "Reconstruct the missing input and use it to check the earlier conclusion.",
        }

    def score(self):
        if self._due or self._waiting or self.time != max(self.ends):
            raise RuntimeError("Unfinished workshop")
        pages = []
        corrections = edits = direct = continued = 0
        for key, (start, r) in self.replies.items():
            i, p, k = key
            f = self._links[key]
            if not (0 < f.turn <= f.issued < r.turn <= r.issued <= self.ends[i]):
                raise AssertionError("Invalid provenance")
            endpoints = ((start, f), (k if start == p else p, r))
            pages.extend(page for _, page in endpoints)
            edits += any(self.prior(i, h, page) for h, page in endpoints)
            corrections += any(page.move == "audit" for _, page in endpoints)
            direct += all(
                self._entry(i, h, page).entry is not None
                and self._entry(i, h, page).entry.basis == "math"
                for h, page in endpoints
            )
            continued += any(
                a == i and start in (b, c) and time <= f.issued
                for (a, b, c), time in self.connected.items()
            )
        return {
            "links": len(self.connected),
            "revisions": len(self.revisions),
            "updated": sum(
                self.review(*key)["updated"] is not None for key in self.connected
            ),
            "covered": len(
                {i for i, k in self.revisions} | {i for i, p, k in self.connected}
            ),
            "served": len({i for i, p, k in self.connected}),
            "goal": len({i for i, p, k in self.connected if k == self.lesson.final}),
            "complete": sum(
                all((i, p, k) in self.connected for p, k in self.edges)
                for i in range(len(self.ends))
            ),
            "backward": sum(h == k for (i, p, k), (h, _) in self.replies.items()),
            "changed": edits,
            "audit": corrections,
            "two_methods": direct,
            "continued": continued,
            "context": sum(x.move == "locate" for x in pages),
            "earlier": sum(x.turn < x.issued for x in pages),
            "utterances": len(self._sent),
        }
