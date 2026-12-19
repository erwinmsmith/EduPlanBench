"""Move from returned work to a concrete lesson and an independent next assignment."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from ..transfer.core import Context
from ..transfer.priority import minimal, precedes
from .source import waves


@dataclass(frozen=True)
class Batch:
    slots: tuple
    marks: tuple


@dataclass(frozen=True)
class Snapshot:
    history: tuple = ()
    shown: frozenset = frozenset()
    pending: frozenset = frozenset()
    errors: tuple = ()

    def context(self):
        i = self.errors[0]
        previous = tuple(
            row for block in self.history for row in block.marks if row[0] != i
        )
        return Context((*previous, (i, 0)), self.shown)


def batches(assignments):
    """Keep overlapping work together. Withhold conflicting scores for one case."""
    result = []
    for wave in waves(assignments):
        items = defaultdict(set)
        for work in wave["work"]:
            for i, y in work["marks"]:
                items[i].add(y)
        result.append(
            Batch(
                tuple(sorted(a["slot"] for a in wave["work"])),
                tuple(
                    sorted((i, next(iter(v))) for i, v in items.items() if len(v) == 1)
                ),
            )
        )
    return tuple(result)


@dataclass(frozen=True, order=True)
class Review:
    topic: str
    operation: str
    example: int
    method: str
    lecture: str


def evidence(book, past, current):
    """Every truthful cross-assignment comparison. The learner supplies the grades."""
    out = set()
    for block in past:
        for j, grade in block.marks:
            for route, cases in book.tests[j].items():
                if current in cases:
                    out.add(
                        Review(
                            route.topic,
                            route.skill,
                            j,
                            "worked_contrast" if grade else "joint_correction",
                            book.media[current][route.topic][0],
                        )
                    )
    return tuple(sorted(out))


def released(book, state, block):
    """A response is eligible once. A whole returned batch precedes any new choice."""
    shown = {book.family[i] for i in state.shown}
    old = {book.family[i] for b in state.history for i, y in b.marks}
    visible = tuple((i, y) for i, y in block.marks if book.family[i] not in shown)
    fresh = {i for i, y in visible if book.family[i] not in old}
    hits = set()
    paired = set()
    waiting = set()
    for cases, pair in state.pending:
        matches = fresh.intersection(cases)
        if matches:
            hits.update(book.family[i] for i in matches)
            if pair:
                paired.update(book.family[i] for i in matches)
        else:
            waiting.add((cases, pair))
    scores = Counter(
        checks=len(hits),
        paired=len(paired),
        hidden=len(block.marks) - len(visible),
        hidden_errors=sum(
            1 for i, y in block.marks if not y and book.family[i] in shown
        ),
    )
    return Snapshot(
        (*state.history, Batch(block.slots, visible)),
        state.shown,
        frozenset(waiting),
        tuple(i for i, y in visible if not y and book.skills[i]),
    ), scores


class Term:
    """A policy never receives the future exercise sequence, registration or timestamps."""

    def __init__(self, book, slots, blocks):
        self.book = book
        self.slots = slots
        self.blocks = blocks
        if len({s for b in blocks for s in b.slots}) != sum(
            len(b.slots) for b in blocks
        ):
            raise ValueError("Assignment reopened")
        observed = set()
        for block in blocks:
            for i, y in block.marks:
                if i in observed or y not in (0, 1) or slots[i] not in block.slots:
                    raise ValueError("Invalid or repeated assessment")
                observed.add(i)

    def menu(self, state):
        closed = {x for b in state.history for x in b.slots}
        previous = {i for b in state.history[:-1] for i, y in b.marks}
        ctx = state.context()
        out = {}
        for a in self.book.menu(ctx):
            if a.example != -1:
                if a.example not in self.slots:
                    continue
                # No within-assignment example. An unattempted item from an
                # already closed assignment cannot act as a learner success.
                if self.slots[a.example] in closed and a.example not in previous:
                    continue
            tests = tuple(
                j
                for j in self.book.remaining(ctx, a)
                if j in self.slots and self.slots[j] not in closed
            )
            if tests:
                out[a] = tests
        return out

    def commit(self, state, action, menu):
        if action not in menu:
            raise ValueError("Unavailable lesson")
        paired = action.example != -1
        shown = state.shown
        if paired and self.book.role(state.context(), action) == "new_solution":
            shown = shown | {action.example}
        return replace(
            state,
            shown=shown,
            errors=state.errors[1:],
            pending=state.pending | {(menu[action], paired)},
        )

    def advance(self, pos, state):
        scores = Counter()
        while True:
            if state.errors:
                menu = self.menu(state)
                if menu:
                    return pos, state, menu, scores
                state = replace(state, errors=state.errors[1:])
            elif pos < len(self.blocks):
                state, delta = released(self.book, state, self.blocks[pos])
                pos += 1
                scores.update(delta)
            else:
                return pos, state, {}, scores

    def play(self, choose, *, batch_plan=False):
        pos = 0
        state = Snapshot()
        total = Counter(
            terms=1,
            checks=0,
            paired=0,
            lessons=0,
            hidden=0,
            hidden_errors=0,
            grounded=0,
            choices=0,
            unanswered=0,
        )
        while True:
            pos, state, menu, delta = self.advance(pos, state)
            total.update(delta)
            if not menu:
                total["unanswered"] = len(state.pending)
                return total
            ctx = state.context()
            action = (
                choose(self.book, self.slots, state)
                if batch_plan
                else choose(self.book, ctx, tuple(menu))
            )
            total.update(
                lessons=1,
                choices=int(len(menu) > 1),
                grounded=int(self.book.role(ctx, action) == "successful"),
            )
            state = self.commit(state, action, menu)

    def optimum(self, view="fixed"):
        """Optimize distinct paired observations over the full course, including failures."""

        @lru_cache(None)
        def visit(pos, state):
            pos, state, menu, delta = self.advance(pos, state)
            if not menu:
                return delta["paired"], (frozenset(),)
            best = -1
            rules = []
            for a in menu:
                score, tail = visit(pos, self.commit(state, a, menu))
                if score > best:
                    best = score
                    rules = []
                if score == best:
                    needed = precedes(state.context(), a, tuple(menu), view)
                    rules.extend(needed | t for t in tail)
            return delta["paired"] + best, minimal(rules)

        return visit(0, Snapshot())


def joint(terms):
    """Exact ceiling for a common decision on identical observed assignment histories."""

    @lru_cache(None)
    def solve(rows, state):
        score = 0
        groups = defaultdict(list)
        for i, pos in rows:
            pos, s, menu, delta = terms[i].advance(pos, state)
            score += delta["paired"]
            if menu:
                groups[s].append((i, pos))
        for s, group in groups.items():
            term = terms[group[0][0]]
            menu = term.menu(s)
            score += max(solve(tuple(group), term.commit(s, a, menu)) for a in menu)
        return score

    return solve(tuple((i, 0) for i in range(len(terms))), Snapshot())
