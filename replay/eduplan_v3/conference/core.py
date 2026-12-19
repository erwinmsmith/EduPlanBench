"""A returned assignment is inspected one answer at a time before marking closes."""

from collections import defaultdict
from dataclasses import dataclass, replace

from ..longitudinal.core import Return, Step


@dataclass(frozen=True)
class Menu:
    course: str
    topic: str
    cases: tuple
    earlier: tuple


@dataclass(frozen=True)
class Episode:
    """Private evaluator record. No whole answer vector goes to the teacher."""

    menu: Menu
    history: tuple
    current: Return | None
    old: tuple
    answers: tuple
    # Evaluator only. Relative gaps from preceding batch closures in reverse order.
    gaps: tuple = ()

    @property
    def need(self):
        return frozenset(1 - y for i, y, lag in self.old)

    @property
    def branching(self):
        # A choice between two remaining assessments after one inspection.
        return len(self.need) == 2 and len(self.answers) >= 3

    @property
    def delayed(self):
        return min(lag for i, y, lag in self.old) > 1

    @property
    def bank(self):
        m = self.menu
        return m.course, m.topic, m.cases


def generate(course, book, stream):
    """No grade filter. Exclude conflicting or duplicated versions of the same stem."""
    past = defaultdict(list)
    for n, b in enumerate(stream):
        now = defaultdict(list)
        for j, y in b.marks:
            for x in book.media[j]:
                now[x].append((j, y))
        for x, marks in sorted(now.items()):
            cases = tuple(j for j, y in marks)
            if len({book.family[j] for j in cases}) != len(cases):
                continue
            old = tuple(
                (i, h, n - u)
                for i, h, u in past[x]
                if all(
                    book.family[i] != book.family[j] and book.rank[i] <= book.rank[j]
                    for j in cases
                )
            )
            if old:
                menu = Menu(course, x, cases, tuple(i for i, h, lag in old))
                yield Episode(menu, stream[:n], b, old, tuple(y for j, y in marks))
        for x, marks in now.items():
            past[x].extend((j, y, n) for j, y in marks)


@dataclass(frozen=True)
class Link:
    earlier: int
    returned: int
    steps: tuple


def lesson(book, menu, notes, opened):
    """Route each historical case to the first observed contrasting example if available."""
    links = []
    for i in menu.earlier:
        h = notes[i]
        j = next((j for j, y in opened if y != h), opened[0][0])
        steps = []
        for q, grade in ((i, h), (j, dict(opened)[j])):
            steps.append(
                Step(q, "explain", None)
                if grade
                else Step(q, "repair", book.media[q][menu.topic][0])
            )
        links.append(
            Link(i, j, tuple(sorted(steps, key=lambda s: s.activity == "repair")))
        )
    return tuple(links)


def valid(book, episode, opened, links):
    """A non-contrast requires a complete search. The grader never infers unseen marks."""
    m = episode.menu
    truth = dict(zip(m.cases, episode.answers, strict=True))
    seen = dict(opened)
    if (
        len(seen) != len(opened)
        or not seen
        or any(truth.get(i) != v for i, v in opened)
    ):
        return False
    truth.update((i, h) for i, h, lag in episode.old)
    if len(links) != len(m.earlier) or {a.earlier for a in links} != set(m.earlier):
        return False
    for a in links:
        i, j = a.earlier, a.returned
        if j not in seen or len(a.steps) != 2 or {s.case for s in a.steps} != {i, j}:
            return False
        if truth[i] == truth[j] and (
            len(seen) != len(m.cases) or 1 - truth[i] in seen.values()
        ):
            return False
        if truth[a.steps[0].case] < truth[a.steps[1].case]:
            return False
        for s in a.steps:
            if truth[s.case]:
                if s.activity != "explain" or s.video is not None:
                    return False
            elif s.activity != "repair" or s.video not in book.media[s.case][m.topic]:
                return False
    return True


class Teacher:
    """One persistent notebook. Delayed grades must be recorded when they first appear."""

    def __init__(self, book, policy):
        self.book = book
        self.policy = policy
        self.notes = {}

    def receive(self, batch):
        self.notes.update(batch.marks)

    def decide(self, menu, opened):
        need = frozenset(1 - self.notes[i] for i in menu.earlier)
        if need.issubset(y for j, y in opened) or len(opened) == len(menu.cases):
            return lesson(self.book, menu, self.notes, opened)
        return self.policy(menu, need, opened)


@dataclass(frozen=True)
class Result:
    opened: tuple
    links: tuple
    passed: bool


def play(book, episode, teacher):
    """Run an independent conference, replaying only already returned work."""
    for b in episode.history:
        teacher.receive(b)
    answers = dict(zip(episode.menu.cases, episode.answers, strict=True))
    opened = ()
    while True:
        action = teacher.decide(episode.menu, opened)
        if isinstance(action, tuple):
            return Result(opened, action, valid(book, episode, opened, action))
        if type(action) is not int or action not in answers:
            raise ValueError("Not an unopened item")
        opened += ((action, answers.pop(action)),)


def restrict(book, episode, level):
    """Use an identical issued menu. Narrow its historical links without using marks."""
    m = episode.menu

    def aligned(i):
        if level == "chapter":
            return all(book.rank[i] == book.rank[j] for j in m.cases)
        if level == "operation":
            return all(
                any(
                    route.topic == m.topic and j in js
                    for route, js in book.tests[i].items()
                )
                for j in m.cases
            )
        raise ValueError(level)

    old = tuple(row for row in episode.old if aligned(row[0]))
    if not old:
        return None
    return replace(
        episode, old=old, menu=replace(m, earlier=tuple(i for i, y, lag in old))
    )
