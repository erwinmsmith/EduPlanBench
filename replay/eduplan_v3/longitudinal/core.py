"""Cumulative reviews. A new assignment can reopen several prior teaching goals."""

from dataclasses import dataclass
from itertools import permutations, product

from ..offering.core import Term, batches
from ..offering.feedback import paper_views
from ..offering.source import waves


@dataclass(frozen=True)
class Return:
    # Entire returned work, including positions outside the annotated graph.
    paper: tuple
    marks: tuple

    @property
    def shape(self):
        return (
            tuple((s, tuple(j for j, _ in js)) for s, js in self.paper),
            tuple(i for i, _ in self.marks),
        )


def timeline(book, slots, work):
    blocks = batches(work)
    Term(book, slots, blocks)  # Repeated submissions, placement and grade validation.
    papers = paper_views(waves(work))
    return tuple(Return(p, b.marks) for p, b in zip(papers, blocks, strict=True))


@dataclass(frozen=True)
class Goal:
    old: int
    new: int


def requests(book, prior, current):
    """The roster keeps case identities, never grades. No advance focus cue."""
    for i in sorted(prior):
        for j in current:
            if any(j in js for js in book.tests[i].values()):
                yield Goal(i, j)


@dataclass(frozen=True)
class Step:
    case: int
    activity: str
    video: str | None


@dataclass(frozen=True)
class Lesson:
    operation: str
    topic: str
    steps: tuple[Step, Step]


def routes(book, goal):
    return sorted(r for r, ids in book.tests[goal.old].items() if goal.new in ids)


def plan(book, goal, earlier, latest):
    """Retrieve a positive example before a repair. Ties follow course chronology."""
    r = routes(book, goal)[0]
    steps = []
    for case, grade in ((goal.old, earlier), (goal.new, latest)):
        if grade:
            steps.append(Step(case, "explain", None))
        else:
            steps.append(Step(case, "repair", book.media[case][r.topic][0]))
    if latest > earlier:
        steps.reverse()
    return Lesson(r.skill, r.topic, tuple(steps))


def valid(book, goal, truth, lesson):
    if not any(
        (r.skill, r.topic) == (lesson.operation, lesson.topic)
        for r in routes(book, goal)
    ):
        return False
    if (
        not isinstance(lesson.steps, tuple)
        or len(lesson.steps) != 2
        or not all(isinstance(s, Step) for s in lesson.steps)
        or {s.case for s in lesson.steps} != {goal.old, goal.new}
    ):
        return False
    repairing = False
    for s in lesson.steps:
        if truth[s.case]:
            if repairing or s.activity != "explain" or s.video is not None:
                return False
        else:
            if (
                s.activity != "repair"
                or s.video not in book.media[s.case][lesson.topic]
            ):
                return False
            repairing = True
    return True


def fixed(book, goal):
    """All role assignments in fixed order, with no grade-dependent generation."""
    for r in routes(book, goal):
        for order in permutations((goal.old, goal.new)):
            choices = [
                (
                    Step(i, "explain", None),
                    *(Step(i, "repair", v) for v in book.media[i][r.topic]),
                )
                for i in order
            ]
            for steps in product(*choices):
                yield Lesson(r.skill, r.topic, steps)


class Ledger:
    """One pass over new returns. Store only the results that could be cited later."""

    def __init__(self, book):
        self.book = book
        self.notes = {}

    def respond(self, current, goals):
        grades = dict(current.marks)
        result = {
            g: plan(self.book, g, self.notes[g.old], grades[g.new]) for g in goals
        }
        self.notes.update((i, y) for i, y in current.marks if self.book.tests[i])
        return result


@dataclass(frozen=True)
class Pair:
    course: str
    goal: Goal
    start: int
    history: tuple[Return, ...]

    @property
    def grades(self):
        return (
            dict(self.history[self.start].marks)[self.goal.old],
            dict(self.history[-1].marks)[self.goal.new],
        )

    @property
    def lag(self):
        return len(self.history) - self.start - 1


def play(course, book, stream, teacher):
    """Pass only this return and its requests. Use a new teacher for each student."""
    locations = {}
    for n, batch in enumerate(stream):
        goals = tuple(requests(book, locations, dict(batch.marks)))
        answers = teacher.respond(batch, goals)
        for g in goals:
            row = Pair(course, g, locations[g.old], stream[: n + 1])
            truth = dict(zip((g.old, g.new), row.grades, strict=True))
            answer = answers.get(g)
            yield row, isinstance(answer, Lesson) and valid(book, g, truth, answer)
        locations.update((i, n) for i, _ in batch.marks)


class FixedCatalog:
    """Scan a static plan list using only marks actually received so far."""

    def __init__(self, book):
        self.book = book
        self.grades = {}

    def respond(self, current, goals):
        self.grades.update(current.marks)
        return {
            g: next(
                (a for a in fixed(self.book, g) if valid(self.book, g, self.grades, a)),
                None,
            )
            for g in goals
        }


def replay(course, book, stream):
    """Give both policies the same public stream, never the evaluator record."""
    ledger = play(course, book, stream, Ledger(book))
    scan = play(course, book, stream, FixedCatalog(book))
    for (pair, ok), (other, kept) in zip(ledger, scan, strict=True):
        if not ok:
            raise RuntimeError("Invalid ledger lesson")
        if pair != other or not kept:
            raise RuntimeError("Fixed catalog omitted a feasible plan")
        yield pair


class RecentOperation:
    """Remember the latest result per operation, even across unrelated assignments.

    If a batch contains several relevant items, keep that entire batch for
    this operation. A missing case falls back to the within-batch majority.
    """

    def __init__(self, book):
        self.book = book
        self.recent = {}

    def respond(self, current, goals):
        now = dict(current.marks)
        result = {}
        for g in goals:
            op = routes(self.book, g)[0].skill
            last = self.recent[op]
            guess = last.get(g.old, int(sum(last.values()) * 2 > len(last)))
            result[g] = plan(self.book, g, guess, now[g.new])
        by_skill = {}
        for i, y in now.items():
            for op in self.book.skills[i]:
                by_skill.setdefault(op, {})[i] = y
        self.recent.update(by_skill)
        return result


def evaluate_pair(book, row, create, interval):
    """Score a matched case using a fresh teacher and the actual preceding stream."""
    history = row.history[row.start :] if interval else row.history
    for observed, ok in play(row.course, book, history, create(book)):
        if observed.goal == row.goal:
            return ok
    raise ValueError("Reference not observed")
