"""A teacher reviews a current chapter against a requested older exercise."""

from dataclasses import dataclass

from ..unitreview.core import TOPIC
from .orders import contrasts, edge, independent


@dataclass(frozen=True)
class Request:
    course: str
    anchor: int | None
    cases: tuple


@dataclass(frozen=True)
class Proposal:
    previous: int | None
    focus: str | None
    next_case: int
    next_focus: str
    seek: str
    question: str


@dataclass(frozen=True)
class Feedback:
    proposal: Proposal
    grade: int
    mode: str
    role: str
    lecture: str | None
    video: str | None
    revisit_prompt: str | None
    revisit_video: str | None


def instruction(tags, guidance, request, previous, grade, next_case):
    label = tags[next_case]
    lecture = guidance["mapping"][request.course][label["item"]]
    return Proposal(
        previous,
        None if previous is None else tags[previous]["cue"],
        next_case,
        label["cue"],
        {None: "start", 0: "successful_example", 1: "error_to_examine"}[grade],
        guidance["prompts"][lecture],
    )


def respond(book, tags, guidance, request, proposal, previous_grade, grade):
    code = guidance["mapping"][request.course][tags[proposal.next_case]["item"]]
    revisit = previous_grade == 0 and grade == 1
    old = proposal.previous
    old_code = (
        guidance["mapping"][request.course][tags[old]["item"]] if revisit else None
    )
    return Feedback(
        proposal,
        grade,
        {
            (None, 0): "opening_correction",
            (None, 1): "opening_explanation",
            (1, 0): "apply_then_correct",
            (0, 1): "revisit_with_example",
            (1, 1): "compare_methods",
            (0, 0): "joint_correction",
        }[previous_grade, grade],
        "explain" if grade else "repair",
        None if grade else code,
        None if grade else book.media[proposal.next_case][TOPIC][0],
        guidance["prompts"][old_code] if revisit else None,
        book.media[old][TOPIC][0] if revisit else None,
    )


class Teacher:
    """A fresh notebook per request. The old case identity is announced after the returns."""

    def __init__(self, book, tags, guidance, select, *, disjoint=False):
        self.disjoint = disjoint
        self.notes = {}
        self.book = book
        self.tags = tags
        self.guide = guidance
        self.select = select

    def receive(self, block):
        self.notes.update(block.marks)

    def propose(self, request, opened):
        start = None if request.anchor is None else self.notes[request.anchor]
        last, y = request.anchor, start
        for i, h in opened:
            last, y = (None, None) if self.disjoint and edge(y, h) else (i, h)
        relative = tuple((request.cases.index(i), h) for i, h in opened)
        j = self.select(start, relative)
        if type(j) is not int or j < 0 or j >= len(request.cases):
            raise ValueError("Unknown case")
        return instruction(self.tags, self.guide, request, last, y, request.cases[j])

    def teach(self, request, proposal, grade):
        previous = (
            self.notes[proposal.previous] if proposal.previous is not None else None
        )
        lesson = respond(
            self.book, self.tags, self.guide, request, proposal, previous, grade
        )
        self.notes[proposal.next_case] = grade
        return lesson


def replay(book, tags, guidance, episode, anchor, teacher, *, disjoint=False):
    """Only the evaluator receives episode.answers. Commit the next prompt before opening."""
    for b in episode.history:
        teacher.receive(b)
    earlier = {i: h for i, h, lag in episode.old}
    if anchor is not None and anchor not in earlier:
        raise ValueError("Unknown prior case")
    req = Request(episode.menu.course, anchor, episode.menu.cases)
    truth = dict(zip(req.cases, episode.answers, strict=True))
    if len(truth) != len(req.cases) or truth.keys() & earlier.keys():
        raise ValueError("Reused problem")
    opened = ()
    log = []
    last = anchor
    previous = earlier.get(anchor)
    while truth:
        pre = teacher.propose(req, opened)
        j = pre.next_case
        if j not in truth or pre != instruction(tags, guidance, req, last, previous, j):
            raise ValueError("Repeated case or unsupported request")
        grade = truth.pop(j)
        result = teacher.teach(req, pre, grade)
        if result != respond(book, tags, guidance, req, pre, previous, grade):
            raise ValueError("Wrong activity or lecture")
        log.append(result)
        opened += ((j, grade),)
        last, previous = (
            (None, None) if disjoint and edge(previous, grade) else (j, grade)
        )
    return tuple(log)


def measure(start, marks):
    """The previous case is an example or a correction, never a second student."""
    chain = (start, *marks)
    into_error = sum(a == 1 and b == 0 for a, b in zip(chain, marks))
    after_error = sum(a == 0 and b == 1 for a, b in zip(chain, marks))
    immediate = sum(
        not y and (chain[j] == 1 or 1 in marks[j + 1 : j + 2])
        for j, y in enumerate(marks)
    )
    total = contrasts(start, marks)
    if into_error + after_error != total:
        raise AssertionError("Bad transition accounting")
    return {
        "links": total,
        "pairs": independent(start, marks),
        "example_first": into_error,
        "error_first": after_error,
        "distinct": immediate,
        "anywhere": marks.count(0) * int(1 in chain),
        "repaired": marks.count(0),
        "later": sum(y == 0 and 1 in marks[j + 1 :] for j, y in enumerate(marks)),
        "delay": sum(i for i, y in enumerate(marks) if y == 0),
    }


def simulate(answers, start, select):
    """Fast controller replay for an identical menu without material rendering."""
    opened = ()
    while len(opened) < len(answers):
        j = select(start, opened)
        if type(j) is not int or j in dict(opened) or not 0 <= j < len(answers):
            raise ValueError("Invalid inspection")
        opened += ((j, answers[j]),)
    return opened
