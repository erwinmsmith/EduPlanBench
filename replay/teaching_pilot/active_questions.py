"""Choose an authentic next teacher question before seeing a MathDial response."""

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

from construct_audit.signals import sha

from .branch_tutor import read_turns
from .calculations import (
    Lesson,
    Slot,
    compile_lesson,
    equations,
    evaluate,
    render,
    replace,
)
from .linked_practice import Assignment, Card, ancestors, work_text
from .quantity_return import (
    Evidence,
    amounts,
    exchanges,
    question_step,
    terms,
    withdrawals,
)
from .repair_stream import Transcript, match


def tags(dialogue):
    """Keep all original teacher moves before the reply, including stacked prompts."""
    pending = []
    for line in dialogue.split("|EOM|"):
        actor, _, content = line.partition(":")
        if actor.strip() == "Teacher":
            mark = re.match(r"^\s*\((\w+)\)", content)
            pending.append(mark[1].casefold() if mark else "unknown")
        else:
            yield tuple(pending)
            pending = []


@dataclass(frozen=True)
class Outcome:
    worked: frozenset
    exposed: frozenset
    derived: frozenset
    attempted: frozenset
    roles: tuple
    prompts: frozenset
    supported: frozenset


@dataclass(frozen=True)
class FollowUp:
    """Name a previous quantity, the claim made and how to teach it."""

    parent: int
    amount: str
    instruction: str
    contrast: str | None = None

    @classmethod
    def for_entry(cls, entry, contrast=None):
        if entry.kind == "reuse":
            move = "apply"
        elif entry.kind in {"justify", "guided"}:
            move = "explain"
        else:
            move = "correct"
        return cls(entry.step, str(entry.calc.stated), move, contrast)


def revise(entries, lesson, reply, row, *, numeric=False):
    """Keep the latest explicit claim per quantity, respecting withdrawals."""
    if not numeric:
        for step, value in withdrawals(lesson, reply, entries.values()):
            if step in entries and entries[step].calc.stated == value:
                del entries[step]
    for e in row:
        entries[e.step] = e


@dataclass(frozen=True)
class Case:
    record: Transcript
    initial: frozenset
    steps: tuple
    before: tuple


def evidence(record, dialogue, lesson):
    """Private scoring data. Work in one case never enters another case's parser."""
    relevant = set(ancestors(lesson))
    stream = exchanges(record, lesson)
    first = next(stream)
    initial = frozenset(
        e.step for e in first if e.kind == "reuse" and e.step in relevant
    )
    givens = set(amounts(record.problem))
    reference = lesson.run()
    unique = {
        x: j
        for j, x in enumerate(reference)
        if reference.count(x) == 1 and x not in givens
    }
    outcomes = []
    claims, before = {}, []
    revise(claims, lesson, record.draft, first)
    for (prompt, reply), row, roles in zip(
        record.turns, stream, tags(dialogue), strict=True
    ):
        before.append(dict(claims))
        revise(claims, lesson, reply, row)
        # A numeric mention can disclose the answer even without an equation.
        # It cannot establish a worked method on its own.
        exposed = {unique[v] for v in amounts(prompt) if v in unique}
        taught = set()
        for eq in equations(prompt):
            anchor = match(lesson, eq, (), {})
            if anchor and anchor.kind == "reuse":
                taught.add(anchor.step)
        shown = taught | exposed
        attempts = set()
        addressed = set()
        proofs = set()
        independent = set()
        for e in row:
            if e.step in relevant:
                addressed.add(e.step)
            if e.step not in relevant or e.basis != "math":
                continue
            attempts.add(e.step)
            if e.kind in ("reuse", "guided"):
                proofs.add(e.step)
                if e.kind == "reuse" and e.step not in shown:
                    independent.add(e.step)
        # The supplied labels are only used on the environment side. A
        # generic greeting or direct telling can still supply a worked example.
        pedagogic = "telling" not in roles and bool(
            {"probing", "focus"}.intersection(roles)
        )
        hidden = addressed - shown - {e.step for e in row if e.mentioned}
        focus = question_step(lesson, prompt, {})
        if focus is not None:
            hidden.intersection_update({focus})
        outcomes.append(
            Outcome(
                frozenset((taught | proofs) & relevant),
                frozenset((shown | proofs) & relevant),
                frozenset(independent),
                frozenset(attempts),
                roles,
                frozenset(hidden if pedagogic else ()),
                frozenset(addressed),
            )
        )
    return Case(record, initial, tuple(outcomes), tuple(before))


@dataclass(frozen=True)
class Topic:
    unit: str
    question: str
    solution: str
    draft: str
    lesson: Lesson
    bank: bool
    cases: tuple
    index: int
    records: int

    @property
    def targets(self):
        return tuple(k for k in ancestors(self.lesson) if self.lesson.parents[k])


def topics(source, bank):
    """Group by normalized question, never by student or teacher label."""
    selected = {}
    with Path(bank).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            public = r["public"]
            if r["unit"] in selected:
                raise ValueError("Duplicate evaluation question")
            selected[r["unit"]] = (public["question"], public["student_work"])
    groups = {}
    reader = gzip.open if Path(source).suffix == ".gz" else open
    with reader(source, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if "problem_text" in r:
                q, d, a, text = (
                    r[k]
                    for k in (
                        "problem_text",
                        "student_answer",
                        "correct_answer",
                        "remediation_reference",
                    )
                )
            else:
                q, d, a, text = (
                    r[k]
                    for k in (
                        "question",
                        "student_incorrect_solution",
                        "ground_truth",
                        "conversation",
                    )
                )
            unit = sha(" ".join(q.casefold().split()))
            if unit in selected and selected[unit] != (q, d):
                raise ValueError("Evaluation question or draft changed")
            if unit not in groups:
                groups[unit] = [q, d, a, [], 0]
            group = groups[unit]
            if group[:3] != [q, d, a]:
                raise ValueError("Incompatible draft or solution")
            group[4] += 1
            c = compile_lesson(q, a)
            turns = read_turns(text)
            if not c.linked or not turns:
                continue
            rec = Transcript(q, unit, d, a, turns, unit in selected, i)
            group[3].append(evidence(rec, text, c))
    if not selected.keys() <= groups.keys():
        raise ValueError("Missing evaluation question")
    return [
        Topic(key, q, a, d, compile_lesson(q, a), key in selected, tuple(cases), i, n)
        for i, (key, (q, d, a, cases, n)) in enumerate(groups.items())
    ]


@dataclass(frozen=True)
class Worksheet:
    problem: str
    example: tuple
    prompt: str
    step: int
    lesson: Lesson
    earlier: Evidence | None = None
    contrast: Evidence | None = None

    def alternate(self):
        """Use only a documented different input, holding other inputs fixed."""
        if self.contrast is None:
            return None
        p = self.contrast.step
        original = self.contrast.calc.stated
        book = Assignment(self.lesson, {self.step: Card(self.step, "formulate")}, {})
        book.answers[p] = original
        tree = replace(
            self.lesson.nodes[self.step].tree,
            {Slot(j): book.answers[j] for j in self.lesson.parents[self.step]},
        )
        try:
            result = evaluate(tree)
        except ZeroDivisionError:
            return None
        if result == self.lesson.nodes[self.step].stated:
            return None
        return Alternative(book, self.step, self.contrast, render(tree), result)

    def begin(self):
        """Give a fresh application. Any selected input has to be solved first."""
        pages = {self.step: Card(self.step, "formulate")}
        if self.earlier:
            k = self.earlier.step
            pages[k] = Card(k, "formulate")
        return Application(self, Assignment(self.lesson, pages, {}))


class Alternative:
    """A separate copy. Replaying a mistake cannot overwrite the repair."""

    def __init__(self, book, k, entry, setup, result):
        self._book = book
        self._step = k
        self._entry = entry
        self._key = setup, result

    def question(self):
        if self._step not in self._book.questions():
            return None
        return {
            "earlier_work": work_text(self._entry),
            "inputs": self._book.questions()[self._step]["inputs"],
            "instruction": "Suppose you had kept this earlier value. Recalculate the next step using the same method. Compare with your corrected result.",
        }

    def answer(self, setup, value):
        return self._book.answer(self._step, value, setup=setup)


INSTRUCTIONS = {
    "correct": "Check this earlier attempt. Correct its setup or value before using it.",
    "explain": "You stated this amount earlier. Derive it before using it.",
    "apply": "Reconstruct your earlier calculation so you can apply it to the next step.",
}


def worked_line(lesson, k):
    tree = replace(
        lesson.nodes[k].tree,
        {Slot(p): lesson.nodes[p].stated for p in lesson.parents[k]},
    )
    return render(tree), render(lesson.nodes[k].stated)


class Application:
    def __init__(self, page, book):
        self._page = page
        self._book = book
        self._hint_used = False
        self._explained = False

    @property
    def step(self):
        return next(iter(self._book.questions()), None)

    def question(self):
        k = self.step
        if k is None:
            return None
        page = self._page
        q = self._book.questions()[k]
        form = {
            "problem": page.problem,
            "examples": (),
            "inputs": q["inputs"],
            "quantity_terms": sorted(terms(page.lesson)[k]),
            "instruction": "Use these inputs to set up the calculation and give its result.",
        }
        if k != page.step:
            # Withhold an already correct setup during reconstruction.
            form["earlier_work"] = (
                work_text(page.earlier)
                if page.earlier.kind != "reuse"
                else render(page.earlier.calc.stated)
            )
            form["instruction"] = INSTRUCTIONS[
                FollowUp.for_entry(page.earlier).instruction
            ]
        else:
            form["examples"] = page.example
            form["hint_context"] = (
                "The optional hint quotes the original discussion. Check it against the given inputs."
            )
            if page.earlier:
                form["your_input"] = render(self._book.answers[page.earlier.step])
                form["instruction"] = (
                    "Apply your previous result. Set up and solve the next calculation."
                )
                if page.contrast and page.contrast.calc.stated in amounts(page.prompt):
                    form["hint_context"] = (
                        "The recorded discussion mentions a previous attempt. "
                        "Use your verified input above when calculating."
                    )
        return form

    def revisit(self):
        if self.step is not None:
            raise ValueError("Complete the application first")
        return self._page.alternate()

    def hint(self):
        if self.step is None:
            raise ValueError("Exercise closed")
        self._hint_used = True
        if self.step != self._page.step:
            return (
                "Check the given inputs against your earlier work before calculating."
            )
        return self._page.prompt

    def explain(self):
        k = self.step
        if k is None:
            raise ValueError("Exercise closed")
        self._explained = True
        setup, value = worked_line(self._page.lesson, k)
        if not self.answer(setup, self._page.lesson.nodes[k].stated):
            raise RuntimeError("Invalid key")
        return f"{setup} = {value}"

    @property
    def status(self):
        if self.step is not None:
            return "open"
        if self._explained:
            return "explained"
        return "solved_with_hint" if self._hint_used else "solved"

    def answer(self, setup, value):
        if self.step is None:
            raise ValueError("Exercise closed")
        return self._book.answer(self.step, value, setup=setup)


@dataclass(frozen=True)
class Ask:
    """Commit to one mathematical quantity before seeing an answer."""

    case: int
    step: int
    follow: FollowUp | None = None


@dataclass(frozen=True)
class Publish:
    """Show an earlier, independently verified calculation as a worked example."""

    case: int
    turn: int
    step: int


@dataclass(frozen=True)
class Prepare:
    """Bring an earlier prompt and a verified derivation to a new exercise."""

    case: int
    turn: int
    proof: Publish
    follow: FollowUp | None = None


class Seminar:
    """Select one live question or retrieve one example at a time.

    Cases advance privately in parallel. After the publication decision the
    original exchanges become available for preparation, never for a second
    live elicitation. Only selected material reaches the shared worksheet.
    """

    def __init__(self, topic):
        if not topic.cases or not topic.targets:
            raise ValueError("No eligible exercise")
        self._topic = topic
        self.time = 0
        self.budget = max(len(c.steps) for c in topic.cases)
        self.worked = {k: (None, 0) for k in topic.cases[0].initial}
        self.shown = set(self.worked)
        self.probes = {}
        self.paired = {}
        self.contrasts = {}
        self.links = {}
        self.methods = {}
        self.checks = {}
        self.publications = []
        self.derived = set()
        self.live = 0
        self.relevant = 0
        self.invited = 0
        self.retrieved = set()
        self.assembled = {}
        self.tried_archive = 0
        self.sealed = set()

    def observe(self):
        if self.time == self.budget:
            return None
        t = self._topic
        return {
            "question": t.question,
            "draft": t.draft,
            "solution": t.solution,
            "round": self.time + 1,
            "remaining": self.budget - self.time,
            "offers": {
                i: {
                    "prompt": c.record.turns[self.time][0],
                    "left": len(c.steps) - self.time,
                }
                for i, c in enumerate(t.cases)
                if self.time < len(c.steps)
            },
            "worked": tuple(sorted(self.worked)),
            "shown": tuple(sorted(self.shown)),
            "open": tuple(sorted(self.probes.keys() - self.worked.keys())),
            "linked": tuple(sorted(self.links.keys() | self.paired.keys())),
        }

    def _prove(self, k, case, turn):
        self.worked.setdefault(k, (case, turn))
        self.shown.add(k)

    def _pair(self, k, i, r, follow):
        # A peer may supply a worked example, never a personal claim.
        if follow is None or follow.parent not in self._topic.lesson.parents[k]:
            return
        case = self._topic.cases[i]
        previous = case.before[r - 1].get(follow.parent)
        if (
            k in self.paired
            or not previous
            or FollowUp.for_entry(previous, follow.contrast) != follow
        ):
            return
        self.paired[k] = (i, r, previous)
        target = self._topic.lesson.nodes[follow.parent].stated
        if previous.calc.stated != target:
            self.contrasts[k] = previous
        elif follow.contrast is not None:
            for snapshot in reversed(case.before[: r - 1]):
                e = snapshot.get(follow.parent)
                if (
                    e
                    and e.calc.stated != target
                    and str(e.calc.stated) == follow.contrast
                ):
                    self.contrasts[k] = e
                    break

    def present(self, action):
        view = self.observe()
        if view is None:
            raise RuntimeError("Finished lesson")
        topic = self._topic
        t = self.time + 1
        if isinstance(action, Prepare):
            ref = action.proof
            k = ref.step
            i, r = action.case, action.turn
            if (
                ref not in self.methods
                or k in self.shown
                or k in self.probes
                or not 0 <= i < len(topic.cases)
                or not 1 <= r <= min(self.time, len(topic.cases[i].steps))
            ):
                raise ValueError("Unavailable archive material")
            event = topic.cases[i].steps[r - 1]
            self.tried_archive += 1
            if k in event.prompts:
                roots = tuple(sorted(set(topic.lesson.parents[k]) & self.worked.keys()))
                self.probes[k] = (i, t)
                if roots:
                    self.links[k] = (i, t, roots)
                self.assembled[k] = (i, r, ref)
                self._pair(k, i, r, action.follow)
            else:
                self.sealed.add(k)
            # Only the chosen worked step is printed. The original learner reply is
            # never displayed in the new exercise. A disclosed hint is not reusable.
            self._prove(k, ref.case, t)
        elif isinstance(action, Publish):
            if action not in self.methods or action.step in self.worked:
                raise ValueError("Unavailable worked example")
            self._prove(action.step, action.case, t)
            self.retrieved.add(action.step)
        elif action is not None:
            if (
                not isinstance(action, Ask)
                or action.case not in view["offers"]
                or action.step not in ancestors(topic.lesson)
            ):
                raise ValueError("No such question or target")
            case = topic.cases[action.case]
            item = case.steps[self.time]
            k = action.step
            self.live += 1
            self.relevant += k in item.supported
            self.invited += k in item.prompts
            # Work must be available before the question. Two calculations in
            # one reply can supply examples but cannot be their own follow-up.
            roots = tuple(sorted(set(topic.lesson.parents[k]) & self.worked.keys()))
            if k in item.prompts - self.shown:
                self.probes.setdefault(k, (action.case, t))
                self._pair(k, action.case, t, action.follow)
                if roots:
                    self.links.setdefault(k, (action.case, t, roots))
            if k in item.derived - self.shown:
                self.derived.add(k)
                if roots:
                    self.checks[k] = (action.case, t)
            self.sealed.update(item.exposed - self.shown - self.probes.keys())
            self.shown.update(item.exposed)
            for k in item.worked:
                self._prove(k, action.case, t)
        self.publications.append(action)
        # No private prompt or untaken option is forwarded to the public display.
        batch = {}
        catalogue = []
        for i in view["offers"]:
            c = topic.cases[i]
            batch[i] = c.record.turns[self.time]
            for k in sorted(c.steps[self.time].worked):
                ref = Publish(i, t, k)
                self.methods[ref] = self.example(k)
                catalogue.append(ref)
        self.time = t
        return {"exchanges": batch, "new_examples": tuple(catalogue)}

    def example(self, k):
        return " = ".join(worked_line(self._topic.lesson, k))

    def worksheet(self):
        result = {}
        for k in self.probes.keys() & self.worked.keys():
            i, t = self.probes[k]
            parents = ()
            if k in self.links:
                i, t, parents = self.links[k]
            if k in self.assembled:
                i, t, _ = self.assembled[k]
            earlier = None
            if k in self.paired:
                i, t, earlier = self.paired[k]
                parents = tuple(
                    p
                    for p in self._topic.lesson.parents[k]
                    if p != earlier.step
                    and self.worked.get(p, (None, self.time + 1))[1] < self.probes[k][1]
                )
            request = self._topic.cases[i].record.turns[t - 1][0]
            result[k] = Worksheet(
                self._topic.question,
                tuple(self.example(p) for p in parents),
                request,
                k,
                self._topic.lesson,
                earlier,
                self.contrasts.get(k),
            )
        return result

    def score(self):
        if self.observe() is not None:
            raise RuntimeError("Unfinished lesson")
        ready = self.probes.keys() & self.worked.keys()
        chained = ready & self.links.keys()
        recovered = {k for k in ready if self.worked[k][1] > self.probes[k][1]}
        personal = {k: self.paired[k] for k in ready & self.paired.keys()}
        cases = list(personal.values())
        return {
            "ready": len(ready),
            "dependencies": len(personal.keys() | chained),
            "personal": len(personal),
            "consequence": sum(
                page.alternate() is not None for page in self.worksheet().values()
            ),
            "personal_questions": int(bool(personal)),
            "personal_final": int(self._topic.lesson.final in personal),
            "post_draft": sum(e.at[0] > 0 for _, _, e in cases),
            "intervening": sum(0 < e.at[0] < r - 1 for _, r, e in cases),
            "live_personal": len(personal.keys() - self.assembled.keys()),
            **{
                name: sum(
                    FollowUp.for_entry(e).instruction == name for _, _, e in cases
                )
                for name in INSTRUCTIONS
            },
            "coverage": int(bool(ready)),
            "chained": len(chained),
            "fresh": sum(
                any(self.worked[k][1] > 0 for k in self.links[j][2]) for j in chained
            ),
            "final": int(self._topic.lesson.final in chained),
            "corrected": len(recovered),
            "retrieved": len(recovered & self.retrieved),
            "direct": len(self.checks),
            "same_turn": sum(
                self.checks.get(k) == self.links[k][:2]
                for k in chained - self.assembled.keys()
            ),
            "opened": len(self.probes),
            "premature": len(self.sealed),
            "worked": len(self.worked),
            "archived": len(self.assembled),
            "archived_from_other_case": sum(
                i != ref.case for i, _, ref in self.assembled.values()
            ),
            "archived_attempts": self.tried_archive,
            "live_ready": len(ready - self.assembled.keys()),
            "live_chained": len(chained - self.assembled.keys()),
            "asked": self.live,
            "on_topic": self.relevant,
            "supported": self.invited,
        }
