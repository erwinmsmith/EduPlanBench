"""Build a working revision exercise as the learner posts new calculations."""

from dataclasses import dataclass
from fractions import Fraction

from .calculations import Slot, canonical, evaluate, leaves, render, replace
from .repair_stream import stream


@dataclass(frozen=True)
class Card:
    step: int
    kind: str
    source: tuple | None = None
    parent: int | None = None

    @classmethod
    def from_work(cls, event):
        return cls(event.step, event.kind, event.at)


def ancestors(lesson):
    result = set()

    def visit(k):
        if k in result:
            return
        result.add(k)
        for p in lesson.parents[k]:
            visit(p)

    if lesson.final >= 0:
        visit(lesson.final)
    return tuple(sorted(result))


def active(lesson, pages):
    """Only application questions depend on a particular earlier card.
    A question with its own evidence can also start a new practice path."""
    live = set()
    for k in sorted(pages):
        card = pages[k]
        if card.kind != "apply" or card.parent in live:
            live.add(k)
    return live


def links(lesson, pages):
    """Trace the open inputs of the actual final exercise, through all branches."""
    live = active(lesson, pages)
    connected = set()
    if lesson.final in live:
        connected.add(lesson.final)
        for k in sorted(live, reverse=True):
            if k in connected:
                connected.update(set(lesson.parents[k]) & live)
    return connected


def update(pages, row):
    """Retire a misleading template when a new mistake changes the help needed.
    Do not expire a valid question just because a clock advanced or a value repeated.
    A later success can still be discussed alongside an earlier mistake.
    """
    for e in row:
        old = pages.get(e.step)
        if old and e.kind not in ("reuse", "guided", "justify") and old.kind != e.kind:
            del pages[e.step]


SETUP_REQUIRED = frozenset(("formulate", "rebuild", "justify", "inspect", "guided"))


def work_text(e):
    if e.calc.tree is None:
        return e.calc.line
    return render(e.calc.tree) + " = " + str(e.calc.stated)


def note(lesson, card, archive):
    if card.kind == "formulate":
        return "Write the next calculation from the worked input and justify its value."
    if card.kind == "apply":
        return "Use your preceding result as an input in this new question."
    e = archive[card.source]
    if e.kind == "justify":
        return "Explain where your stated amount comes from. Write the setup and calculate it."
    if e.kind == "inspect":
        return "Identify the quantity in your statement. Set it up from the given inputs and check the result."
    if e.kind == "guided":
        return "The preceding question mentioned this number. Reconstruct the calculation before applying it."
    if e.kind == "carry":
        return (
            "Keep your method. Replace the earlier result before you calculate again."
        )
    if e.kind == "recompute":
        return "Keep the calculation you set up. Check the arithmetic."
    if e.kind == "rebuild":
        return "Compare how the two calculations use the same quantities. Rebuild the relationship."
    return "Reuse the method in your submission and explain the result."


def propagate(lesson, trees, solved, step, value):
    affected = {step}
    amounts = {**solved, step: value}
    for k in sorted(trees):
        if k > step and affected.intersection(lesson.parents[k]):
            affected.add(k)
            amounts[k] = evaluate(trees[k], amounts)
    return affected, amounts


class LessonRoom:
    """Instructor interface. The initial draft and reference are shared. No
    future work is visible, and each reply permits one teaching decision."""

    def __init__(self, record, lesson, *, reader=stream):
        if not record.turns or not lesson.linked:
            raise ValueError("Need a dialogue and a connected final calculation")
        self._record = record
        self.lesson = lesson
        self.steps = ancestors(lesson)
        self._stream = reader(record, lesson)
        self.pages = {}
        self._archive = {e.at: e for e in next(self._stream)}
        self.time = 0
        self.pending = False
        self.log = []
        self.completed = set()
        self.dialogue = []

    def receive(self):
        if self.pending:
            raise RuntimeError("A teaching decision is pending")
        if self.time == len(self._record.turns):
            return None
        row = next(self._stream)
        self.time += 1
        self.pending = True
        self._archive.update((e.at, e) for e in row)
        update(self.pages, row)
        return {
            "t": self.time,
            "submission": self._record.turns[self.time - 1][1],
            "remaining": len(self._record.turns) - self.time,
            "pages": dict(self.pages),
        }

    def teach(self, card):
        if not self.pending:
            raise RuntimeError("No new work")
        self.pending = False
        if card is None:
            self.log.append(("wait", None))
            return
        from .revision_pair import Pair, comparison, relation, signature

        if isinstance(card, Pair):
            x = self._archive.get(card.earlier.source)
            y = self._archive.get(card.later.source)
            if (
                not x
                or not y
                or x.step not in self.steps
                or y.step not in self.steps
                or x.at >= y.at
                or y.at[0] != self.time
                or Card.from_work(x) != card.earlier
                or Card.from_work(y) != card.later
            ):
                self.log.append(("invalid", None))
                return "The submitted work does not support this pair."
            kind = relation(self.lesson, x, y)
            if not kind:
                self.log.append(("invalid", None))
                return "No supported calculation link."
            key = (signature(x), signature(y))
            if key in self.completed:
                self.log.append(("repeat", None))
                return "This comparison has already been assigned."
            self.completed.add(key)
            self.pages[x.step] = card.earlier
            self.pages[y.step] = card.later
            activity = comparison(kind, x, y, self.lesson)
            self.dialogue.append((x.at, y.at, activity))
            self.log.append((kind, y.step))
            return activity
        if card.step not in self.steps:
            raise ValueError("Not part of this solution")
        k = card.step
        if card.kind == "apply":
            ok = (
                card.parent in self.lesson.parents[k]
                and card.parent in active(self.lesson, self.pages)
                and card.source is None
            )
        elif card.kind == "show":
            self.pages.pop(k, None)
            self.log.append(("show", k))
            return f"Use the supplied value {self.lesson.nodes[k].stated}."
        else:
            ev = self._archive.get(card.source)
            ok = (
                ev is not None
                and ev.step == k
                and ev.kind == card.kind
                and card.parent is None
            )
        if not ok:
            self.log.append(("invalid", k))
            return "This example does not support the requested prompt."
        self.pages[k] = card
        self.log.append((card.kind, k))
        return note(self.lesson, card, self._archive)

    def worksheet(self, *, inputs=None):
        return Assignment(self.lesson, self.pages, self._archive, inputs=inputs)

    def _changes_answer(self, k):
        """Check whether reusing this stated amount changes the final exercise.
        Only live computations can transmit it. Keep worked answers constant."""
        value = self._archive[self.pages[k].source].calc.stated
        baseline = {j: node.stated for j, node in enumerate(self.lesson.nodes)}
        if value == baseline[k]:
            return False
        trees = {j: self.lesson.nodes[j].tree for j in active(self.lesson, self.pages)}
        try:
            _, changed = propagate(self.lesson, trees, baseline, k, value)
        except ZeroDivisionError:
            return False
        return changed[self.lesson.final] != baseline[self.lesson.final]

    def score(self):
        if self.pending or self.time != len(self._record.turns):
            raise RuntimeError("Lesson unfinished")
        live = active(self.lesson, self.pages)
        connected = links(self.lesson, self.pages)
        roots = {
            k
            for k in connected
            if k != self.lesson.final and self.pages[k].source is not None
        }
        errors = {k for k in roots if self.pages[k].kind != "reuse"}
        return {
            "paired": len(self.dialogue),
            "has_pair": int(bool(self.dialogue)),
            "later_pair": int(any(0 < a[0] < b[0] for a, b, _ in self.dialogue)),
            "paired_issue": sum(
                activity["kind"] != "connect" for _, _, activity in self.dialogue
            ),
            "open_steps": len(live),
            "chain": int(bool(roots)),
            "repair_chain": int(bool(errors)),
            "changed_final": int(any(self._changes_answer(k) for k in errors)),
            "reaches_final": len(connected),
            "applications": sum(self.pages[k].kind == "apply" for k in live),
            "repaired": sum(
                self.pages[k].kind in ("carry", "rebuild", "recompute") for k in live
            ),
            "invalid": sum(name == "invalid" for name, _ in self.log),
        }


class Assignment:
    """Execute one calculation at a time. The evaluator retains answer keys.
    A printed parent is a constant, a live parent must actually be solved first."""

    def __init__(self, lesson, pages, archive, *, inputs=None):
        self.hypothesis = None
        self.comparisons = {}
        self._lesson = lesson
        self._pages = dict(pages)
        self._archive = dict(archive)
        live = active(lesson, pages)
        self._live = live
        self._trees = {k: lesson.nodes[k].tree for k in live}
        # Only a new given can be edited. Links are never replaced by the
        # reference answer when a revised step is still being worked on.
        bindings = {}
        for (k, ordinal), value in (inputs or {}).items():
            if k not in live:
                raise ValueError("Only active exercises can be changed")
            constants = list(
                dict.fromkeys(
                    x for x in leaves(self._trees[k]) if not isinstance(x, Slot)
                )
            )
            if not 0 <= ordinal < len(constants):
                raise ValueError("Unknown local given")
            bindings.setdefault(k, {})[constants[ordinal]] = Fraction(value)
        for k, changes in bindings.items():
            self._trees[k] = replace(self._trees[k], changes)
        self.answers = {
            k: node.stated for k, node in enumerate(lesson.nodes) if k not in live
        }

    def revisit(self, step):
        """After solving the exercise, trace the old submitted amount through
        just the affected questions. Keep the corrected worksheet unchanged."""
        if self.questions():
            raise ValueError("Complete the original worksheet first")
        if step == self._lesson.final or step not in links(self._lesson, self._pages):
            raise ValueError("The step must feed the final exercise")
        card = self._pages[step]
        example = self._archive.get(card.source)
        if not example or example.calc.stated == self.answers[step]:
            raise ValueError("No different earlier answer to trace")
        try:
            affected, amounts = propagate(
                self._lesson, self._trees, self.answers, step, example.calc.stated
            )
        except ZeroDivisionError as exc:
            raise ValueError("The earlier amount would divide by zero") from exc
        branch = Assignment(self._lesson, self._pages, self._archive)
        branch._trees = dict(self._trees)
        branch.answers = {
            k: v for k, v in amounts.items() if k not in affected or k == step
        }
        branch.hypothesis = (step, example.calc.stated)
        return branch

    def questions(self):
        result = {}
        for k in sorted(self._live - self.answers.keys()):
            if not all(x in self.answers for x in self._lesson.parents[k]):
                continue
            card = self._pages[k]
            e = self._archive.get(card.source)
            row = self._lesson.nodes[k]
            tree = replace(
                self._trees[k], {Slot(j): v for j, v in self.answers.items()}
            )
            result[k] = {
                "question": note(self._lesson, card, self._archive)
                if self.hypothesis is None
                else f"Suppose step {self.hypothesis[0] + 1} still gave {self.hypothesis[1]}. What would follow using the corrected method?",
                "kind": card.kind,
                "original_context": row.line.split("=")[0].strip()
                if card.kind not in SETUP_REQUIRED and self.hypothesis is None
                else None,
                "student_work": work_text(e) if e else None,
                "earlier": tuple(work_text(self._archive[src]) for _, src in e.carried)
                if e
                else (),
                "inputs": tuple(map(str, leaves(tree))),
                "from_steps": tuple(
                    p for p in self._lesson.parents[k] if p in self._live
                ),
                "expression": None if card.kind in SETUP_REQUIRED else render(tree),
            }
            if k in self.comparisons:
                result[k]["comparisons"] = tuple(self.comparisons[k])
        return result

    def answer(self, step, value, *, setup=None):
        if step not in self.questions():
            raise ValueError("Complete the open input first")
        tree = replace(self._trees[step], {Slot(j): v for j, v in self.answers.items()})
        if self._pages[step].kind in SETUP_REQUIRED:
            from .calculations import clean, expression

            if not setup:
                return False
            try:
                guess = expression(clean(setup))
            except (ValueError, ZeroDivisionError):
                return False
            # A nonterminating earlier result is displayed as a fraction.
            # Its printed numerator and denominator parse as a division.
            if canonical(expression(render(tree))) != canonical(guess):
                return False
        target = evaluate(tree)
        try:
            submitted = Fraction(value)
        except (ValueError, ZeroDivisionError, TypeError):
            return False
        if submitted != target:
            return False
        self.answers[step] = target
        return True
