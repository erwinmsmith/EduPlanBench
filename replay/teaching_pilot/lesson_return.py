"""Turn a prior claim and a new application into one executable follow-up."""

from dataclasses import dataclass
from fractions import Fraction

from .automatic_tutor import build_plan, routes
from .calculations import render
from .linked_practice import Card, LessonRoom, active, ancestors, links, work_text
from .quantity_return import exchanges, read, withdrawals


@dataclass(frozen=True)
class Work:
    step: int
    amount: Fraction
    kind: str

    @classmethod
    def of(cls, e):
        return cls(e.step, e.calc.stated, e.kind)


@dataclass(frozen=True)
class Review:
    original: Work
    now: Work
    response: str


PROMPT = {
    "carry": "Your later calculation uses the earlier amount. Rebuild the first step and try the same operation with its corrected value.",
    "change": "You changed the amount used in the later work. Which input belongs in that calculation? Explain the change and use it.",
    "justify": "You used this amount later. Show where it comes from and check its use in the next step.",
    "transfer": "Reconstruct the earlier method. Use its result as an input in your later calculation.",
    "correction": "Compare your two answers. Reconstruct the step and work out which value to use next.",
    "regression": "The latest value disagrees with your earlier solution. Rebuild the calculation and decide which value is supported.",
    "explain": "Compare the stated result to the subsequent calculation. Supply the missing reasoning.",
}


def relation(lesson, x, y):
    """Two distinct submissions, with a changed answer, missing justification or actual use."""
    if x.at[0] >= y.at[0]:
        return None
    target = lesson.nodes[x.step].stated
    if x.step == y.step:
        if x.calc.stated != y.calc.stated:
            if y.calc.stated == target:
                return "correction"
            if x.calc.stated == target:
                return "regression"
        if x.kind in ("justify", "guided") and y.kind == "reuse":
            return "explain"
        return None
    if x.step not in lesson.parents[y.step] or y.basis != "math":
        return None
    carried = dict(y.carried)
    if x.step in carried:
        return "carry" if carried[x.step] == x.at else None
    if x.calc.stated != target:
        return "change"
    if x.kind in ("justify", "guided"):
        return "justify"
    return "transfer"


def proposals(lesson, archive, t):
    """The actor specifies the claims and response, never a hidden span identifier."""
    for y in reversed(tuple(archive.values())):
        if y.at[0] != t:
            continue
        for x in reversed(tuple(archive.values())):
            if x.at[0] >= t:
                continue
            response = relation(lesson, x, y)
            if response:
                yield Review(Work.of(x), Work.of(y), response), x, y


def root_of(x, y, kind):
    return y if kind == "regression" else x


class ReturnRoom(LessonRoom):
    """The learner turns are fixed. The teacher changes the practice material."""

    def __init__(self, record, lesson):
        super().__init__(record, lesson, reader=exchanges)
        self.reviews = []
        self.solved = {}
        self.filled = set()
        self.reopened = set()
        self.completed_path = False
        self.correction = False
        self.retractions = set()

    def _withdraw(self, roots):
        """Invalidate just the dependent questions of a retracted result."""
        affected = set(roots)
        for k in sorted(self.solved):
            if affected.intersection(self.lesson.parents[k]):
                affected.add(k)
        for k in affected:
            if self.solved.pop(k, None) is not None:
                self.reopened.add(k)

    def continuation(self):
        """Resume at the next unanswered exercise, preserving earlier submitted work."""
        book = self.worksheet()
        for k in sorted(self.solved):
            e = self.solved[k]
            if k not in book.questions() or not book.answer(
                k, e.calc.stated, setup=render(e.calc.tree)
            ):
                raise ValueError("Invalid retained submission")
        return book

    def _receive_work(self):
        live = active(self.lesson, self.pages)
        self._withdraw(self.solved.keys() - live)
        for event in self._archive.values():
            if event.at[0] != self.time:
                continue
            k = event.step
            if event.calc.stated != self.lesson.nodes[k].stated:
                self._withdraw({k})
                continue
            if event.kind != "reuse" or k not in live or k in self.solved:
                continue
            book = self.continuation()
            if k not in book.questions():
                continue
            if not book.answer(k, event.calc.stated, setup=render(event.calc.tree)):
                continue
            self.solved[k] = event
            self.filled.add(k)
            card = self.pages[k]
            if card.source is not None:
                prior = self._archive[card.source]
                if prior.calc.stated != event.calc.stated:
                    self.correction = True
            if any(
                parent in self.solved and self.solved[parent].at[0] < self.time
                for parent in self.lesson.parents[k]
            ):
                self.completed_path = True

    def receive(self):
        view = super().receive()
        if view is not None:
            prior = [e for e in self._archive.values() if e.at[0] < self.time]
            rejected = tuple(withdrawals(self.lesson, view["submission"], prior))
            for k, value in rejected:
                if k in self.solved and self.solved[k].calc.stated == value:
                    self._withdraw({k})
                self.retractions.add((k, value))
            self._receive_work()
            view["answered"] = tuple(sorted(self.solved))
            view["question_before_reply"] = self._record.turns[self.time - 1][0]
            view["comparisons"] = tuple(self.live_reviews())
        return view

    def live_reviews(self):
        for act, x, y in self.reviews:
            a, b = self._archive[x], self._archive[y]
            origin = root_of(a, b, act.response)
            if self.pages.get(origin.step) != Card.from_work(origin):
                continue
            if a.step != b.step and self.pages.get(b.step) != Card.from_work(b):
                continue
            yield (x, y)

    def teach(self, action):
        before = active(self.lesson, self.pages)
        result = self._teach(action)
        live = active(self.lesson, self.pages)
        # Adding a formerly provided input reopens only its descendants.
        changed = before ^ live
        self._withdraw((self.solved.keys() - live) | changed)
        return result

    def _teach(self, action):
        if not isinstance(action, Review):
            if action is not None and not isinstance(action, Card):
                raise ValueError("Choose a review, a single exercise or wait")
            return super().teach(action)
        if not self.pending:
            raise RuntimeError("No new work")
        self.pending = False
        for act, x, y in proposals(self.lesson, self._archive, self.time):
            if action != act or x.step not in self.steps or y.step not in self.steps:
                continue
            if act in self.completed:
                self.log.append(("repeat", None))
                return "Already discussed"
            self.completed.add(act)
            self.reviews.append((act, x.at, y.at))
            root = root_of(x, y, act.response)
            self.pages[root.step] = Card.from_work(root)
            if x.step != y.step:
                self.pages[y.step] = Card.from_work(y)
            activity = {
                "kind": act.response,
                "question": PROMPT[act.response],
                "work": (work_text(x), work_text(y)),
            }
            self.log.append((act.response, y.step))
            self.dialogue.append((x.at, y.at, activity))
            return activity
        self.log.append(("invalid", None))
        return "The available submissions do not support this comparison."

    def worksheet(self, *, inputs=None):
        book = super().worksheet(inputs=inputs)
        active = set(self.live_reviews())
        for act, x, y in self.reviews:
            if (x, y) not in active:
                continue
            a, b = self._archive[x], self._archive[y]
            root = root_of(a, b, act.response)
            book.comparisons.setdefault(root.step, []).append(
                {
                    "question": PROMPT[act.response],
                    "work": (work_text(a), work_text(b)),
                    "relation": act.response,
                }
            )
        return book

    def score(self):
        base = super().score()
        connected = links(self.lesson, self.pages)
        actual = set(self.live_reviews())
        types = set()
        if self.retractions:
            types.add("retracted")
        if self.filled:
            types.add("answered")
        if self.reopened:
            types.add("reopened")
        if self.completed_path:
            types.add("submitted_path")
        if self.correction:
            types.add("submitted_fix")
        if connected.intersection(self.solved) - {self.lesson.final}:
            types.add("upstream_solved")
        for act, x, y in self.reviews:
            if (x, y) not in actual:
                continue
            a, b = self._archive[x], self._archive[y]
            root = root_of(a, b, act.response)
            if root.step not in connected or root.step == self.lesson.final:
                continue
            if a.step != b.step and b.step not in connected:
                continue
            types.add("return_path")
            if x[0] > 0:
                types.add("post_draft")
            if x[0] > 0 and x[0] + 1 < y[0]:
                types.add("intervening")
            if a.step != b.step:
                types.add("application")
                if act.response == "carry":
                    types.add("carried_use")
            if act.response in ("correction", "regression"):
                types.add("revision")
            if a.basis != "math" or b.basis != "math":
                types.add("nonstandard")
            if self._changes_answer(root.step):
                types.add("consequence")
                if a.basis == b.basis == "math":
                    types.add("explicit")
                if x[0] > 0:
                    types.add("later_consequence")
        return {
            "chain": base["chain"],
            "changed_final": base["changed_final"],
            "invalid": base["invalid"],
            **{k: int(k in types) for k in MARKS},
        }


MARKS = (
    "answered",
    "reopened",
    "submitted_path",
    "submitted_fix",
    "upstream_solved",
    "return_path",
    "post_draft",
    "intervening",
    "application",
    "carried_use",
    "revision",
    "nonstandard",
    "consequence",
    "explicit",
    "later_consequence",
    "retracted",
)


class ReturnTutor:
    def __init__(self, lesson, question, draft, mode):
        self.lesson = lesson
        self.question = question
        self.paths = routes(lesson)
        self.steps = set(ancestors(lesson))
        if mode not in ("history", "fixed", "numbers", "current"):
            raise ValueError(mode)
        self.mode = mode
        self._segmenter = {}
        self.history = {}
        self.completed = set()
        self.planned = None
        self.update(0, "", draft)
        self.draft = self.history.copy()

    def update(self, t, prompt, reply):
        # Provide numerical reasoning with the same extracted spans. Do not pass
        # it the corresponding quantities, teaching decisions or operation names.
        accepted = None
        if self.mode == "numbers":
            accepted = {
                e.at
                for e in read(
                    self.lesson, self.question, t, prompt, reply, self._segmenter
                )
            }
        for _ in read(
            self.lesson,
            self.question,
            t,
            prompt,
            reply,
            self.history,
            numeric=self.mode == "numbers",
            allowed=accepted,
        ):
            pass

    def choose(self, view):
        t = view["t"]
        if self.mode == "current":
            keep = {page.source for page in view["pages"].values()}
            for pair in view["comparisons"]:
                keep.update(pair)
            self.history = self.draft | {
                k: v for k, v in self.history.items() if k in keep
            }
        if self.mode == "fixed" and self.planned is not None:
            return self.planned.pop(0) if self.planned else None
        self.update(t, view["question_before_reply"], view["submission"])
        relevant = {k: e for k, e in self.history.items() if e.step in self.steps}
        if self.mode != "fixed":
            candidates = []
            for act, x, y in proposals(self.lesson, relevant, t):
                if act in self.completed or x.step == self.lesson.final:
                    continue
                root = root_of(x, y, act.response)
                wrong = root.calc.stated != self.lesson.nodes[root.step].stated
                open_page = view["pages"].get(root.step)
                if open_page and open_page.source in self.history and not wrong:
                    prior = self.history[open_page.source]
                    if prior.calc.stated != self.lesson.nodes[root.step].stated:
                        continue
                # Prioritize a carried error, then a correction, then application.
                rank = (
                    act.response == "carry",
                    wrong,
                    x.step != y.step,
                    y.step == self.lesson.final,
                    x.basis == "math",
                    y.at,
                    x.at,
                )
                candidates.append((rank, act))
            # A completed earlier question is a usable input. When the current
            # reply brings no conflict, advance a solved path before repeating it.
            if not any(rank[1] for rank, _ in candidates):
                next_steps = []
                for path in self.paths:
                    if path[0] not in view["answered"] or path[1] in view["pages"]:
                        continue
                    next_steps.append(path)
                if next_steps:
                    best = min(next_steps, key=lambda path: (len(path), path))
                    if not any(
                        act.now.step == best[1] and act.original.step == best[0]
                        for _, act in candidates
                    ):
                        return Card(best[1], "apply", parent=best[0])
            if candidates:
                chosen = max(candidates, key=lambda entry: entry[0])[1]
                self.completed.add(chosen)
                return chosen
        by_step = {}
        for e in relevant.values():
            original = by_step.get(e.step)
            if original is None or e.calc.stated != self.lesson.nodes[e.step].stated:
                by_step[e.step] = e
        plan = build_plan(
            self.lesson, self.paths, by_step, view["pages"], view["remaining"] + 1
        )
        if self.mode == "fixed":
            self.planned = plan[1:]
        return plan[0] if plan else None
