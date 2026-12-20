"""One tutor, independent MathDial cases, and a shared worked solution."""

from dataclasses import dataclass, replace

from .active_questions import INSTRUCTIONS, FollowUp, Worksheet, revise, worked_line
from .linked_practice import Assignment, Card, ancestors, work_text
from .quantity_return import Evidence, read, terms


@dataclass(frozen=True)
class Coach:
    cases: tuple[int, ...]
    step: int
    parent: int
    # With no claim the prompt asks for an application of a worked input.
    source: FollowUp | None = None


@dataclass(frozen=True)
class Explain:
    step: int
    case: int | None = None  # None presents the calculation to everyone still present.
    source: FollowUp | None = None


@dataclass(frozen=True)
class Exercise:
    action: Coach
    issued: int
    earlier: Evidence | None
    contrast: Evidence | None
    previous: bool
    personal: bool
    attached: int | None = None

    def alternate(self, topic):
        return Worksheet(
            topic.question,
            (),
            "",
            self.action.step,
            topic.lesson,
            self.earlier,
            self.contrast,
        ).alternate()


@dataclass(frozen=True)
class Return:
    time: int
    route: str


class Journal:
    """Reconstruct the case from visible text. Each speaker has a separate ledger."""

    def __init__(self, lesson, problem, draft, mode="history"):
        self.lesson = lesson
        self.problem = problem
        self.mode = mode
        self._segmenter = {}
        self.all = {}
        self.claims = {}
        self._append(0, "", draft)
        self.start = dict(self.all), dict(self.claims)

    def _append(self, t, prompt, reply):
        numeric = self.mode == "numbers"
        allowed = None
        if numeric:
            # As in ReturnTutor, give the numerical control the recognized
            # span locations. Keep their quantity, operation and status hidden.
            allowed = {
                e.at
                for e in read(
                    self.lesson, self.problem, t, prompt, reply, self._segmenter
                )
            }
        row = tuple(
            read(
                self.lesson,
                self.problem,
                t,
                prompt,
                reply,
                self.all,
                numeric=numeric,
                allowed=allowed,
            )
        )
        revise(self.claims, self.lesson, reply, row, numeric=numeric)

    def update(self, t, prompt, reply):
        if self.mode == "current":
            self.all, self.claims = map(dict, self.start)
        self._append(t, prompt, reply)

    def contrast(self, e):
        target = self.lesson.nodes[e.step].stated
        return next(
            (
                x
                for x in reversed(self.all.values())
                if x.step == e.step and x.at[0] <= e.at[0] and x.calc.stated != target
            ),
            None,
        )

    def resolve(self, source):
        e = self.claims.get(source.parent)
        if not e or FollowUp.for_entry(e, source.contrast) != source:
            return None, None
        old = self.contrast(e)
        if old and old != e and str(old.calc.stated) != source.contrast:
            old = None
        return e, old

    def follow(self, p):
        e = self.claims[p]
        old = self.contrast(e)
        return FollowUp.for_entry(e, str(old.calc.stated) if old else None)


def prerequisites(lesson, p, k):
    """Values needed to reconstruct p and then calculate k."""
    return (set(lesson.parents[k]) - {p}) | set(lesson.parents[p])


class TutorialClass:
    """Student turns arrive in order. After each batch, teach once before departures."""

    def __init__(self, topic):
        if not topic.cases or not topic.targets:
            raise ValueError("No eligible topic")
        self._topic = topic
        self.lesson = topic.lesson
        self.steps = ancestors(self.lesson)
        self.time = 0
        self.ends = tuple(len(c.steps) for c in topic.cases)
        self._records = [
            Journal(self.lesson, topic.question, topic.draft) for _ in self.ends
        ]
        self.methods = [set(c.initial) for c in topic.cases]
        self.shown = [set(c.initial) for c in topic.cases]
        self.assigned = {}
        self.returned = {}
        self.actions = []
        self.pending_turn = False
        self.log = []

    def _mark(self, i, k, route, source=None):
        key = i, k
        if key in self.assigned and key not in self.returned:
            task = self.assigned[key]
            # A returned example can address a new attempt made since assignment.
            # Keep the original issue time and the actual time of the diagnosis.
            if source and task.action.parent == source.parent:
                e, old = self._records[i].resolve(source)
                if (
                    e
                    and e.at[0] > 0
                    and (
                        not task.personal
                        or (e.at[0] > task.issued and source.instruction == "correct")
                    )
                    and set(self.lesson.parents[e.step]) <= self.methods[i]
                ):
                    self.assigned[key] = replace(
                        task, earlier=e, contrast=old, personal=True, attached=self.time
                    )
            self.returned[key] = Return(self.time, route)
            return True
        return False

    def receive(self):
        if self.pending_turn:
            raise RuntimeError("A teaching decision is due")
        if self.time == max(self.ends):
            return None
        self.pending_turn = True
        self.time += 1
        t = self.time
        offers = {}
        for i, c in enumerate(self._topic.cases):
            if t > self.ends[i]:
                continue
            prompt, reply = c.record.turns[t - 1]
            self._records[i].update(t, prompt, reply)
            item = c.steps[t - 1]
            # Only a later matching derivation without a disclosed answer in
            # its teacher prompt can check a pending application automatically.
            for k in item.derived:
                self._mark(i, k, "recorded")
            self.methods[i].update(item.worked)
            self.shown[i].update(item.exposed)
            offers[i] = {
                "prompt": prompt,
                "reply": reply,
                "left": self.ends[i] - t + 1,
                "methods": tuple(sorted(self.methods[i])),
                "shown": tuple(sorted(self.shown[i])),
                "issued": {
                    k: self.assigned[i, k].issued
                    for k in self.steps
                    if (i, k) in self.assigned and (i, k) not in self.returned
                },
                "pending_inputs": {
                    k: self.assigned[i, k].action.parent
                    for k in self.steps
                    if (i, k) in self.assigned and (i, k) not in self.returned
                },
                "personal": tuple(
                    k
                    for k in self.steps
                    if (i, k) in self.assigned and self.assigned[i, k].personal
                ),
                "waiting": tuple(
                    k
                    for k in self.steps
                    if (i, k) in self.assigned and (i, k) not in self.returned
                ),
                "returned": tuple(k for k in self.steps if (i, k) in self.returned),
            }
        return {
            "round": t,
            "question": self._topic.question,
            "draft": self._topic.draft,
            "solution": self._topic.solution,
            "cases": offers,
        }

    def _coach(self, i, a):
        p, k = a.parent, a.step
        key = i, k
        if k not in self.steps or p not in self.lesson.parents[k]:
            raise ValueError("No such input dependency")
        if key in self.assigned or k in self.shown[i]:
            return "already shown or assigned"
        if (i, p) in self.assigned and (i, p) not in self.returned:
            return "input awaits feedback"
        earlier = other = None
        previous = (i, p) in self.returned
        if a.source is not None and p == a.source.parent:
            earlier, other = self._records[i].resolve(a.source)
        needed = set(self.lesson.parents[k]) - {p}
        if earlier:
            needed.update(self.lesson.parents[p])
        elif p not in self.methods[i]:
            return "missing source"
        if not needed <= self.methods[i]:
            return "missing input"
        personal = bool(earlier and earlier.at[0]) or (
            previous and self.assigned[i, p].personal
        )
        self.assigned[key] = Exercise(a, self.time, earlier, other, previous, personal)
        return "assigned" if earlier or a.source is None else "general"

    def teach(self, action):
        if not self.pending_turn:
            raise RuntimeError("Read the current submissions first")
        if action is not None and not isinstance(action, (Coach, Explain)):
            raise ValueError("Invalid teaching action")
        recipients = ()
        closed = []
        result = "wait"
        attempts = {}
        if action is not None:
            if action.step not in self.steps:
                raise ValueError("Unknown target")
            present = {i for i, end in enumerate(self.ends) if end >= self.time}
            if isinstance(action, Coach):
                recipients = action.cases
                if (
                    not recipients
                    or len(set(recipients)) != len(recipients)
                    or not set(recipients) <= present
                ):
                    raise ValueError("Choose distinct attending cases")
                if action.parent not in self.lesson.parents[action.step]:
                    raise ValueError("No such dependency")
                attempts = {i: self._coach(i, action) for i in recipients}
                result = "coaching"
            else:
                i, k = action.case, action.step
                if i is not None and i not in present:
                    raise ValueError("Case is absent")
                recipients = (i,) if i is not None else tuple(sorted(present))
                result = "public" if i is None else "private"
                for j in recipients:
                    # A worked line displays both its result and the operands.
                    self.shown[j].update((k, *self.lesson.parents[k]))
                    self.methods[j].add(k)
                    if self._mark(j, k, result, action.source):
                        closed.append(j)
        receipt = {
            "example": " = ".join(worked_line(self.lesson, action.step))
            if isinstance(action, Explain)
            else None,
            "attempts": attempts,
            "result": result,
            "recipients": recipients,
            "closed": tuple(closed),
        }
        self.actions.append(action)
        self.log.append(receipt)
        self.pending_turn = False
        return receipt

    def workbook(self, i):
        """A returned step can supply an input to a later step, with no duplicated blanks."""
        return Practice(
            self._topic, {k: self.assigned[j, k] for j, k in self.returned if j == i}
        )

    def score(self):
        if self.pending_turn or self.time != max(self.ends):
            raise RuntimeError("Unfinished class")
        finished = [self.assigned[key] for key in self.returned]
        final = self.lesson.final
        revised = set()
        for i, k in sorted(self.returned):
            f = self.assigned[i, k]
            e = f.earlier
            draft = self._records[i].start[1].get(f.action.parent)
            if (f.previous and (i, f.action.parent) in revised) or (
                e
                and e.at[0]
                and (
                    draft is None
                    or FollowUp.for_entry(e) != FollowUp.for_entry(draft)
                    or e.calc.tree != draft.calc.tree
                )
            ):
                revised.add((i, k))
        return {
            "revised_final": sum(k == final for _, k in revised),
            "final": sum(k == final for _, k in self.returned),
            "personal_final": sum(
                f.personal and f.action.step == final for f in finished
            ),
            "personal": sum(f.personal for f in finished),
            "group_prompts": sum(len(x["attempts"]) > 1 for x in self.log),
            "served": len({i for i, k in self.returned}),
            "returned": len(finished),
            "assigned": len(self.assigned),
            "expired": len(self.assigned) - len(finished),
            "continued": sum(f.previous for f in finished),
            "continued_final": sum(
                f.previous and f.action.step == final for f in finished
            ),
            "revised_while_open": sum(
                f.attached is not None and f.earlier.at[0] > f.issued for f in finished
            ),
            "on_return": sum(f.attached is not None for f in finished),
            "draft": sum(
                f.earlier is not None and not f.earlier.at[0] for f in finished
            ),
            "post_draft": sum(bool(f.earlier and f.earlier.at[0]) for f in finished),
            "prior_round": sum(
                bool(f.earlier and 0 < f.earlier.at[0] < (f.attached or f.issued))
                for f in finished
            ),
            "intervening": sum(
                bool(f.earlier and 0 < f.earlier.at[0] < (f.attached or f.issued) - 1)
                for f in finished
            ),
            "contrast": sum(f.alternate(self._topic) is not None for f in finished),
            **{
                r: sum(x.route == r for x in self.returned.values())
                for r in ("recorded", "private", "public")
            },
            "shared": sum(len(x["closed"]) > 1 for x in self.log),
            "broadcasts": sum(x["result"] == "public" for x in self.log),
            "invalid": sum(
                status not in {"assigned", "general"}
                for x in self.log
                for status in x["attempts"].values()
            ),
        }


class Practice:
    """One copy of each unknown. Carry a learner's answers through the real arithmetic DAG."""

    def __init__(self, topic, finished):
        self._topic = topic
        self.exercises = finished
        self.origins = {}
        self.examples = {}
        for f in finished.values():
            if f.earlier:
                self.origins.setdefault(f.action.parent, []).append(f.earlier)
            elif not f.previous:
                self.examples[f.action.step] = f.action.parent
        self.steps = tuple(sorted(self.origins.keys() | finished.keys()))
        pages = {k: Card(k, "formulate") for k in self.steps}
        self._book = Assignment(topic.lesson, pages, {})

    def questions(self):
        open_pages = {}
        for k, q in self._book.questions().items():
            evidence = []
            for e in self.origins.get(k, ()):
                cue = {
                    "claim": work_text(e) if e.kind != "reuse" else str(e.calc.stated),
                    "instruction": INSTRUCTIONS[FollowUp.for_entry(e).instruction],
                }
                if cue not in evidence:
                    evidence.append(cue)

            open_pages[k] = {
                "example": " = ".join(worked_line(self._topic.lesson, self.examples[k]))
                if k in self.examples and self.examples[k] not in self.steps
                else None,
                "problem": self._topic.question,
                "quantity_terms": sorted(terms(self._topic.lesson)[k]),
                "inputs": q["inputs"],
                "earlier": evidence,
                "your_results": {
                    j: str(self._book.answers[j]) for j in q["from_steps"]
                },
                "instruction": "Write the setup and result. Reuse your preceding results where indicated.",
            }
        return open_pages

    def answer(self, k, setup, value):
        return self._book.answer(k, value, setup=setup)

    def revisit(self, k):
        if self.questions():
            raise ValueError("Complete the application first")
        return self.exercises[k].alternate(self._topic)
