"""A teacher selects an unanswered quantity before opening an archived reply."""

from .board_language import redact
from .calculations import Slot
from .quantity_return import denied, words
from .response_sheet import Notebook, submissions
from .workshop_actor import choice
from .workshop_public import calculations


def label(plan, k):
    return redact(plan.nodes[k].line)


def describe(book, page):
    def pattern(term):
        if isinstance(term, Slot):
            return "your " + label(book.plan, term.index)
        if not isinstance(term, tuple):
            return "given"
        op, left, right = term
        return f"({pattern(left)} {op} {pattern(right)})"

    return {
        **({"shorten_open_question_from_visit": page.revises} if page.revises else {}),
        "relationship": pattern(page.formula),
        "question": label(book.plan, page.target),
        "using": [
            {
                "quantity": label(book.plan, s.step),
                "turn": s.turn,
                "work": redact(s.line),
                "basis": s.basis,
                "from_question": book.answers.get(s.step, (None, None))[0]
                if book.answers.get(s.step, (None, None))[1] == s
                else None,
            }
            for s in page.inputs
        ],
        "review_error": redact(page.correction.line) if page.correction else None,
        "final": page.target == book.plan.final,
    }


class Pupil:
    """Reveal the transcript one exchange at a time. Do not expose its length."""

    def __init__(self, view, plan, case):
        self.book = Notebook(plan)
        self.problem = view["problem"]
        self.draft = view["draft"]
        self.turns = [
            row["history"][-1]
            for batch in view["rounds"]
            for row in batch
            if row["case"] == case
        ]
        self.reader = submissions(plan, self.problem, self.turns)
        self.history = []
        self.actions = []
        self.working = False

    @property
    def finished(self):
        return self.book.turn == len(self.turns)

    @property
    def cue(self):
        return self.turns[self.book.turn][0]

    def observe(self):
        b = self.book
        return {
            "problem": redact(self.problem),
            "draft": redact(self.draft),
            "history": list(self.history),
            "working": self.working,
            "open_questions": [label(b.plan, k) for k in b.pending],
            "next_prompt": redact(self.cue),
        }

    def visit(self, page):
        b = self.book
        posed = describe(b, page) if page else None
        if page is not None:
            b.post(page)
        q, a = self.turns[b.turn]
        changes = next(self.reader)
        b.release(changes)
        # Stop for actual work, a retraction or a request for help, even if
        # that contribution is unrelated to the question the teacher expected.
        reply = bool(
            changes[0] or changes[1] or calculations(a) or denied(a) or "?" in a
        )
        self.working = bool(b.pending) and not (self.finished or reply)
        self.actions.append(page)
        entry = {
            "posed": posed,
            "dialogue": [redact(q), redact(a)],
            "observations": [
                [label(b.plan, k), s.outcome] for k, s in changes[1].items()
            ],
            "withdrawn": [label(b.plan, k) for k in sorted(changes[0])],
        }
        self.history.append(entry)
        return entry


def ranking(pupils, mode, option):
    j, page = option
    if j is None:
        return (True, len(pupils) + 1)
    pupil = pupils[j]
    k = page.target if page else -1
    age = pupil.book.turn
    if mode == "order":
        return (not page, j, k)
    if not page:
        return (True, age, j, k)
    final = k == pupil.book.plan.final
    if mode == "final":
        return (not page, not final, age, j, k)
    if mode not in ("respond", "latest"):
        raise ValueError(mode)
    cue = words(redact(pupil.cue))
    content = words(label(pupil.book.plan, k)) if page else set()
    overlap = len(cue & content)
    return (
        not page,
        -overlap,
        not (page and page.correction),
        not (page and page.inputs),
        age,
        j,
        k,
    )


def teach(pupils, horizon, mode, api=None, *, handoff=True, parallel=True, revise=True):
    log = []
    for period in range(horizon):
        queue = []
        options = []
        decisions = []
        for j, pupil in enumerate(pupils):
            if pupil.finished:
                continue
            queue.append(
                {"learner": j, **pupil.observe(), "working": parallel and pupil.working}
            )
            pages = pupil.book.menu(
                handoff=handoff, recent=mode == "latest", revise=revise
            )
            for page in pages + ([] if parallel and pupil.working else [None]):
                options.append(
                    {
                        "id": len(options),
                        "learner": j,
                        "worksheet": describe(pupil.book, page) if page else "listen",
                    }
                )
                decisions.append((j, page))
        if not queue:
            break
        waiting = [
            j for j, p in enumerate(pupils) if parallel and not p.finished and p.working
        ]
        if waiting:
            options.append({"id": len(options), "await_returns": waiting})
            decisions.append((None, None))
        key = None
        revisions = sum(bool(x and x.revises) for _, x in decisions)
        if len(decisions) == 1:
            idx = 0
        elif mode == "flash":
            msg = {"periods_left": horizon - period, "queue": queue, "actions": options}
            if revisions:
                msg["guidance"] = (
                    "New learner work can simplify an earlier unanswered question. You may return to it, use the learner's intermediate result and ask for the remaining calculation, or choose another activity. Simplifying a question keeps the same goal."
                )
            [(key, data)] = api.query("response_sheet", [msg])
            idx = choice(data, range(len(options)))
        else:
            idx = min(
                range(len(options)),
                key=lambda i, ds=decisions: ranking(pupils, mode, ds[i]),
            )
        event = {"period": period + 1, "key": key, "selected": idx, "learner": None}
        event["revision_options"] = revisions
        log.append(event)
        j, page = decisions[idx] if idx is not None else (None, None)
        event["returns"] = []
        if j is not None:
            event.update(
                learner=j,
                visit=pupils[j].book.turn + 1,
                sheet=page.export(pupils[j].book.plan) if page else None,
            )
        active = set(waiting)
        if j is not None:
            active.add(j)
        for member in sorted(active):
            pupil = pupils[member]
            entry = pupil.visit(page if member == j else None)
            event["returns"].append(
                {"learner": member, "visit": pupil.book.turn, "public": entry}
            )
    return log
