"""Plan over the work already received and replan after the next submission."""

from collections import defaultdict
from functools import cache
from typing import NamedTuple

from .linked_practice import ancestors
from .tutorial_class import Coach, Explain, Journal, prerequisites

STRATEGIES = (
    "history",
    "sequence",
    "script",
    "goal",
    "deadline",
    "ordered",
    "immediate",
    "private",
    "current",
    "numbers",
)


def bits(steps):
    return sum(1 << k for k in steps)


class Desk(NamedTuple):
    shown: int
    methods: int
    waiting: int
    returned: int
    personal: int

    def explain(self, k, display):
        hit = self.waiting & (1 << k)
        return Desk(
            self.shown | display,
            self.methods | (1 << k),
            self.waiting ^ hit,
            self.returned | hit,
            self.personal,
        )


class Calendar:
    """Freeze incoming evidence for a planning pass. The timetable is public."""

    def __init__(self, lesson, view, records, rejected=()):
        self.steps = ancestors(lesson)
        self.final = lesson.final
        self.targets = [k for k in self.steps if lesson.parents[k]]
        self.parents = lesson.parents
        self.display = {k: bits((k, *lesson.parents[k])) for k in self.steps}
        self.inputs = {
            (p, k): bits(prerequisites(lesson, p, k))
            for k in self.targets
            for p in lesson.parents[k]
        }
        self.ends = {i: x["left"] for i, x in view["cases"].items()}
        self.sources = {
            i: {
                p: records[i].follow(p)
                for p, e in records[i].claims.items()
                if (i, p, e.at) not in rejected
            }
            for i in self.ends
        }
        self.individual = {
            i: {
                p
                for p, e in records[i].claims.items()
                if e.at[0] and p in self.sources[i]
            }
            for i in self.ends
        }
        self.feedback = {}
        for i, row in view["cases"].items():
            for k, p in row["pending_inputs"].items():
                if (
                    p in self.individual[i]
                    and (
                        k not in row["personal"]
                        or (
                            self.sources[i][p].instruction == "correct"
                            and records[i].claims[p].at[0] > row["issued"][k]
                        )
                    )
                    and set(self.parents[p]) <= set(row["methods"])
                ):
                    self.feedback[i, k] = self.sources[i][p]
        self.start = tuple(
            (i, Desk(*(bits(x[key]) for key in Desk._fields)))
            for i, x in view["cases"].items()
        )

    def choices(self, board, t, private=False):
        opportunities = defaultdict(set)
        groups = defaultdict(list)
        for i, s in board:
            for k in self.steps:
                if s.waiting & (1 << k):
                    opportunities[k].add(i)
            if self.ends[i] - t < 2:
                continue
            for k in self.targets:
                if (s.shown | s.waiting) & (1 << k):
                    continue
                for p in self.parents[k]:
                    if s.waiting & (1 << p):
                        continue
                    source = self.sources[i].get(p)
                    branch = bits(set(self.parents[k]) - {p})
                    # Include the common worked-input question even when
                    # a different personal question is possible.
                    generic = branch | (1 << p)
                    missing_sets = {generic & ~s.methods}
                    if not generic & ~s.methods:
                        groups[k, p, None].append(i)
                    if source:
                        missing = self.inputs[p, k] & ~s.methods
                        if not missing:
                            groups[k, p, source].append(i)
                        missing_sets.add(missing)
                    for required in missing_sets:
                        if self.ends[i] - t >= 2 + required.bit_count():
                            for m in self.steps:
                                if required & (1 << m):
                                    opportunities[m].add(i)
        for (k, p, claim), people in groups.items():
            if private:
                for i in people:
                    yield Coach((i,), k, p, claim)
            else:
                yield Coach(tuple(people), k, p, claim)
        for k, people in opportunities.items():
            for i in sorted(people):
                yield Explain(k, i, self.feedback.get((i, k)))
            if not private and len(people) > 1:
                # A shared solution can illustrate one diagnosis. Each member's
                # private workbook retains only a supported match.
                examples = dict.fromkeys(
                    self.feedback[i, k]
                    for i in sorted(people)
                    if (i, k) in self.feedback
                )
                for source in examples or [None]:
                    yield Explain(k, None, source)

    def transition(self, board, t, action):
        new = []
        score = personal = 0
        k = action.step
        for i, s in board:
            if isinstance(action, Coach) and i in action.cases:
                linked = (
                    action.source is not None and action.parent in self.individual[i]
                ) or s.personal & (1 << action.parent)
                s = s._replace(
                    waiting=s.waiting | (1 << k),
                    personal=s.personal | (1 << k) if linked else s.personal,
                )
            elif isinstance(action, Explain) and action.case in (None, i):
                if (
                    action.source
                    and self.feedback.get((i, k)) == action.source
                    and s.waiting & (1 << k)
                ):
                    s = s._replace(personal=s.personal | (1 << k))
                score += int(bool(s.waiting & (1 << k)))
                personal += int(bool(s.waiting & s.personal & (1 << k)))
                s = s.explain(k, self.display[k])
            if self.ends[i] > t + 1:
                new.append((i, s))
        return tuple(new), (
            personal if k == self.final else 0,
            score if k == self.final else 0,
            personal,
            score,
        )

    def order(self, board, t, action):
        # Equal-valued plans keep independent attempts available. Attend to
        # a departing learner first, then open a question before revealing it.
        people = [
            i
            for i, s in board
            if (isinstance(action, Coach) and i in action.cases)
            or (
                isinstance(action, Explain)
                and action.case in (None, i)
                and s.waiting & (1 << action.step)
            )
        ]
        due = min(
            (self.ends[i] - t for i in people), default=max(self.ends.values()) + 1
        )
        return (
            due,
            isinstance(action, Explain),
            isinstance(action, Explain) and action.case is None,
            action.step != self.final,
            action.step,
        )

    def plan(self, private=False, fixed=False, script=False):
        @cache
        def solve(board, t):
            best = (0, 0, 0, 0)
            chosen = None
            seen = set()
            actions = list(self.choices(board, t, private))
            if fixed:
                # The reference fixes assignment priority. The tutor can
                # still choose recipients, wait to debrief or teach an input.
                first = min(
                    (x.step for x in actions if isinstance(x, Coach)), default=None
                )
                actions = [
                    x for x in actions if isinstance(x, Explain) or x.step == first
                ]
            for a in sorted(actions, key=lambda x: self.order(board, t, x)):
                state, gain = self.transition(board, t, a)
                if (state, gain) in seen:
                    continue
                seen.add((state, gain))
                later, _ = solve(state, t + 1)
                value = tuple(x + y for x, y in zip(gain, later, strict=True))
                if value > best:
                    best = value
                    chosen = a
            return best, chosen

        board = self.start
        schedule = []
        score, _ = solve(board, 0)
        for t in range(max(self.ends.values())):
            value, action = solve(board, t)
            if isinstance(action, Explain):
                # Allow another submission before debriefing if the same
                # plan value is attainable with one fewer appointment.
                left = tuple((i, s) for i, s in board if self.ends[i] > t + 1)
                if solve(left, t + 1)[0] == value:
                    action = None
            schedule.append(action)
            if not script:
                break
            if action is None:
                board = tuple((i, s) for i, s in board if self.ends[i] > t + 1)
            else:
                board, _ = self.transition(board, t, action)
        solve.cache_clear()
        return score, schedule if script else schedule[0]

    def heuristic(self, strategy):
        board = self.start
        choices = list(self.choices(board, 0))

        def key(a):
            due, show, shared, intermediate, k = self.order(board, 0, a)
            _, (specific, end, personal, count) = self.transition(board, 0, a)
            group = len(a.cases) if not show else 0
            individual = (
                sum(a.parent in self.individual[i] for i in a.cases)
                if not show and a.source
                else 0
            )
            if strategy == "immediate":
                return (
                    -specific,
                    -end,
                    -personal,
                    -count,
                    intermediate,
                    due,
                    show,
                    -individual,
                    -group,
                    k,
                    shared,
                )
            # Keep a pending opportunity open to combine feedback, but do
            # not postpone the last available feedback slot.
            returning = show and count > 0
            emergency = returning and due == 1
            if strategy == "ordered":
                return (
                    not emergency,
                    k,
                    show,
                    due,
                    -personal,
                    -count,
                    -individual,
                    -group,
                    shared,
                )
            if strategy == "goal":
                return (
                    not emergency,
                    intermediate,
                    show,
                    due,
                    -specific,
                    -count,
                    -individual,
                    -group,
                    -k,
                    shared,
                )
            if strategy == "deadline":
                slack = due - 1 if show else due - 2
                return (
                    not emergency,
                    slack,
                    intermediate,
                    show,
                    -personal,
                    -count,
                    -individual,
                    -group,
                    shared,
                    k,
                )
            raise ValueError(strategy)

        return min(choices, key=key, default=None)


class Instructor:
    def __init__(self, lesson, strategy):
        if strategy not in STRATEGIES:
            raise ValueError(strategy)
        self.lesson = lesson
        self.strategy = strategy
        self.records = {}
        self.rejected = set()
        self.schedule = None

    def feedback(self, action, receipt):
        # A failed diagnosis is not a reason to ask for it repeatedly.
        if isinstance(action, Coach) and action.source is not None:
            for i, status in receipt["attempts"].items():
                if status == "missing source":
                    e = self.records[i].claims[action.parent]
                    self.rejected.add((i, action.parent, e.at))

    def choose(self, view):
        mode = self.strategy if self.strategy in ("current", "numbers") else "history"
        for i, row in view["cases"].items():
            if i not in self.records:
                self.records[i] = Journal(
                    self.lesson, view["question"], view["draft"], mode
                )
            self.records[i].update(view["round"], row["prompt"], row["reply"])
        calendar = Calendar(self.lesson, view, self.records, self.rejected)
        if self.strategy == "script":
            if self.schedule is None:
                _, self.schedule = calendar.plan(script=True)
            template = self.schedule[view["round"] - 1]
            # Keep the date and topic. Filter with current evidence and
            # adapt the recipients or source without moving an appointment.
            if template is None:
                return None
            candidates = [
                a
                for a in calendar.choices(calendar.start, 0)
                if type(a) == type(template) and a.step == template.step
            ]
            if isinstance(template, Coach):
                candidates = [a for a in candidates if a.parent == template.parent]

            def fit(action):
                # A new diagnosis may change the action object without
                # making the original broadcast or audience unavailable.
                state, gain = calendar.transition(calendar.start, 0, action)
                if isinstance(action, Coach):
                    personal = sum(
                        bool(d.personal & (1 << action.step))
                        for i, d in state
                        if i in action.cases
                    )
                    return (
                        personal,
                        len(action.cases),
                        action.cases == template.cases,
                        action == template,
                    )
                return gain, action.case == template.case, action == template

            return max(candidates, key=fit, default=None)
        if self.strategy in ("immediate", "deadline", "ordered", "goal"):
            return calendar.heuristic(self.strategy)
        return calendar.plan(
            private=self.strategy == "private", fixed=self.strategy == "sequence"
        )[1]
