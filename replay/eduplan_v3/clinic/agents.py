"""Order controllers for a single oral review. Only public data enter the planner."""

import random
from math import prod

from ..engine import C
from ..policy import Policy
from ..search import breadth, mcts
from .core import Teacher, ask, required

RULES = (
    "Plan a student oral review. Maximize the chance of meeting ALL first-use goals. "
    "Each action commits one unused case BEFORE its packet of marks opens, then asks a question "
    "and works its solution. Reading a mark is not working the case. 0=incorrect, 1=correct. "
    "Only already worked sources of that case count. Exactly these sources must be worked: "
    "if the case is wrong, none (unaided diagnosis). If right with any wrong source or "
    "cited prior error, exactly the wrong sources (supported reconstruction). Otherwise "
    "all sources (transfer). A missed goal cannot be recovered. Prior errors are reviewed "
    "automatically. Earlier items are named separately. Rates are reference counts, never "
    "the student's hidden grades. Choose only unused IDs. A search prefix is hypothetical. "
    "For each unresolved dependency the evidence panel shows [earlier ID, later ID, "
    "estimated probability this order is required]. The opposite order has the remaining "
    "probability. Preserve high-confidence relations across the ENTIRE plan. New marks "
    "may reverse a relation. The panel uses only observed marks and reference rates."
)


class InvalidDecision(Exception):
    """Score the completed prefix and count this episode as failed."""


class Forecast:
    """Expected immediate objective under the same independent per-case marginals."""

    k = 1

    def __init__(self, sources, risk, counts, worked, seen):
        self.sources = sources
        self.risk = risk
        self.worked = set(worked)
        self.seen = dict(seen)
        self.prob = [
            seen[i] if i in seen else y / (x + y) for i, (x, y) in enumerate(counts)
        ]

    def directions(self):
        """Marginal order evidence, not a schedule or a filtering of available actions.

        Source j must precede i for two disjoint events. The target is right
        and j is wrong, or the whole transfer chain is clean. All relations
        are refreshed from scratch using the controller's permitted marks.
        """
        p = self.prob
        for i, src in enumerate(self.sources):
            if i in self.worked:
                continue
            clean = 0 if self.risk[i] else prod(p[k] for k in src)
            for j in sorted(src - self.worked):
                before = p[i] * (1 - p[j] + clean)
                if before < 1 - before:
                    yield i, j, 1 - before
                else:
                    yield j, i, before

    def chance(self, i, used):
        src = self.sources[i]
        before = src & used
        p = self.prob
        wrong = 0 if before else 1 - p[i]
        repair = (
            prod(1 - p[j] if j in before else p[j] for j in src)
            if before or self.risk[i]
            else 0
        )
        transfer = prod(p[j] for j in src) if before == src and not self.risk[i] else 0
        return wrong + p[i] * (repair + transfer)

    def options(self, prefix):
        used = self.worked.union(prefix)
        return [
            (i, self.chance(i, used), None)
            for i in range(len(self.sources))
            if i not in used
        ]

    def conflicts(self, i, used):
        """Known contradictions now or for a pending student question, no grade guesses."""
        src = self.sources[i]
        shown = src & used
        incorrect = {j for j in src if self.seen.get(j) == 0}
        correct = {j for j in src if self.seen.get(j) == 1}
        can_diagnose = not shown and self.seen.get(i) != 1
        can_transfer = not self.risk[i] and not incorrect and src == shown
        can_repair = (
            (self.risk[i] or bool(shown)) and not shown & correct and incorrect <= shown
        )
        if not (
            can_diagnose or (self.seen.get(i) != 0 and (can_transfer or can_repair))
        ):
            return True
        after = used | {i}
        for j, parents in enumerate(self.sources):
            if j in after or i not in parents:
                continue
            if self.seen.get(j) == 0:
                return True
            gap = self.risk[j] or any(self.seen.get(k) == 0 for k in parents)
            if gap and any(self.seen.get(k) == 1 for k in parents & after):
                return True
        return False


class Controller:
    reflect = Policy.reflect

    def call(self, kind, instruction, detail=None, **contract):
        # Prefix search can remove additional cases from the current action set.
        # Show only the candidates for this decision, including their original IDs.
        if "allowed" in contract:
            options = {
                str(i): self.public["actions"][str(i)][0] for i in contract["allowed"]
            }
            instruction += f" Only these case IDs are legal for this output: {contract['allowed']}."
            self.context["valid_choices"] = options
        else:
            self.context.pop("valid_choices", None)
        return Policy.call(self, kind, instruction, detail, **contract)

    def __init__(self, name, provider, seed, req, menu, past, tags, counts):
        if name not in [*C["controllers"], "Random", "Fixed", "Greedy"]:
            raise ValueError(name)
        self.policy, self.provider = name, provider
        self.rng = random.Random(seed)
        self.ids = list(range(len(menu)))
        idx = req.cases.index
        self.sources = [{idx(j) for j in c.sources} for c in menu]
        self.risk = [any(not past[j] for j in c.earlier) for c in menu]
        self.counts = counts
        self.public = {
            "task": RULES,
            "agenda": req.module.name,
            "prior": {
                f"H{i}": [tags[j - 1]["cue"], past[j]] for i, j in enumerate(req.past)
            },
            "fields": [
                "topic",
                "sources",
                "cited_prior",
                "packet",
                "reference_wrong_right",
            ],
            "actions": {
                str(i): [
                    tags[c.item - 1]["cue"],
                    sorted(self.sources[i]),
                    [f"H{req.past.index(j)}" for j in c.earlier],
                    [idx(j) for j in c.packet],
                    counts[i],
                ]
                for i, c in enumerate(menu)
            },
        }
        self.used, self.seen, self.queue, self.rank = [], {}, [], []
        self.requests, self.debug, self.notes = [], [], []
        self.expanded = 0
        self.missed = False
        self.last = None

    def observe(self, i, marks, met, kind):
        if i in self.used or set(marks).intersection(self.seen):
            raise ValueError("Repeated action or packet")
        self.used.append(i)
        self.seen.update(marks)
        self.last = {"case": i, "opened": marks, "question": kind, "met": met}
        self.missed = not met

    def choose(self):
        self.step = len(self.used)
        available = [i for i in self.ids if i not in self.used]
        self.window = min(C["window"], len(available))
        if len(available) == 1:
            return available[0]
        a = self.policy
        if a == "Random":
            return self.rng.choice(available)
        if a == "Fixed":
            return available[0]
        state = {"worked": self.used[:], "available": available}
        if a != "Blind":
            state.update(marks=dict(self.seen), last=self.last)
        if self.notes:
            state.update(memory=self.notes[:])
        world = Forecast(
            self.sources,
            self.risk,
            self.counts,
            self.used,
            {} if a == "Blind" else self.seen,
        )
        state["order_evidence"] = [
            [i, j, float(f"{confidence:.5g}")]
            for i, j, confidence in world.directions()
        ]
        self.context = dict(self.public, state=state)
        if a == "Greedy":
            return max(world.options(()), key=lambda v: v[1])[0]
        if a in ("Open", "Repair"):
            if not self.step:
                self.rank = self.call(
                    "order",
                    'Rank all IDs for the entire lesson, each once. JSON {"plan":[id,...]}.',
                )
                if not self.rank:
                    raise InvalidDecision("order")
            remaining = [i for i in self.rank if i in available]
            if a == "Open":
                return remaining[0]
            self.expanded += len(remaining)
            return next(
                (i for i in remaining if not world.conflicts(i, world.worked)),
                remaining[0],
            )
        if a in ("Reflexion", "LATS") and self.missed and not self.reflect(None):
            raise InvalidDecision("reflection")
        if a in ("ReAct", "Reflexion"):
            act = self.call(
                "act",
                'Choose one ID from valid_choices. Respond with JSON keys "id" (integer) and "intent" (short teaching intent).',
                allowed=available,
            )
            if not act or act[0] not in available:
                raise InvalidDecision("act")
            self.debug.append({"step": self.step, "intent": act[1]})
            return act[0]
        if a in ("Event", "ToT", "LATS") and (
            self.missed or (self.queue and world.conflicts(self.queue[0], world.worked))
        ):
            self.queue.clear()
        if not self.queue:
            if a in ("Blind", "PlanExec", "Event"):
                n = min(C["refresh"], self.window)
                self.queue = self.call(
                    "propose",
                    f'Order exactly {n} different next IDs from available for execution. JSON {{"plan":[id,...]}}.',
                    size=n,
                    allowed=available,
                )
            else:
                trace = []
                search = breadth if a == "ToT" else mcts
                self.queue = search(self, world, min(C["depth"], self.window), trace)
                self.debug.append(
                    {"step": self.step, "tree": trace, "plan": self.queue[:]}
                )
            if not self.queue:
                raise InvalidDecision("plan")
        return self.queue.pop(0)


class ReviewTeacher(Teacher):
    """The teaching material composer is separate from the ordering controller."""

    def __init__(self, name, provider, seed, counts, kit):
        super().__init__(None, *kit)
        self.args = name, provider, seed
        self.counts = counts
        self.trace = []

    def open(self, req, menu, repair=False):
        if not repair:
            raise ValueError("Three-role rubric required")
        self.req = req
        self.menu = {c.item: c for c in menu}
        prior = {i: self.notes[i] for i in req.past}
        self.controller = Controller(
            *self.args, req, menu, prior, self.tags, self.counts
        )

    def choose(self):
        return self.req.cases[self.controller.choose()]

    def question(self, i, packet):
        self.notes.update(packet)
        c = self.menu[i]
        q = ask(c, self.notes, self.worked, self.tags, True)
        met = set(c.sources) & self.worked == set(required(c, self.notes, True))
        idx = self.req.cases.index
        self.controller.observe(idx(i), {idx(j): y for j, y in packet}, met, q.kind)
        self.trace.append(self.controller.last)
        return q
