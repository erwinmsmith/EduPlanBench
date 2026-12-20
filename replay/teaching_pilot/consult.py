"""A one-way handoff after a chosen prefix of an archived consultation."""

from .fading import FollowUp, Record, frontier, opening


def complete(status):
    """Can switch to independent checking once all relationships are correct."""
    return all(x in ("clear", "transfer") for x in status)


class OfficeHours:
    """Request the next logged exchange or finish with a binding set of activities.
    The caller cannot keep reading after a release. An optional material is
    presented separately before the related teacher message, never as learner text.
    """

    def __init__(self, session, case, row, events, cards=()):
        self._cards = {}
        for k, t, worked in cards:
            from .access import resource

            if not (0 <= t < len(events) and 0 <= k < len(case["steps"])):
                raise ValueError("Invalid resource slot")
            if t in self._cards:
                raise ValueError("Only one material per exchange")
            self._cards[t] = resource(case, k, worked)
            if worked:
                events = list(events)
                shown, patch = events[t]
                events[t] = shown | {k}, patch
        self._worksheet = FollowUp(session, case, row, events)
        self._length = len(session.turns)
        self._t = 0
        self._result = None

    def observe(self):
        if self._result is not None:
            return None
        card = self._cards.get(self._t)
        return card, self._worksheet.show(), self._t + 1 == self._length

    def act(self, plan=None):
        if self._result is not None:
            raise RuntimeError("Already released")
        env = self._worksheet
        if plan is None:
            if self._t + 1 == self._length:
                raise ValueError("No more exchanges")
            env._consume()
            self._t += 1
            return
        assignment = env.submit(plan)
        correct, _, unsafe = env._scores[-1]
        ready = complete(env._rubric.status)
        self._result = {
            "used": self._t + 1,
            "early": int(self._t + 1 < self._length),
            "resolved": int(correct and ready),
            "referral": int(correct and not ready and self._t + 1 == self._length),
            "premature": int(not ready and self._t + 1 < self._length),
            "unsafe": int(unsafe),
        }
        return assignment

    def score(self):
        if self._result is None:
            raise RuntimeError("No live grade")
        return self._result.copy()


def play(
    session, case, row, events, estimates, *, wait=False, cards=(), memory="trace"
):
    """The estimates iterator supplies one prediction for each observed exchange.
    Examples of controlled aid issuance use only its visible text as input.
    """
    env = OfficeHours(session, case, row, events, cards)
    draft = opening(case)
    reader = Record(draft)
    estimates = iter(estimates)
    while (view := env.observe()) is not None:
        resource, _, end = view
        shown, updates = next(estimates)
        if memory == "now":
            reader = Record(draft)
        if memory == "teacher_latest":
            reader.status = list(draft)
        if memory == "ignore_teacher":
            shown = frozenset()
        if resource and memory != "ignore_teacher":
            # Only the template, including its named target, is public.
            from .access import resource as render

            for k, (_, op, *_) in enumerate(case["steps"]):
                if op != "given" and resource == render(case, k, True):
                    shown = shown | {k}
        state = reader.update(shown, updates)
        if end or (not wait and complete(state)):
            env.act(frontier(case["steps"], state))
        else:
            env.act()
    return env.score()
