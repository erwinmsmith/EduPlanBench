"""Plan group discussions around the proof fragments available at this turn."""

from functools import lru_cache
from itertools import combinations

from .board_language import redact
from .quantity_return import words


@lru_cache(maxsize=32768)
def publishable(goal, posted, available, periods):
    """Best endpoint count with the given board and only follow-up presentations.

    Each extra shared quantity costs one discussion. One proof of a quantity
    suffices for everyone, including when two students used different routes.
    Personal endpoints still require a separate presentation per learner.
    """
    known = set(posted)
    extra = set(available) - known
    roles = sorted({k for k, j, need in extra if k != goal})
    best = 0
    for count in range(min(periods, len(roles)) + 1):
        for steps in combinations(roles, count):
            proof = set(steps)
            shared = set()
            # Dependencies only refer to earlier quantities in the proposed plan.
            for k, _, need in sorted(known | {row for row in extra if row[0] in proof}):
                if k != goal and set(need) <= shared:
                    shared.add(k)
            finished = {j for k, j, need in known if k == goal and set(need) <= shared}
            can_add = {
                j for k, j, need in extra if k == goal and set(need) <= shared
            } - finished
            best = max(best, len(finished) + min(len(can_add), periods - count))
    return best


def scheduler(board, menu, remaining, recent):
    """Preserve attainable discussions and ask for new contributions while time permits."""
    goal = board.plan.final

    def code(x):
        return (x.step, x.pupil if x.step == goal else -1, x.needs)

    known = frozenset(map(code, board.public))
    # Unpublished notes expire at the next exchange under the short-memory policy.
    disclosed = frozenset(
        code(m.examples[0]) for m in menu if m.method in ("present", "explain")
    )
    archive = frozenset() if recent else disclosed
    available = known | disclosed

    def rank(m):
        k, j = m.target, m.pupil
        extra = frozenset(map(code, m.examples))
        posted = known | extra
        safe = publishable(goal, posted, archive, remaining - 1)
        reach = posted
        if m.method == "ask":
            reach = posted | {(k, j if k == goal else -1, board.plan.parents[k])}
        possible = publishable(goal, reach, archive, remaining - 1)
        present = publishable(goal, posted, frozenset(), 0)
        fresh = m.method == "ask" and not any(
            r == k and (r != goal or p == j) for r, p, _ in available
        )
        cue = words(redact(board.cue(j) or "")) if j >= 0 else set()
        overlap = (
            len(cue & words(redact(board.plan.nodes[k].line))) if k is not None else 0
        )
        return (
            -safe,
            -possible,
            -present,
            not fresh,
            k != goal,
            m.method == "explain",
            j in board.working,
            -overlap,
            not m.repair,
            -len(extra - known),
            k is None,
            board.visits[j] if j >= 0 else 0,
            j,
        )

    return rank
