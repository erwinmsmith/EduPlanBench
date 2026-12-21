"""Teaching priorities over the exact same available interventions."""

from .board_language import redact
from .quantity_return import words
from .solution_board import closure, dependencies
from .solution_plan import publishable
from .solution_session import label

RULES = ("order", "final", "cue", "plan", "latest", "reserve", "reserve_latest")
MODELS = ("flash", "flash_last")
SHORT = ("latest", "reserve_latest", "flash_last")


def decision(board, menu, mode, remaining):
    """Choose from visible submissions, the next prompts and the public board."""
    if mode not in RULES:
        raise ValueError(mode)
    goal = board.plan.final
    sheets = [board.personal(j) for j in range(len(board.history))]
    public = board.public
    needs = [dependencies(board.plan, goal, closure(s), s) for s in sheets]
    changes = [
        tuple(x for x, _ in board.contributions(m) if x.address not in board.posted)
        for m in menu
    ]
    endpoints = {x.pupil for x in public if x.step == goal}
    for m in menu:
        if (
            m.method in ("present", "explain", "reconcile", "connect")
            and m.target == goal
        ):
            endpoints.add(m.pupil)

    def code(x):
        return x.step, x.pupil if x.step == goal else -1, x.needs

    known = frozenset(
        code(x) for x in public if x.step != goal or x.pupil in board.delivered
    )
    pending = frozenset(
        code(x) for x in public if x.step == goal and x.pupil not in board.delivered
    )
    proposals = [frozenset(map(code, row)) for row in changes]
    # These are possible later discussions. The estimate conservatively gives
    # no free second contribution to a future derivation or a future reply.
    archive = frozenset(
        code(x)
        for m, row in zip(menu, changes, strict=True)
        for x in row
        if m.method
        in ("present", "explain", "derive", "extend", "return", "reconcile", "connect")
    )

    def rank(i):
        m = menu[i]
        k, j = m.target, m.pupil
        if k is None:
            return (True, j < 0, board.visits[j], j)
        new = changes[i]
        follow = getattr(m, "follow", None)
        question = k if m.method == "ask" else follow
        cue = words(redact(board.cue(j) or ""))
        overlap = len(
            cue & words(label(board, question if question is not None else k))
        )
        discussion = m.method != "ask"
        # Both fixed policies can skip covered quantities, use any historical
        # note and prefer moves that combine an explanation and a submission.
        tie = (
            not discussion,
            -len(new),
            m.method == "explain",
            not m.examples,
            j in board.working,
            board.visits[j],
            j,
        )
        if mode == "order":
            return (False, k, *tie)
        if mode == "final":
            delivers_final = m.method == "return" or any(x.step == goal for x in new)
            return (False, not delivers_final, k != goal, *tie, k)
        if mode == "cue":
            return (False, -overlap, *tie, k)

        impact = [
            closure(s + tuple(x for x in new if x.step != goal or x.pupil == p))
            for p, s in enumerate(sheets)
        ]
        packet = board.packet(j, new)
        complete = int(
            j not in board.delivered
            and (m.method == "return" or bool(set(new).intersection(packet)))
        )
        closes = sum(
            len(missing.intersection(record))
            for missing, record in zip(needs, impact, strict=True)
        )
        progress = sum(map(len, impact))
        release = (
            board.cue(j) is not None and j not in board.working and j not in endpoints
        )
        novel = question is not None and (
            j not in endpoints
            if question == goal
            else all(r != question for r, _, _ in known | archive)
        )
        plan = (
            -complete,
            -closes,
            not release,
            -progress,
            not novel,
            -overlap,
            question != goal,
            not m.repair,
            *tie,
            k,
        )
        if mode in ("plan", "latest"):
            return (False, *plan)
        posted = known | {x for x in proposals[i] if x[0] != goal}
        if complete:
            posted = posted | {code(x) for x in packet}
        future = archive
        if mode in SHORT:
            # A refresh overwrites only the learners who advance.
            advances = board.working | ({j} if board.cue(j) is not None else set())
            future = frozenset(
                code(x)
                for action, row in zip(menu, changes, strict=True)
                if action.pupil not in advances
                and action.method
                in (
                    "present",
                    "explain",
                    "derive",
                    "extend",
                    "return",
                    "reconcile",
                    "connect",
                )
                for x in row
            )
        future = future | pending | proposals[i]
        attainable = publishable(goal, posted, future, remaining - 1)
        optimistic = attainable
        if question is not None:
            answered = posted | {
                (question, j if question == goal else -1, board.plan.parents[question])
            }
            optimistic = publishable(goal, answered, future, remaining - 1)
        return (False, -attainable, -optimistic, *plan)

    return min(range(len(menu)), key=rank)
