"""Organize a group explanation before revealing the next archived replies."""

from dataclasses import asdict
from functools import lru_cache

from .board_language import redact
from .calculations import Slot, evaluate, replace
from .quantity_return import words
from .response_sheet import equivalent, match_role, unfold
from .solution_board import Board, Move, closure, dependencies, inputs, worksheet
from .solution_equivalence import method_matches, role
from .solution_plan import scheduler
from .workshop_actor import choice


@lru_cache
def align(plan, ref, scales=False):
    direct = tuple(match_role(plan, k, ref) for k in range(len(plan.nodes)))
    if not scales:
        return direct
    return tuple(
        v if v is not None else role(plan, k, ref) for k, v in enumerate(direct)
    )


def translate(move, teacher, judge, scales=False):
    """Rebuild the public action in a separate reference notebook, after selection."""
    if move is None or move.method in ("listen", "wait"):
        return move, "pass"
    plan, ref = teacher.plan, judge.plan
    keys = align(plan, ref, scales)
    k = keys[move.target]
    if k not in judge.goals:
        return None, "unmatched"
    examples = []
    for line in move.examples:
        address = (line.pupil, line.position, keys[line.step])
        entry = judge.notes.get(address) or judge.prompts.get(address)
        if (
            not entry
            or entry.step != keys[line.step]
            or entry.basis != line.basis
            or entry.visit != line.visit
            or (
                move.method == "ask"
                and address in judge.prompts
                and address not in judge.posted
            )
        ):
            return None, "source"
        examples.append(entry)
    if move.method in ("present", "explain"):
        if (
            len(examples) != 1
            or examples[0].step != k
            or examples[0].pupil != move.pupil
        ):
            return None, "source"
    else:
        prior = judge.pending.get((move.pupil, k))
        if move.opening is not None and (not prior or prior[0] != move.opening):
            return None, "missing"
        if move.repair and judge.errors.get((move.pupil, k)) != move.repair:
            return None, "repair"
        table = {
            Slot(x.step): Slot(y.step)
            for x, y in zip(move.examples, examples, strict=True)
        }
        if len(set(table.values())) != len(table) or len(closure(examples)) != len(
            examples
        ):
            return None, "unsupported"
        proposed = inputs(plan, move.target, move.examples)
        formula = replace(proposed, table)
        expanded = replace(
            formula, {Slot(x.step): unfold(ref, x.step) for x in examples}
        )
        if (
            not (method_matches if scales else equivalent)(expanded, unfold(ref, k))
            or evaluate(formula, ref.run()) != ref.nodes[k].stated
        ):
            return None, "method"
    return Move(
        move.method, move.pupil, k, tuple(examples), move.repair, move.opening
    ), "verified"


def label(board, k):
    return redact(board.plan.nodes[k].line)


def visible(board, draft, menu, remaining, recent=False):
    def show(line):
        return {
            "learner": line.pupil + 1,
            "visit": line.visit,
            "role": label(board, line.step),
            "work": redact(line.line),
            "evidence": line.basis,
            "requires": [label(board, p) for p in line.needs],
        }

    available = [
        x
        for x in (*board.notes.values(), *board.prompts.values())
        if board.retained(x, recent)
    ]
    ids = {x.address: i for i, x in enumerate(available)}

    def option(i, m):
        row = {"id": i, "action": m.method}
        if m.pupil >= 0:
            row["learner"] = m.pupil + 1
        if m.target is not None:
            row["quantity"] = label(board, m.target)
        if m.examples:
            row["examples"] = [ids[x.address] for x in m.examples]
        if m.repair:
            row["correct_visit"] = m.repair[0]
        if m.opening:
            row["revise_period"] = m.opening
        return row

    return {
        "problem": redact(board.problem),
        "draft": redact(draft),
        "remaining": remaining,
        "goal": label(board, board.plan.final) if board.plan.nodes else None,
        "outline": [
            {
                "quantity": label(board, k),
                "uses": [label(board, p) for p in board.plan.parents[k]],
            }
            for k in board.goals
        ],
        "notes": [
            dict(id=ids[x.address], on_board=x.address in board.posted, **show(x))
            for x in available
        ],
        "complete": [
            label(board, k) for k in closure(board.public) if k != board.plan.final
        ],
        "group": [
            {
                "learner": j + 1,
                "missing_for_current_work": [
                    label(board, k)
                    for k in sorted(
                        dependencies(
                            board.plan,
                            board.plan.final,
                            closure(board.personal(j)),
                            board.personal(j),
                        )
                    )
                ],
                "solution_ready": board.plan.final in closure(board.personal(j)),
                "history": [
                    [redact(q), redact(a)] for q, a in (h[-1:] if recent else h)
                ],
                "cue": redact(board.cue(j)) if board.cue(j) is not None else None,
                "pending": [label(board, k) for p, k in board.pending if p == j],
                "working": j in board.working,
            }
            for j, h in enumerate(board.history)
        ],
        "choices": [option(i, m) for i, m in enumerate(menu)],
    }


def ranker(board, mode):
    """Recompute the missing inputs and the reachable proof after each move."""
    goal = board.plan.final
    sheets = [board.personal(j) for j in range(len(board.history))]
    incomplete = [s for s in sheets if goal not in closure(s)]
    goals = [dependencies(board.plan, goal, closure(s), s) for s in incomplete]

    def rank(m):
        k, j = m.target, m.pupil
        if k is None:
            return (True, j < 0, board.visits[j], j)
        present = m.method in ("present", "explain")
        activity = (
            not present,
            m.method == "explain",
            not m.examples,
            board.visits[j],
            j,
        )
        if mode == "order":
            return (False, k, *activity)
        if mode == "final":
            return (False, k != goal, *activity, k)
        cue = words(redact(board.cue(j) or ""))
        related = len(cue & words(label(board, k)))
        if mode == "cue":
            return (False, -related, *activity, k)
        if mode not in ("plan", "latest"):
            raise ValueError(mode)
        impact = [
            closure(
                s + tuple(x for x in m.examples if x.step != goal or x.pupil == idx)
            )
            for idx, s in enumerate(sheets)
        ]
        achieved = sum(goal in record for record in impact)
        missing = sum(k in needs for needs in goals)
        progress = sum(map(len, impact))
        opportunity = not present and any(
            x.pupil == j and x.step in board.plan.parents[k]
            for x in board.notes.values()
            if mode != "latest" or x.address in board.posted or x.period == board.period
        )
        return (
            False,
            -achieved,
            -progress,
            -missing,
            not present,
            m.method == "explain",
            not opportunity,
            j in board.working,
            -related,
            not m.repair,
            not m.examples,
            (j, k) in board.pending,
            board.visits[j],
            j,
            k,
        )

    return rank


def personal_score(board, j):
    finals = closure(board.personal(j))
    done = board.plan.final in finals
    selected = {}

    def walk(k):
        x = finals[k]
        selected[k] = x
        for d in x.needs:
            walk(d)

    if done:
        walk(board.plan.final)
    stages = {board.posted[x.address][2] for x in selected.values()}
    return {
        "complete": int(done),
        "student": int(
            done
            and finals[board.plan.final].basis
            not in ("error", "implicit", "guided", "proposal", "reconstruction")
        ),
        "explained": len(finals),
        "posted": len({x.step for x in board.personal(j)}),
        "final_seen": int(any(x.step == board.plan.final for x in board.personal(j))),
        "multistage": int(len(stages) > 1),
        "mixed": int(len({x.pupil for x in selected.values()}) > 1),
        "earlier": int(
            any(board.posted[x.address][2] > x.period + 1 for x in selected.values())
        ),
        "elicited": int(
            any(board.posted[x.address][1] == "answer" for x in selected.values())
        ),
        "independent": int(done and all(x.basis == "math" for x in selected.values())),
        "assisted": int(
            any(board.posted[x.address][1] == "explain" for x in selected.values())
        ),
        "repair": int(any(x.basis == "error" for x in selected.values())),
    }


def score(board):
    rows = [personal_score(board, j) for j in range(len(board.records))]
    return {k: sum(row[k] for row in rows) for k in rows[0]} if rows else {}


def play(
    topic,
    plan,
    mode,
    api=None,
    *,
    share=True,
    revisit=True,
    explain=True,
    horizon=None,
    scales=False,
):
    records = [c.record.turns for c in topic.cases]
    hours = max(map(len, records), default=0) if horizon is None else horizon
    board = Board(plan, topic.question, records)
    judge = Board(topic.lesson, topic.question, records)
    log = []
    for period in range(hours):
        if all(plan.final in closure(board.personal(j)) for j in range(len(records))):
            break
        menu = board.menu(
            recent="personal"
            if mode == "flash_last"
            else mode in ("latest", "reserve_latest"),
            share=share,
            revisit=revisit,
            explain=explain,
        )
        if not menu or not plan.nodes:
            break
        key = None
        if len(menu) == 1:
            idx = 0
        elif mode in ("flash", "flash_last"):
            data = visible(
                board,
                topic.draft,
                menu,
                hours - period,
                "personal" if mode == "flash_last" else False,
            )
            [(key, answer)] = api.query("solution_group", [data])
            idx = choice(answer, range(len(menu)))
        else:
            if mode in ("reserve", "reserve_latest"):
                rank = scheduler(board, menu, hours - period, mode == "reserve_latest")
            else:
                rank = ranker(board, mode)
            idx = min(range(len(menu)), key=lambda i: rank(menu[i]))
        m = menu[idx] if idx is not None else None
        checked, status = translate(m, board, judge, scales)
        called = board.advance(m)
        judge.advance(checked, called)
        result = score(judge)
        log.append(
            dict(
                period=period + 1,
                key=key,
                id=idx,
                choices=len(menu),
                called=called,
                move=asdict(m) if m else None,
                question=worksheet(plan, m) if m else None,
                grade=status,
                board=[
                    dict(**asdict(x), how=how, shared=at)
                    for x, how, at in judge.posted.values()
                ],
                **result,
            )
        )
    return {
        "learners": [personal_score(judge, j) for j in range(len(records))],
        "unit": topic.unit,
        "mode": mode,
        "hours": hours,
        "pupils": len(records),
        "summary": dict(
            **score(judge),
            periods=len(log),
            exchanges=sum(board.visits),
            questions=sum(
                e["move"] is not None and e["move"]["method"] == "ask" for e in log
            ),
            revised=sum(bool(e["move"] and e["move"]["opening"]) for e in log),
            examples=sum(
                bool(
                    e["move"] and e["move"]["method"] == "ask" and e["move"]["examples"]
                )
                for e in log
            ),
            invalid=sum(e["id"] is None for e in log),
        ),
        "log": log,
    }
