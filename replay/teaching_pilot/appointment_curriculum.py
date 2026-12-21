"""Private curriculum comparison. This is never a source of actor observations."""

from .board_language import redact
from .calculations import render
from .workshop_actor import inspect_card
from .workshop_math import full_setup
from .workshop_public import visible
from .workshop_records import check, timeline


def exercise(topic, case, choices, issued):
    """At the appointment a tutor can supply an authenticated next application."""
    turns = topic.cases[case].record.turns
    for edge in sorted(choices, key=lambda e: (e.target, -e.turn, e.index)):
        if edge.case != case or edge.target in issued or edge.move == "rebuild":
            continue
        work = visible(turns[edge.turn - 1][1])
        setup = edge.partial or full_setup(topic.lesson, edge.start)
        card = {
            "id": edge.index,
            "move": edge.move,
            "check": render(setup),
            "ask": "Apply the checked quantity to the next calculation and explain it.",
            "next": render(edge.program).replace("[1]", "x"),
            "value": str(topic.lesson.nodes[edge.target].stated),
        }
        if inspect_card(card, work) != "ready":
            continue
        hit, _ = check(
            topic,
            choices,
            {"case": case, "turn": edge.turn, "card": card},
            composed=True,
        )
        if hit and hit.target == edge.target:
            return {
                "claim": {"turn": edge.turn, "index": edge.index},
                "target": edge.target,
                "source": edge.start,
                "material": card,
            }


def curriculum(topics, grade):
    """Value scheduling alone with instructional materials provided on site.

    The scheduler gets the masked dialogue and departure flag, never the key,
    workbook, diagnostic status, credit or future reveal. Same clock as live runs.
    """
    library = {}
    scores = {}
    for j, topic in enumerate(topics):
        if len(topic.cases) < 2:
            continue
        frames = timeline(topic, composed=True)
        library[j], scores[j] = [], []
        for i, case in enumerate(topic.cases):
            record = []
            issued = set()
            turns = case.record.turns
            for k, (q, a) in enumerate(turns):
                x = exercise(topic, i, frames.get(k, ()), issued)
                if x:
                    issued.add(x["target"])
                record.append(
                    {
                        "visit": k + 1,
                        "exercise": x,
                        "preview": None,
                        "reply": [redact(q), redact(a)],
                        "finished": k + 1 == len(turns),
                    }
                )
            library[j].append(record)
            scores[j].append(grade(topic, i, record, frames))
    return library, scores
