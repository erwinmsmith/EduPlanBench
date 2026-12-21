"""Inspect the two cited visits behind a returned correction, without model calls."""

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

from .casebook_room import Casebook
from .clinic_curriculum import reconnect
from .clinic_plan import SHORT
from .solution_study import material


def provenance(board, move):
    """Compare available citations at this state, before reading the next reply."""
    statement, work = move.examples[:2]
    j = move.pupil
    short = board.menu(recent="personal")
    return {
        "learner": j + 1,
        "period": board.period + 1,
        "proposal_visit": statement.visit,
        "work_visit": work.visit,
        "current_visit": board.visits[j],
        "input": work.step + 1,
        "bookmarked": board.bookmarks.get((j, work.step)) == statement.address,
        "same_move_latest": move in short,
        "immediate_return_latest": any(
            m.pupil == j and board.preview(m).get("return_now", False) for m in short
        ),
    }


def trace(topic, row):
    """Replay exactly the logged path. Ignore handouts subsequently withdrawn."""
    if topic.unit != row["unit"]:
        raise ValueError("Question bank and episode disagree")
    if not row["summary"]["reconciled"]:
        return
    records = [c.record.turns for c in topic.cases]
    board = Casebook(reconnect(topic.lesson), topic.question, records, topic.draft)
    recent = "personal" if row["mode"] in SHORT else False
    returned = row["log"][-1]["delivery"]
    for step in row["log"]:
        menu = board.menu(recent=recent)
        i = step["id"]
        move = menu[i] if i is not None else None
        if len(menu) != step["choices"] or (
            move is not None and json.loads(json.dumps(asdict(move))) != step["move"]
        ):
            raise ValueError("Action list differs from logged episode")
        if move and move.method == "reconcile":
            packet = returned.get(str(move.pupil))
            if packet and packet["period"] == step["period"]:
                yield dict(q=row["q"], mode=row["mode"], **provenance(board, move))
        board.advance(move)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("lessons", type=Path)
    args = parser.parse_args()
    topics = material(args.source, args.bank)
    with gzip.open(args.lessons, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            for item in trace(topics[row["q"] - 1], row):
                print(json.dumps(item))


if __name__ == "__main__":
    main()
