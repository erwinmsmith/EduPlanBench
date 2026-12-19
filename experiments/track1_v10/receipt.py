"""Check exported, local SQL lessons. This file has no network or upload code."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def verify(doc):
    assert doc["version"] == 1 and doc["arm"] in range(4)
    events = doc["events"]
    assert events[0]["kind"] == "consent"
    records = []
    answers = []
    previous = None
    for i, e in enumerate(events):
        assert e["n"] == i
        t = datetime.fromisoformat(e["time"])
        assert previous is None or t >= previous
        previous = t
        phase = e["phase"]
        visit = e["visit"]
        if e["kind"] == "start":
            plan = e["plan"]["paths"]
            assert all(sorted(p) == list(range(8)) for p in plan)
            assert plan[0][0] == plan[1][0]
            if phase != 1 or doc["arm"] < 2:
                assert plan[0] == plan[1]
            if phase == 1:
                for j in range(8):
                    h = [a for a in answers if a["visit"] < visit and a["j"] == j]
                    if not doc["arm"] & 1:
                        h = h[-1:]
                    assert h and e["plan"]["p"][j] == sum(a["ok"] for a in h) / len(h)
            row = dict(
                visit=visit,
                phase=phase,
                initial_n=0,
                initial_correct=0,
                hints=0,
                revisions=0,
                revised_correct=0,
                completed=0,
                elapsed_from_baseline_s=(
                    t - datetime.fromisoformat(events[0]["time"])
                ).total_seconds(),
            )
            records.append(row)
            obs = []
            ended = False
            pending = None
            shown = None
        elif e["kind"] == "present":
            assert not ended and pending is None
            q = e["question"]
            j = q["j"]
            assert j == plan[int(obs[0]) if obs else 0][len(obs)]
            assert q["correct"] == 2 * int(q["x"] >= q["threshold"]) + int(
                q["y"] or q["z"]
            )
            pending = q
        elif e["kind"] == "answer":
            if e["retry"]:
                assert ended and shown == e["j"]
                row["revisions"] += 1
                row["revised_correct"] += int(e["ok"])
                shown = None
            else:
                assert (
                    not ended
                    and pending
                    and pending["j"] == e["j"]
                    and e["correct"] == pending["correct"]
                )
                pending = None
                obs.append(e["ok"])
                row["initial_n"] += 1
                row["initial_correct"] += int(e["ok"])
            j = e["j"]
            assert e["correct"] == 2 * int(bool(j & 4)) + int(bool(j & 3))
            assert e["choice"] in range(4) and e["ok"] == (e["choice"] == e["correct"])
            answers.append(e)
        elif e["kind"] == "end":
            assert e["count"] == len(obs) and sum(obs) == e["success"]
            if phase != 1:
                assert len(obs) == 8
            else:
                assert (len(obs) == 8 or len(set(obs)) == 2) and len(set(obs[:-1])) == 1
            ended = True
        elif e["kind"] == "intervention":
            assert ended and shown is None and e["text"]
            prior = [a for a in answers if a["visit"] < visit and a["j"] == e["j"]]
            if not doc["arm"] & 1:
                prior = prior[-1:]
            assert e["previous"] == [a["n"] for a in prior]
            assert any(
                a["visit"] == visit
                and a["phase"] == phase
                and a["j"] == e["j"]
                and not a["ok"]
                and not a["retry"]
                for a in answers
            )
            flags = [a["ok"] for a in prior]
            route = (
                "introduce"
                if not flags
                else "contrast"
                if all(flags)
                else "reopen"
                if any(flags[flags.index(False) :])
                else "continue"
            )
            assert route == e["action"]
            shown = e["j"]
            row["hints"] += 1
        elif e["kind"] == "finish":
            assert (
                ended
                and row["hints"]
                == row["revisions"]
                == row["initial_n"] - row["initial_correct"]
            )
            row["completed"] = 1
        elif e["kind"] not in ("consent", "explain"):
            raise ValueError("Unknown event")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    seen = set()
    output = []
    for i, p in enumerate(args.files):
        doc = json.loads(p.read_text())
        if doc["participant"] in seen:
            raise ValueError("Duplicate participant export")
        seen.add(doc["participant"])
        for row in verify(doc):
            output.append(dict(learner=i, arm=doc["arm"], **row))
    if output:
        import sys

        w = csv.DictWriter(sys.stdout, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)


if __name__ == "__main__":
    main()
