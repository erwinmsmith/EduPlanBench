"""Supplement the primary learner comparisons with availability and timing controls."""

import csv
from collections import Counter
from types import SimpleNamespace

from checks import table
from follow import route
from pilot import save


def audit():
    people = {n: {r["user"] for r in table(n + "_people")} for n in ("feb", "mar")}
    assert not people["feb"] & people["mar"]
    with open("train.csv") as f:
        assert not any(
            u in people["feb"] or u in people["mar"] for u, *_ in csv.reader(f)
        )
    for name in people:
        blocks = table(name + "_blocks")
        duplicate = {r["session"] for r in blocks if r["n"] != r["distinct_items"]}
        stable = {r["user"] for r in table(name + "_people") if not int(r["switched"])}
        rows = []
        for tag, part in [
            ("all", blocks),
            ("stable_arm", [r for r in blocks if r["user"] in stable]),
            ("distinct_only", [r for r in blocks if r["session"] not in duplicate]),
            ("prior_week_same_item", [r for r in blocks if int(r["week_repeated"])]),
        ]:
            for policy in (
                "history_fixed",
                "previous_set_dyn",
                "last_per_item_dyn",
                "counts_dyn",
            ):
                gain = Counter()
                for r in part:
                    gain[r["user"]] += int(r[policy]) - int(r["history_dyn"])
                rows.append(
                    dict(
                        scope=tag,
                        policy=policy,
                        blocks=len(part),
                        people=len(gain),
                        checks=sum(int(r[policy]) for r in part),
                        history=sum(int(r["history_dyn"]) for r in part),
                        gain=sum(gain.values()),
                        wins=sum(x > 0 for x in gain.values()),
                        ties=sum(x == 0 for x in gain.values()),
                        losses=sum(x < 0 for x in gain.values()),
                    )
                )
        save(name + "_stress", rows)

    # A structural illustration, never entered into the student metrics.
    def classify(s):
        return route([SimpleNamespace(correct=int(x)) for x in s])

    assert classify("11000") == "continue"
    assert classify("10100") == "reopen"
    print(
        "PASS: learners disjoint across fit and pilot cohorts, statement of feedback state"
    )


if __name__ == "__main__":
    audit()
