"""Independent high-replication KT reference, without language model requests."""

import argparse
from pathlib import Path

import numpy as np

from .course_practice import teach_term
from .paper_bank import dataset, term
from .paper_tables import save


def reference(bank, reps):
    if reps < 1:
        raise ValueError("Need at least one tape")
    for i, data in enumerate(dataset(bank, 3), 1):
        t = term(data)
        scores = []
        for policy in ("scheduled", "adaptive", "plan", "respond"):
            result = teach_term(t, reps, data[0]["seed"], policy)
            if np.any(result["joint"] > len(t.dates)) or len(t.dates) != len(
                result["path"]
            ):
                raise ValueError("Inconsistent practice calendar")
            scores.append(100 * result["gain"].mean() / t.goals if t.goals else None)
        yield [i, t.goals, len(t.dates), reps, *scores]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reps", type=int, default=128)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    save(
        args.out,
        "kt_reference",
        [
            "Unit",
            "Targets",
            "Dates",
            "Simulations",
            "scheduled",
            "greedy",
            "preplan",
            "online",
        ],
        reference(args.bank, args.reps),
    )
