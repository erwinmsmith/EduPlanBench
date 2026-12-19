"""Regression checks for the pinned course snapshots and the ordering solver.

All reference counts here are checked after scoring. No planner imports this file.
"""

import gzip
import json
from collections import Counter
from itertools import permutations

from contrast import positions, sat, select
from evidence import read, table
from interactive import Lesson
from paired import exercises, series
from panel import together
from verify_constraints import follows


def check_order_solver():
    # Enumerate every possible lesson order in a small case. Each class has
    # optimal orders, but the two classes need different first questions.
    a = Lesson(["000", "001", "010", "110"])
    b = Lesson(["000", "001", "010", "101"])
    for tasks in ([a], [b], [a, b]):
        valid = [
            order
            for order in permutations(range(3))
            if all(follows(t, order) for t in tasks)
        ]
        assert bool(valid) == (len(tasks) == 1)
        for finite in (False, True):
            proof = together(tasks, finite=finite)
            assert proof["possible"] == bool(valid)
            if valid:
                assert tuple(proof["order"]) in valid
            else:
                assert sorted(proof["conflict"]) == [0, 1]


def main():
    check_order_solver()
    f = table("feedback_events")
    assert (
        len(f) == 417
        and sum(int(x["follow"]) for x in f) == 399
        and sum(int(x["edit"]) for x in f) == 328
    )
    assert sum(int(x["edited_passed"]) for x in f) == 208
    assert sum(int(x["mixed"]) for x in f) == 10
    h = table("checked_feedback")
    assert Counter(x["result"] for x in h) == Counter(
        same=94, rounded=1, mismatch=41, unparsed=1
    )
    assert (
        len(read("sql_records")) == 1506
        and sum("behavior" in x for x in read("sql_records")) == 751
    )
    assert all(x["matches"] for x in read("sql_check"))
    clock = table("clocked")
    d = {(q["id"], q["fn"], q["i"]): q for q in clock if q["mode"] == "own"}
    assert (
        len(d) == 389
        and sum(int(x["Fixed"]) for x in d.values()) == 493
        and sum(int(x["Adaptive"]) for x in d.values()) == 484
    )
    assert sum(int(x["Fixed"]) > int(x["Adaptive"]) for x in d.values()) == 9
    assert sum(int(x["Fixed"]) < int(x["Adaptive"]) for x in d.values()) == 2
    summary = table("clocked_summary")
    assert len(summary) == 6
    assert all(int(row["n"]) == len(d) for row in summary)
    certified = table("certified")
    assert len(certified) == 24
    assert {(q["bank"], int(q["distinct"]), int(q["task"])) for q in certified} == {
        (bank, distinct, task)
        for bank in ("personal", "transfer")
        for distinct in (0, 1)
        for task in range(1, 7)
    }
    for k in [3, 5]:
        A = series(k)
        logs = [json.loads(s) for s in gzip.open("pair%d.jsonl.gz" % k)]
        N = len(exercises[str(k)]["rows"])
        assert len(A) == len(logs)
        for a, b in zip(A, logs):
            assert (a["id"], a["task"], a["i"]) == (b["id"], b["task"], b["i"])
            m = sum(1 << (N - i) for i in b["cards"])
            assert (
                sat(a["C"], m)
                and m.bit_count() == select(a["C"]).bit_count() == b["opt"]
            )
            for j in positions(m):
                assert not sat(a["C"], m & ~(1 << j))
        for tag in ("forward", "reverse"):
            proof = read("paired_cert")[str(k)][tag]
            assert proof["status"] == "sat"
            for a, b in zip(A, logs):
                mask = 0
                if tag == "forward":
                    for i in proof["order"]:
                        if any(w & (1 << i) and not w & mask for w in a["C"]):
                            mask |= 1 << i
                else:
                    mask = (1 << N) - 1
                    for i in proof["order"]:
                        if sat(a["C"], mask & ~(1 << i)):
                            mask &= ~(1 << i)
                assert sat(a["C"], mask) and mask.bit_count() == b["opt"]
    print(
        "PASS: feedback, time-ordered traces, SQL portfolios and fixed-order witnesses"
    )


if __name__ == "__main__":
    main()
