"""Check the actual records, online stopping, and independently verify order conflicts."""

import csv
import gzip
import json
from itertools import permutations, product

from clinic import panel
from core import save
from ordering import search
from paired_lab import combined, pair, source
from study import ORDER, covers, edges, load
from workshop import Workshop, need


def read_table(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_log(name):
    with gzip.open(name + ".jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def check_independent(t, seq, p):
    # Replay with a set of remaining patterns, independently of bitset DP.
    assert len(set(seq)) == len(seq)
    candidates = t.bank
    seen = 0
    for j in seq:
        assert j in ORDER and (len(candidates) > 1 or seen != need(p))
        candidates = [x for x in candidates if x[j] == p[j]]
        seen |= need((p[j],))
    assert candidates == [p] and seen == need(p)


def check_clinic():
    events, _, _, _ = load()
    batches, missing = panel(events)
    paths = {(x["id"], x["fn"], x["i"]): x for x in read_log("clinic_paths")}
    for items in batches.values():
        for a, b, hist, _ in items:
            log = paths.pop((a["id"], a["fn"], a["i"]))
            assert b["i"] == log["next"] and b["t"] > a["t"]
            h = tuple(x["behavior"] for x in hist)
            for steps in log["paths"].values():
                m = sum(1 << j for j, b in steps)
                assert len(steps) == m.bit_count() and all(
                    b["behavior"][j] == str(mark) for j, mark in steps
                )
                # Flipping any unobserved test must not introduce a new lesson.
                for j in ORDER:
                    for mark in "01":
                        if m >> j & 1 and b["behavior"][j] != mark:
                            continue
                        possible = b["behavior"][:j] + mark + b["behavior"][j + 1 :]
                        assert covers(m, edges(h, possible))
    assert not paths and len(missing) == len(read_table("missing"))
    assert len(read_table("clinic")) == 552
    assert len([r for r in read_table("clinic") if int(r["delivered"])]) == 389


def check_examples():
    # Exhaustively enumerate all distinct positions of the three informative
    # columns and a fourth shared column in a synthetic solver unit test.
    ps = [
        tuple(s.split()) + ("11",) * 6
        for s in ("00 10 01 11", "00 01 10 11", "01 10 00 11", "10 00 01 11")
    ]
    t = Workshop(ps)
    best, score, _, _ = search(t)
    assert (
        best <= score == min(t.fixed(p + ORDER[4:])[0] for p in permutations(ORDER[:4]))
    )
    assert (score == best) == (t.feasible(reverse=True) is not None)


def main():
    check_clinic()
    check_examples()
    assert len(list(read_log("advice"))) == 417
    reports = read_table("open_reports")
    assert all(int(r["visible"]) <= int(r["blind"]) for r in reports)
    orders = {(r["fn"], r["id"]): r for r in read_log("paired_lab_orders")}
    recorded = {
        (r["fn"], r["id"], r["i"], r["peer"], r["other"]): r
        for r in read_log("paired_lab_paths")
    }
    notes = {(x["fn"], x["id"]): x for x in read_table("notebooks")}
    result = []
    for k, fold, users, peers, _, _ in source():
        for u, seq in users.items():
            proof = orders.pop((k, u))
            row = notes.pop((k, u))
            t = combined([e[2] for e in seq], [e[2] for e in peers])
            best = t.solve(t.root)
            order = proof["order"]
            assert sorted(order) == list(ORDER)
            fixed, pick = t.fixed(order)
            assert fixed == proof["fixed"] and best == proof["dynamic"] == int(
                row["notebook"]
            ) == int(row["on_demand"])
            if best < fixed:
                assert t.feasible(reverse=True) is None
            for (a, b, p), (x, y, q) in product(seq, peers):
                r = recorded.pop((k, u, a["i"], x["id"], x["i"]))
                observed = pair(p, q)
                assert u != x["id"] and a["t"] < b["t"] and x["t"] < y["t"]
                assert r["fixed"] == t.trace(observed, order, pick)
                assert r["dynamic"] == t.trace(observed)
                for policy in ("dynamic", "fixed"):
                    check_independent(t, r[policy], observed)
            result.append(
                dict(
                    id=u,
                    fn=k,
                    fold=fold,
                    n=proof["n"],
                    adaptive_gain=fixed - best,
                    last_gain=int(row["last"]) - best,
                    first_last_gain=int(row["first_last"]) - best,
                    days=int(row["oldest_days"]),
                )
            )
    assert not recorded and not orders and not notes
    assert len(result) == 306 and sum(x["n"] for x in result) == 17814
    save("joint", result)
    print(
        "PASS: temporal stopping, fixed-order certificates, memory replay, paired diagnostic traces"
    )


if __name__ == "__main__":
    main()
