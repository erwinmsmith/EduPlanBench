"""Online review. An unobserved outcome is unconstrained, even off the peer bank."""

from collections import defaultdict
from functools import cache

from core import eligible, group, sample, save
from study import (
    ALL,
    ORDER,
    TYPES,
    N,
    covers,
    edges,
    hint,
    indices,
    load,
    masks,
    optima,
    read_json,
    task_key,
    write,
)


def events_for(hist):
    def value(j, b):
        return sum(
            1 << (3 * i + q)
            for i, x in enumerate(hist)
            for q, e in enumerate(TYPES)
            if x[j] + b == e
        )

    return tuple((value(j, "0"), value(j, "1")) for j in ORDER)


class Plan:
    def __init__(self, history, bank):
        self.events = events_for(history)
        self.bank = bank
        self.test = tuple(
            sum(1 << i for i, y in enumerate(bank) if y[j] == "1") for j in ORDER
        )
        self.full = (1 << len(bank)) - 1
        self.potential = [a | b for a, b in self.events]
        self.answers = [
            tuple(self.events[j][int(b)] for j, b in enumerate(y)) for y in bank
        ]
        # An earlier skipped test cannot contribute to the certificate along
        # any continuation of this branch. For each prefix, its covered bits
        # are the same as if all prefix tests had been asked.
        seen = [[0] * len(bank) for _ in range(ALL + 1)]
        tab = [(0, ()) for _ in range(ALL + 1)]
        for m in range(1, ALL + 1):
            bit = m & -m
            j = bit.bit_length() - 1
            seen[m] = [bits | a[j] for bits, a in zip(seen[m ^ bit], self.answers)]
        for m in reversed(range(ALL)):
            tab[m] = min(
                (
                    sum(bool(self.potential[j] & ~s) for s in seen[m])
                    + tab[m | 1 << j][0],
                    (j,) + tab[m | 1 << j][1],
                )
                for j in ORDER
                if not (m >> j & 1)
            )
        self.fixed_cost, self.order = tab[0]
        self.pick = {}

        @cache
        def best(left, active, covered):
            if not active:
                return 0
            left = self.useful(left, covered)
            if not left:
                return 0
            choices = []
            for j in indices(left):
                yes = active & self.test[j]
                no = active ^ yes
                a, b = self.events[j]
                nxt = left ^ 1 << j
                cost = best(nxt, no, covered | a) + best(nxt, yes, covered | b)
                choices.append((cost, j))
            optimum = min(c for c, j in choices)
            self.pick[left, active, covered] = tuple(
                j for c, j in choices if c == optimum
            )
            return active.bit_count() + optimum

        self.optimal = best(ALL, self.full, 0)
        best.cache_clear()
        assert self.optimal <= self.fixed_cost
        assert sum(len(self.replay(y, "fixed")) for y in bank) == self.fixed_cost
        assert sum(len(self.replay(y, "dynamic")) for y in bank) == self.optimal

    def useful(self, left, covered):
        return sum(
            1 << j for j in ORDER if left >> j & 1 and self.potential[j] & ~covered
        )

    def replay(self, y, method):
        # y is never used by the action selector. Only reveal the requested bit.
        left, active, covered = ALL, self.full, 0
        priority = ORDER if method == "instructor" else self.order
        trace = []
        while left := self.useful(left, covered):
            actions = (
                self.pick[left, active, covered]
                if method == "dynamic" and active
                else indices(left)
            )
            j = next(j for j in priority if j in actions)
            b = int(y[j])
            trace.append((j, b))
            left ^= 1 << j
            covered |= self.events[j][b]
            active &= self.test[j] if b else ~self.test[j]
        return trace


def panel(events):
    peers = defaultdict(list)
    for r in events:
        if eligible(r):
            peers[r["fn"], sample(r)].append(r)
    groups = defaultdict(list)
    missing = []
    for (u, l, k), v in group(events).items():
        past = []
        for i, r in enumerate(v):
            if not eligible(r) or r["pass_all"]:
                continue
            past.append(r)
            nxt = v[i + 1] if i + 1 < len(v) else None
            if nxt is None or not eligible(nxt):
                missing.append(
                    dict(
                        **task_key(r),
                        delivered=int(bool(r["feedback"])),
                        reason="no_followup" if nxt is None else "incomplete",
                    )
                )
                continue
            assert r["t"] < nxt["t"]
            pool = tuple(
                sorted(
                    set(
                        a["behavior"]
                        for a in peers[k, 1 - sample(r)]
                        if a["t"] < r["t"]
                    )
                )
            )
            h = masks(past)
            bank = tuple(sorted(set(h + pool + ("1" * N,))))
            groups[h, bank].append((r, nxt, past.copy(), pool))
    return groups, missing


def failure_order(pool, memory):
    # Until the first failure, all observations are identical. Any adaptive
    # failure-only policy is equivalent to an order on this all-pass branch.
    # Prioritize exposing past bugs, breaking ties on the pre-existing peer bank.
    remaining = [set(memory), set(pool)]
    order = []
    for _ in ORDER:
        j = max(
            (j for j in ORDER if j not in order),
            key=lambda j: tuple(sum(y[j] == "0" for y in a) for a in remaining),
        )
        remaining = [{y for y in a if y[j] == "1"} for a in remaining]
        order.append(j)
    return order


def first_error(y, order):
    return next((n for n, j in enumerate(order, 1) if y[j] == "0"), N)


def summarize(rows, outcome, cols):
    results = []
    for label, arr in [
        ("all", rows),
        ("delivered", [x for x in rows if x["delivered"]]),
        ("no_ai", [x for x in rows if not x["delivered"]]),
        ("changed", [x for x in rows if x["changed"]]),
        ("multiple", [x for x in rows if x["history"] > 1]),
        ("unseen", [x for x in rows if not x["in_bank"]]),
    ] + [
        (l, [x for x in rows if x["lab"] == l])
        for l in sorted(set(x["lab"] for x in rows))
    ]:
        if not arr:
            continue
        for col in cols:
            people = defaultdict(int)
            diffs = []
            for x in arr:
                d = x[col] - x[outcome]
                people[x["id"]] += d
                diffs.append(d)
            results.append(
                dict(
                    scope=label,
                    method=col,
                    n=len(arr),
                    students=len(people),
                    checks=sum(x[col] for x in arr),
                    baseline=outcome,
                    wins=sum(d < 0 for d in diffs),
                    ties=diffs.count(0),
                    losses=sum(d > 0 for d in diffs),
                    people_win=sum(d < 0 for d in people.values()),
                    people_tie=sum(d == 0 for d in people.values()),
                    people_loss=sum(d > 0 for d in people.values()),
                )
            )
    return results


def run():
    records, days, _, checks = load()
    tests = read_json("class_tests")
    batches, missing = panel(records)
    scores = []
    paths = []
    print("replay panels", len(batches), flush=True)
    for (h, bank), members in batches.items():
        p = Plan(h, bank)
        for r, x, past, pool in members:
            y = x["behavior"]
            C = edges(h, y)
            row = dict(
                **task_key(r),
                delivered=int(bool(r["feedback"])),
                hint=hint(r, checks),
                changed=int(x["code"] != r["code"]),
                history=len(h),
                in_bank=int(y in bank),
                grade_pass=int(x["pass_all"]),
                frozen=optima(C)[0].bit_count(),
                feasible_gap=p.fixed_cost - p.optimal,
            )
            paths_by = {}
            for rule in ("instructor", "fixed", "dynamic"):
                trace = p.replay(y, rule)
                m = sum(1 << j for j, b in trace)
                assert len(trace) == m.bit_count() and covers(m, C)
                row[rule] = len(trace)
                paths_by[rule] = trace
            for label, mem in [
                ("peers", ()),
                ("latest", (r["behavior"],)),
                ("archive", h),
            ]:
                row[label] = first_error(y, failure_order(pool, mem))
            scores.append(row)
            steps = []
            for j, b in paths_by["dynamic"]:
                t = tests[r["fn"]][j]
                steps.append(
                    dict(
                        case=j + 1,
                        inputs=t["inputs"],
                        expected=t["result"],
                        mark=b,
                        lessons=[
                            dict(
                                version=a["i"], action=TYPES[a["behavior"][j] + str(b)]
                            )
                            for a in past
                            if a["behavior"][j] + str(b) in TYPES
                        ],
                    )
                )
            paths.append(
                dict(
                    **task_key(r),
                    next=x["i"],
                    hist=[a["i"] for a in past],
                    order=p.order,
                    paths=paths_by,
                    worksheet=steps,
                )
            )
    save("missing", missing)
    save("clinic", scores)
    write("clinic_paths", paths)
    a = summarize(scores, "fixed", ["instructor", "fixed", "dynamic", "frozen"])
    b = summarize(scores, "latest", ["peers", "latest", "archive"])
    save("clinic_summary", a)
    save("transfer_control", b)
    print(
        "eligible",
        len(scores),
        "missing",
        len(missing),
        "bank gap",
        sum(x["feasible_gap"] > 0 for x in scores),
    )
    print(a[:4], b[:3])


if __name__ == "__main__":
    run()
