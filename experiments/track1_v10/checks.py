"""Study flow, randomization unit, and independent replay checks."""

import csv
import gzip
import json
from collections import Counter, defaultdict

from features import batches, read, section
from follow import route
from pilot import save
from planner import tests


def table(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def check(name):
    data = read(name)
    truth = {}
    status = Counter()
    raw = defaultdict(set)
    people = []
    for u, arr in data.items():
        a = arr[0].arm
        history = defaultdict(list)
        transitions = Counter()
        for v in batches(arr):
            mode = v[0].mode
            assert all(r.mode == mode for r in v)
            for x in v:
                raw[x.item, x.reply].add(x.correct)
                if mode:
                    continue
                H = sorted(
                    (h for end, h in history[x.item] if end < v[0].t), key=lambda h: h.t
                )
                if not x.correct:
                    status[route(H)] += 1
                    # Streaming flags retain exactly the information needed
                    # for this route, including an observed recovery.
                    seen = wrong = repaired = False
                    for t in H:
                        seen = True
                        repaired |= bool(wrong and t.correct)
                        wrong |= not t.correct
                    computed = (
                        "reopen"
                        if repaired
                        else "continue"
                        if wrong
                        else "contrast"
                        if seen
                        else "introduce"
                    )
                    assert route(H) == computed
                k = (u, x.test, section(x.item))
                truth.setdefault(k, []).append((x.item, x.correct, x.reply))
                if any(t.mode == 1 for t in H):
                    transitions["practice_then_test"] += 1
            for x in v:
                history[x.item].append((v[-1].t, x))
        people.append(
            dict(
                user=u,
                arm=a,
                switched=int(len({z.arm for z in arr}) > 1),
                assessed=int(any(x.mode == 0 for x in arr)),
                returns=int(arr[-1].t - arr[0].t >= 7 * 86400),
                attempts=sum(x.mode == 0 for x in arr),
                success=sum(x.correct for x in arr if x.mode == 0),
                repeated=transitions["practice_then_test"],
            )
        )
    steps = Counter()
    with gzip.open(name + "_decisions.jsonl.gz", "rt") as f:
        for line in f:
            z = json.loads(line)
            observed = truth.pop((z["user"], z["session"], z["section"]))
            assert sorted(observed, key=lambda a: a[0]) == list(
                zip(z["items"], z["marks"], z["replies"])
            )
            y = z["marks"]
            for method in ("dpath", "fpath"):
                seq = z[method]
                assert len(set(seq)) == len(seq)
                assert set(y[j] for j in seq) == set(y)
                assert len(seq) == len(y) or len(set(y[j] for j in seq)) == 2
                assert len(set(y[j] for j in seq[:-1])) < 2
                steps[method] += len(seq)
            assert z["adaptive"][0][0] == z["adaptive"][1][0]
            assert z["estimated_adaptive"] <= z["estimated_fixed"] + 1e-9
    assert not truth and sum(status.values()) == len(table(name + "_feedback"))
    routes = table(name + "_routes")
    assert {r["action"]: int(r["n"]) for r in routes} == status
    assert steps["dpath"] == sum(int(r["history_dyn"]) for r in table(name + "_blocks"))
    assert steps["fpath"] == sum(
        int(r["history_fixed"]) for r in table(name + "_blocks")
    )
    # Evidence only for the original algorithms at learner level. Include
    # installers without assessments in denominator for counts of events.
    arms = sorted({r["arm"] for r in people})
    report = []
    for arm in arms:
        group = [r for r in people if r["arm"] == arm]
        report.append(
            dict(
                arm=arm,
                people=len(group),
                **{
                    k: sum(x[k] for x in group)
                    for k in (
                        "assessed",
                        "switched",
                        "returns",
                        "attempts",
                        "success",
                        "repeated",
                    )
                },
            )
        )
    save(name + "_arms", report)
    print(
        name,
        "PASS",
        steps,
        "item-code pairs with conflicting marks",
        sum(len(v) > 1 for v in raw.values()),
    )
    # Compare inspection choice when only one error is required. Until an
    # error appears the observations form just one possible continuing path.
    ordered = 0
    baseline = 0
    with gzip.open(name + "_decisions.jsonl.gz", "rt") as f:
        for line in f:
            z = json.loads(line)
            p = z["prior"]
            y = z["marks"]
            priority = sorted(range(len(y)), key=lambda j: p[j])
            baseline += next((i for i, j in enumerate(priority, 1) if not y[j]), len(y))
            left = list(range(len(y)))
            while left:
                j = min(left, key=lambda j: p[j])
                left.remove(j)
                ordered += 1
                if not y[j]:
                    break
    assert ordered == baseline
    print("single-error tie", ordered)


if __name__ == "__main__":
    tests()
    for cohort in ("feb", "mar"):
        check(cohort)
