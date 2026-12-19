"""Reconstruct the revision stream and exact end-of-course teaching portfolios."""

import csv
import gzip
import itertools
import json
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from core import eligible, group, records, save
from evidence import lessons
from inventory import rows

TYPES = {"01": "explain_fix", "00": "work_through_error", "10": "restore_boundary"}
N = 10  # Number of official checks for each of these course functions
ALL = (1 << N) - 1
ORDER = tuple(range(N))
SUBSETS = tuple(sorted(range(ALL + 1), key=lambda m: (m.bit_count(), m)))


def indices(m):
    return [j for j in ORDER if m & (1 << j)]


def masks(history):
    return tuple(sorted(set(x["behavior"] for x in history)))


def read_json(name):
    return json.loads(Path(name + ".json").read_text())


def load():
    times = read_json("rank")
    assert len(records) == len(times)
    events = [dict(r, t=t) for r, t in zip(records, times)]
    raw = rows()
    calendar = sorted(set(x["submission_timestamp"] for x in raw))
    # Calendar dates stay local. Only ranks and elapsed days are reported.
    from datetime import datetime

    days = [datetime.strptime(x[:10], "%Y-%m-%d").date() for x in calendar]
    latest = defaultdict(int)
    end_lab = {}
    for r in events:
        if r["t"] >= latest[r["id"]]:
            latest[r["id"]] = r["t"]
            end_lab[r["id"]] = r["lab"]
    with open("checked_feedback.csv", encoding="utf-8-sig") as f:
        checks = {x["feedback"]: x["result"] for x in csv.DictReader(f)}
    return events, days, end_lab, checks


def hint(x, checks):
    if not x["feedback"]:
        return "none"
    return checks[x["feedback"]] if x["arm"] == "tc" else "text_ungraded"


def edges(h, y):
    # Each nonempty event needs at least one concrete instructor example.
    groups = []
    for a in h:
        for event in TYPES:
            col = sum(1 << j for j in ORDER if a[j] + y[j] == event)
            if col:
                groups.append(col)
    return tuple(sorted(set(groups)))


def covers(chosen, groups):
    return all(chosen & edge for edge in groups)


@cache
def optima(groups):
    size = None
    best = []
    for m in SUBSETS:
        if size is not None and m.bit_count() > size:
            break
        if covers(m, groups):
            size = m.bit_count()
            best.append(m)
    return tuple(best)


def prune(groups):
    m = ALL
    for j in reversed(ORDER):
        if covers(m ^ (1 << j), groups):
            m ^= 1 << j
    return m


def task_key(x):
    return dict(id=x["id"], lab=x["lab"], fn=x["fn"], i=x["i"])


def solution(prior, y):
    return optima(edges(masks(prior), y))[0]


def conflict_bound(tasks, label, key):
    # An oracle picks the best single sheet for every indistinguishable group.
    # Count only cases in which even that oracle cannot attain the individual minimum.
    by = defaultdict(list)
    for item in tasks:
        by[key(item)].append(item)
    lost = ambiguous = pairs = 0
    participants = set()
    for v in by.values():
        if len(v) < 2:
            continue
        ambiguous += len(v)
        freq = Counter(m for a in v for m in a["good"])
        lost += len(v) - max(freq.values())
        for a, b in itertools.combinations(v, 2):
            if set(a["good"]).isdisjoint(b["good"]):
                pairs += 1
                participants.update([a["id"], b["id"]])
    return dict(
        view=label,
        n=len(tasks),
        in_shared_groups=ambiguous,
        unavoidable_nonoptimal=lost,
        conflicting_pairs=pairs,
        affected_students=len(participants),
    )


def portfolio(events, days, end_lab, checks):
    tests = read_json("class_tests")
    out = []
    tasks = []
    examples = []
    missing = Counter()
    for (u, l, k), v in group(events).items():
        final = v[-1]
        failed = [x for x in v[:-1] if not x["pass_all"]]
        history = [x for x in failed if eligible(x)]
        missing["functions"] += 1
        missing["bad_previous"] += len(failed) - len(history)
        if not eligible(final):
            missing["incomplete_final"] += 1
            continue
        if not history:
            missing["no_usable_prior_failure"] += 1
            continue
        y = final["behavior"]
        C = edges(masks(history), y)
        good = optima(C)
        best = good[0]
        # A lossless notebook stores which instructor examples failed together,
        # without storing student code, identifiers or timestamps.
        note = tuple(
            sorted(
                set(tuple(j for j in ORDER if x["behavior"][j] == "0") for x in history)
            )
        )
        restored = ["".join("0" if j in cols else "1" for j in ORDER) for cols in note]
        assert edges(restored, y) == C
        latest = v[-2]
        prev = [latest] if eligible(latest) and not latest["pass_all"] else []
        variants = {
            "previous": prev,
            "last_failure": history[-1:],
            "last_lab": [a for a in history if a["lab"] == end_lab[u]],
            "first_failure": history[:1],
            "first_last": [history[0], history[-1]],
        }
        row = dict(
            **task_key(final),
            attempts=len(history),
            distinct=len(note),
            earlier_lab=int(l != end_lab[u]),
            elapsed_days=(days[final["t"]] - days[history[0]["t"]]).days,
            feedback=sum(bool(x["feedback"]) for x in history),
            optimum=best.bit_count(),
            fixed_prune=prune(C).bit_count(),
            all_tests=N,
        )
        for name, seen in variants.items():
            given = edges(masks(seen), y)
            plans = optima(given)
            row[name + "_ok"] = int(covers(plans[0], C))
            row[name + "_any"] = int(any(covers(m, C) for m in plans))
        out.append(row)
        tasks.append(
            dict(
                id=u,
                fn=k,
                good=good,
                y=y,
                raw=final["raw"],
                last=latest["raw"],
                last_grade=latest["behavior"],
                last_failed=history[-1]["raw"],
                fail_grade=history[-1]["behavior"],
            )
        )
        for a in history:
            steps = []
            for j in indices(best):
                state = a["behavior"][j] + y[j]
                if state in TYPES:
                    t = tests[k][j]
                    steps.append(
                        dict(
                            case=j + 1,
                            inputs=t["inputs"],
                            expected=t["result"],
                            evidence=state,
                            activity=TYPES[state],
                        )
                    )
            assert {s["evidence"] for s in steps} == {
                a["behavior"][j] + y[j] for j in ORDER
            } - {"11"}
            examples.append(
                dict(
                    **task_key(final),
                    from_i=a["i"],
                    focus=lessons[k],
                    feedback_review=hint(a, checks),
                    steps=steps,
                )
            )
    bounds = [
        conflict_bound(tasks, "current_grades", lambda a: (a["fn"], a["y"])),
        conflict_bound(
            tasks, "current_code_and_grades", lambda a: (a["fn"], a["raw"], a["y"])
        ),
        conflict_bound(
            tasks,
            "plus_previous",
            lambda a: (a["fn"], a["raw"], a["y"], a["last"], a["last_grade"]),
        ),
        conflict_bound(
            tasks,
            "plus_last_failure",
            lambda a: (a["fn"], a["raw"], a["y"], a["last_failed"], a["fail_grade"]),
        ),
    ]
    save("portfolio", out)
    save("information", bounds)
    write("worksheets", examples)
    summary = dict(
        flow=dict(missing),
        students=len(set(r["id"] for r in out)),
        people_multiple_labs=sum(
            len(set(r["lab"] for r in v)) > 1 for v in group(out, ("id",)).values()
        ),
        totals={k: sum(r[k] for r in out) for k in list(out[0])[4:]},
    )
    Path("portfolio_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, bounds, flush=True)


def write(name, data):
    with gzip.open(name + ".jsonl.gz", "wt", encoding="utf8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    portfolio(*load())
