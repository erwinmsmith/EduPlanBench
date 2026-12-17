from collections import Counter
from eduplan_v3.archive import load
from results import verify_ledger, A, C, K, root, write, val, f, boot
from collections import defaultdict
from statistics import fmean
import itertools


def collect():
    verify_ledger()
    rec = {r["id"]: r for r in load(root / "receipts.jsonl.gz")}
    print(
        "finish",
        Counter(r["finish"] for r in rec.values()),
        "count",
        len(rec),
        "cost",
        sum(x["estimate"] for x in rec.values()),
    )
    main = defaultdict(dict)
    answers = Counter()
    for row in load(root / "episodes.jsonl.gz"):
        a = row["policy"]
        k = row["track"]
        reqs = row["requests"]
        if row["h"] == C["main_budget"][str(k)]:
            main[k, a][row["id"]] = row
        for q in reqs:
            if any(rec[x]["finish"] != "stop" for x in q["hashes"]):
                print(
                    "incomplete",
                    a,
                    row["id"],
                    row["h"],
                    len(q["hashes"]),
                    q["malformed"],
                )
            answers["format retries"] += len(q["hashes"]) - 1
            answers["invalid plans"] += q["malformed"]
    print(answers)
    pairs = []
    clean = []
    for k in K:
        for a, b in itertools.combinations(A, 2):
            n = sum(
                [x["choice"] for x in r["trace"]]
                == [x["choice"] for x in main[k, b][i]["trace"]]
                for i, r in main[k, a].items()
            )
            pairs.append([k, a, b, n, len(main[k, a])])
            if a == "ToT" and b == "LATS":
                print("identical trajectories", k, n)
        ok = [
            i
            for i in main[k, A[0]]
            if all(
                not any(v["malformed"] for v in main[k, a][i]["requests"]) for a in A
            )
        ]
        print("fully parsed matched set", k, len(ok))
        for a in A:
            s = [main[k, a][i]["summary"] for i in ok]
            clean.append([k, a, len(s), *val(s, "Overall GSR PR")])
    write(
        "identical_actions",
        ["Track", "A", "B", "Identical action sequences", "Total"],
        pairs,
    )
    write(
        "fully_parsed_subset",
        ["Track", "Controller", "N", "Overall", "GSR", "PR"],
        clean,
    )
    control = []
    for k in K:
        for a, group in [("PlanExec", "Blind"), ("Repair", "Greedy"), ("ToT", "LATS")]:
            for h in (3, 5, 8, 10):
                # Descriptive prefix only, with no new policy choices at the reduced horizon.
                rates = []
                for controller in (a, group):
                    rates.append(
                        [
                            t["trace"][min(h, len(t["trace"])) - 1]["progress"]
                            for t in main[k, controller].values()
                        ]
                    )
                control.append(
                    [k, a, group, h, *map(f, map(fmean, rates)), *map(f, boot(*rates))]
                )
    write(
        "prefix_diagnostics",
        ["Track", "A", "B", "Step", "A PR", "B PR", "A minus B", "2.5%", "97.5%"],
        control,
    )


if __name__ == "__main__":
    collect()
