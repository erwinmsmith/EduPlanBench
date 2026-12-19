import json
from collections import defaultdict

from core import GOOD, eligible, group, jlog, records, sample, save
from teaching import category, planning


def time_trial():
    timeline = json.load(open("rank.json"))
    items = [dict(x, rank=t) for x, t in zip(records, timeline)]
    new = defaultdict(list)
    for x in items:
        if eligible(x):
            new[x["fn"], sample(x)].append(x)
    runs = defaultdict(list)
    for (u, l, k), seq in group(items).items():
        past = []
        for i, x in enumerate(seq):
            if not eligible(x):
                continue
            if x["feedback"] and i + 1 < len(seq) and eligible(seq[i + 1]):
                peers = {
                    r["behavior"]
                    for r in new[k, 1 - sample(x)]
                    if r["rank"] < x["rank"]
                }
                for label, history in [("current", set()), ("own", set(past))]:
                    H = tuple(sorted(peers | {GOOD, x["behavior"]} | history))
                    G = category(x["behavior"], (), False)
                    runs[G, H].append((label, x, seq[i + 1]))
            past.append(x["behavior"])
    print("temporal panels", len(runs), flush=True)
    scores = []
    paths = []
    for (G, H), arr in runs.items():
        run, _, _, _ = planning(G, H)
        for label, x, t in arr:
            row = dict(
                id=x["id"],
                fn=x["fn"],
                lab=x["lab"],
                i=x["i"],
                mode=label,
                catalog=len(H),
                included=int(t["behavior"] in H),
            )
            for k in ["Instructor", "Fixed", "Adaptive"]:
                val, path = run(t["behavior"], k)
                row[k] = val
                paths.append(
                    dict(
                        id=x["id"],
                        lab=x["lab"],
                        fn=x["fn"],
                        i=x["i"],
                        next=t["i"],
                        mode=label,
                        policy=k,
                        before=x["behavior"],
                        after=t["behavior"],
                        path=path,
                        earliest=val,
                    )
                )
            scores.append(row)
    jlog("clocked_paths", paths)
    save("clocked", scores)
    for k in ["current", "own"]:
        arr = [r for r in scores if r["mode"] == k]
        print(
            k,
            len(arr),
            *[
                sum(r[t] for r in arr)
                for t in ["included", "Instructor", "Fixed", "Adaptive"]
            ],
        )


if __name__ == "__main__":
    time_trial()
