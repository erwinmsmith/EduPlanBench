from contrast import bank, sql
from core import DEV, LATER, branches, group, jlog, save
from interactive import Lesson


def by_split(history):
    # Build a fixed example order once using only the peer bank. At each step split
    # the greatest number of still indistinguishable pairs. No labeled test users.
    groups = [sorted(set(history))]
    priority = []
    n = len(groups[0][0])
    for _ in range(n):

        def gain(j):
            return sum(len(a) * len(b) for v in groups for a, b in [branches(v, j)])

        j = max((i for i in range(n) if i not in priority), key=gain)
        priority.append(j)
        groups = [u for v in groups for u in branches(v, j) if len(u) > 1]
    return priority


def verify(plan, n):
    # Determine what follow-up the inferred rule would require.
    bad = [i for i, s in enumerate(plan) if s == "0"]
    return bad


def trial():
    rows = []
    out = []
    for k in range(1, 7):
        n = len(bank[str(k)]["rows"])
        ideal = "1" * n
        peer = [
            x["behavior"]
            for x in sql
            if x["cohort"] == 216 and x["task"] == k and "behavior" in x
        ]
        priority = by_split(peer)
        assert ideal in peer
        for (u,), v in group(
            [r for r in sql if r["task"] == k and r["cohort"] == 326], ("id",)
        ).items():
            past = []
            for i, r in enumerate(v):
                if "behavior" not in r:
                    continue
                y = r["behavior"]
                if past:
                    for mode, previous in [
                        ("Peers", []),
                        ("Last", past[-1:]),
                        ("All", past),
                        ("Self", past),
                    ]:
                        obs = ([ideal] if mode == "Self" else peer) + [
                            a["behavior"] for a in previous
                        ]
                        models = sorted(set(obs))
                        model = Lesson(models)
                        for strategy, order in [
                            ("Conditional", None),
                            ("Fixed", priority),
                            ("Given", list(range(n))),
                        ]:
                            pred, steps = model.route(y, order)
                            assert all(
                                y[j] == v and pred[j] == v for j, v, _, _ in steps
                            )
                            if y in models:
                                assert pred == y
                            review = verify(pred, n)
                            actual = verify(y, n)
                            rows.append(
                                dict(
                                    id=u,
                                    task=k,
                                    i=r["i"],
                                    previous=past[-1]["i"],
                                    current_changed=int(r["raw"] != past[-1]["raw"]),
                                    immediate=int(r["i"] == past[-1]["i"] + 1),
                                    observed=len(past),
                                    mode=mode,
                                    policy=strategy,
                                    bank_n=len(models),
                                    in_bank=int(y in models),
                                    exact=int(pred == y),
                                    n=len(steps),
                                    all_pass=int(y == ideal),
                                    missed_fail=int(pred == ideal and y != ideal),
                                    unneeded=int(y == ideal and pred != ideal),
                                    missed_rows=len(set(actual) - set(review)),
                                    extra_rows=len(set(review) - set(actual)),
                                    steps=steps,
                                    review=review,
                                    truth=actual,
                                )
                            )
                past.append(r)
    for subset in ("all", "changed", "adjacent", "3plus"):
        for (mode, method), v in group(rows, ("mode", "policy")).items():
            if subset == "changed":
                v = [q for q in v if q["current_changed"]]
            if subset == "adjacent":
                v = [q for q in v if q["immediate"]]
            if subset == "3plus":
                v = [q for q in v if q["observed"] >= 2]
            out.append(
                dict(
                    subset=subset,
                    mode=mode,
                    method=method,
                    people=len(set(r["id"] for r in v)),
                    attempts=len(v),
                    **{
                        k: sum(r[k] for r in v)
                        for k in [
                            "n",
                            "exact",
                            "all_pass",
                            "missed_fail",
                            "unneeded",
                            "missed_rows",
                            "extra_rows",
                        ]
                    },
                )
            )
    jlog("future_sql", rows)
    save("future_summary", out)


def progsnap():
    from core import run as runcore
    from revision import study

    runcore(LATER, "later")
    study(DEV, 1, "dev_other")
    study(LATER, 1, "later")


if __name__ == "__main__":
    trial()
    progsnap()
