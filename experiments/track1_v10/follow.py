"""Check actual response trajectories and later work, separately from new advice."""

from collections import Counter, defaultdict

from features import batches, features, read, section
from pilot import save


def route(history):
    bits = [r.correct for r in history]
    if 0 not in bits:
        return "contrast" if bits else "introduce"
    if 1 in bits[bits.index(0) :]:
        return "reopen"
    return "continue"


def main(name):
    data = read(name)
    logs = []
    people = []
    overlap = set()
    options = set()
    for u, arr in data.items():
        groups = batches(arr)
        assessed = [v for v in groups if not v[0].mode]
        firsts = {}

        def append(x, t, values, h):
            firsts[x] = h

        features(arr, {"items": {}, "overall": 0.5}, append)
        # Find the next strictly later logged assessment of the same item.
        by = defaultdict(list)
        for x in arr:
            by[x.item].append(x)
            if (x.item, x.reply, 1 - x.correct) in options:
                overlap.add((x.item, x.reply))
            options.add((x.item, x.reply, x.correct))
        counts = Counter()
        for v in assessed:
            for x in v:
                h = firsts[x]
                prior = [r for r in h if r.mode == 1]
                counts["assessed"] += 1
                if prior:
                    counts["previous_study"] += 1
                    counts["answered_correctly"] += x.correct
                    counts["week_since_study"] += int(v[0].t - prior[0].t >= 7 * 86400)
                if not h:
                    counts["novel"] += 1
                if x.correct:
                    continue
                state = route(h)
                a = next(
                    (
                        y
                        for y in by[x.item]
                        if not y.mode and y.t > v[-1].t and y.test != x.test
                    ),
                    None,
                )
                intervening = [
                    r for r in by[x.item] if r.mode and a and v[-1].t < r.t < a.t
                ]
                logs.append(
                    dict(
                        user=u,
                        item=x.item,
                        test=x.test,
                        section=section(x.item),
                        seen=len(h),
                        earlier_failures=sum(1 - r.correct for r in h),
                        elapsed=(v[0].t - h[0].t) if h else 0,
                        action=state,
                        short=route(h[-1:]),
                        endpoints=route(h[:1] + h[-1:] if len(h) > 1 else h),
                        previous=h[-1].correct if h else -1,
                        first=h[0].correct if h else -1,
                        recorded_code=x.reply,
                        later=int(a is not None),
                        practised=int(bool(intervening)),
                        correct_later=int(a is not None and a.correct),
                        code_changed=int(a is not None and a.reply != x.reply),
                    )
                )
        people.append(
            dict(
                user=u,
                arm=arr[0].arm,
                stable=int(len({x.arm for x in arr}) == 1),
                **{
                    k: counts[k]
                    for k in [
                        "assessed",
                        "previous_study",
                        "answered_correctly",
                        "week_since_study",
                        "novel",
                    ]
                },
            )
        )
    save(name + "_feedback", logs)
    save(name + "_observed", people)
    # In-sample oracle: the best single action for each bucket of identical
    # visible evidence, even having seen all target labels.
    bounds = []
    for tag, fields in [
        ("current", ("item",)),
        ("current_code", ("item", "recorded_code")),
        ("last", ("item", "previous")),
        ("first_last", ("item", "previous", "first")),
        ("counts", ("item", "seen", "earlier_failures", "previous")),
        (
            "first_last_counts",
            ("item", "seen", "earlier_failures", "previous", "first"),
        ),
    ]:
        d = defaultdict(Counter)
        for row in logs:
            d[tuple(row[k] for k in fields)][row["action"]] += 1
        errors = sum(sum(c.values()) - max(c.values()) for c in d.values())
        bounds.append(
            dict(
                scope=tag,
                errors=errors,
                total=len(logs),
                conflicts=sum(len(c) > 1 for c in d.values()),
            )
        )
    save(name + "_ambiguity", bounds)
    summary = []
    for action in sorted({x["action"] for x in logs}):
        L = [x for x in logs if x["action"] == action]
        summary.append(
            dict(
                action=action,
                n=len(L),
                users=len(set(x["user"] for x in L)),
                **{
                    k: sum(r[k] for r in L)
                    for k in ("later", "practised", "correct_later", "code_changed")
                },
                week=sum(x["elapsed"] >= 604800 for x in L),
            )
        )
    save(name + "_routes", summary)
    print(
        name,
        "inconsistent item-code labels",
        len(overlap),
        "vs unique",
        len(options) - len(overlap),
    )
    print("totals", {k: sum(x[k] for x in people) for k in list(people[0])[3:]})
    print(
        "history changes",
        sum(r["short"] != r["action"] for r in logs),
        sum(r["endpoints"] != r["action"] for r in logs),
    )


if __name__ == "__main__":
    for n in ["feb", "mar"]:
        main(n)
