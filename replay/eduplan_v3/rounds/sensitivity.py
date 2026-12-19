"""Post-protocol checks for the primary endpoint. Do not select by performance."""

import itertools
from collections import Counter, defaultdict
from fractions import Fraction
from functools import partial

from .core import simulate
from .orders import Model, contrasts, myopic_bound


def compare_menu(eps, m):
    """Cache a policy per menu. Never train on target outcomes."""
    totals = Counter(fixed=0, adaptive=0)
    for owner, e in eps:
        starts = Counter(y for i, y, lag in e.old)
        for y, count in starts.items():
            for policy in totals:
                seq = simulate(e.answers, y, partial(m.choose, policy))
                totals[policy] += Fraction(
                    count * contrasts(y, [h for j, h in seq]), len(e.old)
                )
    return totals


def controls(banks, sources, head, reports):
    menus = defaultdict(list)
    for g, topic, ids in banks:
        for part, records in sources.items():
            for marks in records[g]:
                if all(i in marks for i in ids):
                    menus[g, topic, ids].append(
                        (part, tuple(marks[i] for i in ids), marks)
                    )
    # Refit after deleting each whole original sample.
    for omit in sources:
        totals = Counter(fixed=0, adaptive=0)
        for bank, eps in banks.items():
            model = Model(len(bank[-1]), [x for k, x, r in menus[bank] if k != omit])
            totals.update(compare_menu(eps, model))
        reports["refit"].append(
            {
                **head,
                "omitted": omit,
                **{k: float(v) for k, v in totals.items()},
                "gain": float(totals["adaptive"] - totals["fixed"]),
            }
        )
    # Personalize the fitted distribution on the actual grade of the requested item.
    totals = Counter(fixed=0, adaptive=0)
    heads = Counter(matched=0, fallback=0, requests=0)
    for bank, eps in banks.items():
        cached = {}
        for owner, e in eps:
            for i, h, lag in e.old:
                if (i, h) not in cached:
                    support = [x for k, x, marks in menus[bank] if marks.get(i) == h]
                    cached[i, h] = (
                        bool(support),
                        Model(
                            len(bank[-1]), support or [x for k, x, marks in menus[bank]]
                        ),
                    )
                known, m = cached[i, h]
                heads["matched" if known else "fallback"] += 1
                heads["requests"] += 1
                for policy in totals:
                    seq = simulate(e.answers, h, partial(m.choose, policy))
                    totals[policy] += Fraction(
                        contrasts(h, [v for j, v in seq]), len(e.old)
                    )
        # Empirical certificate on the prior archive. Give greedy free past updates
        # and optimal choices when several moves tie on immediate benefit.
        m = Model(len(bank[-1]), [x for k, x, marks in menus[bank]])
        for h in sorted({y for owner, e in eps for i, y, lag in e.old}):
            f, d, _roots = m.certificate(h)
            greedy = myopic_bound(m, h)
            if d < greedy:
                raise ValueError("Greedy bound exceeds optimum")
            reports["support"].append(
                {
                    **head,
                    "course": bank[0],
                    "cases": " ".join(map(str, bank[-1])),
                    "anchor_grade": h,
                    "papers": m.total,
                    "fixed": f,
                    "greedy": greedy,
                    "adaptive": d,
                    "strict": int(d > max(f, greedy)),
                }
            )
    reports["conditional"].append(
        {**head, **heads, **{k: float(v) for k, v in totals.items()}}
    )


def hindsight(banks, index, head, reports):
    """Audit tie-breaking with correct answers. These are not deployable policies.

    Every group shares one menu and requested grade, even across different
    past transcripts. Give the evaluator the best *common* sequence for it.
    """
    from itertools import permutations

    totals = Counter(tasks=0, tie_low=0, tie_high=0, fixed_ceiling=0)
    for (g, topic, ids), eps in banks.items():
        training = [
            tuple(m[j] for j in ids) for m in index[g] if all(j in m for j in ids)
        ]
        model = Model(len(ids), training)
        for h in (0, 1):
            rows = Counter()
            for owner, e in eps:
                rows[e.answers] += Fraction(
                    sum(h == y for i, y, lag in e.old), len(e.old)
                )
            if not sum(rows.values()):
                continue
            best_score = model.order(h)[0]
            outcomes = []
            upper = 0
            for p in permutations(model.ids):
                score = sum(
                    w * contrasts(h, [r[i] for i in p]) for r, w in rows.items()
                )
                upper = max(score, upper)
                n = model.total
                prob = [h * n, *(model.ones[j] for j in p)]
                predicted = sum(
                    a * (n - b) + b * (n - a) for a, b in itertools.pairwise(prob)
                )
                if predicted == best_score:
                    outcomes.append(score)
            totals.update(
                tasks=sum(rows.values()),
                tie_low=min(outcomes),
                tie_high=max(outcomes),
                fixed_ceiling=upper,
            )
    reports["hindsight"].append({**head, **{k: float(v) for k, v in totals.items()}})
