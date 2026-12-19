"""Exact consistency tests, with every submitted item retained in the roster."""

from collections import Counter, defaultdict
from itertools import combinations


def key(row, interval):
    history = row.history[row.start :] if interval else row.history
    return row.course, row.goal, row.lag, tuple(b.shape for b in history)


def ceiling(examples):
    # For a given goal, any accepted lesson uniquely determines BOTH marks,
    # regardless of its topic, alternate video or valid ordering.
    groups = defaultdict(Counter)
    for visible, grades in examples:
        groups[visible][grades] += 1
    return sum(max(c.values()) for c in groups.values())


def curve(rows, interval):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r, interval)].append(r)
    depth = max((r.lag for r in rows), default=0)
    errors = Counter()
    for group in groups.values():
        if len({r.grades for r in group}) == 1:
            continue
        lag = group[0].lag
        for k in range(lag):
            count = ceiling((r.history[-k - 1 :], r.grades) for r in group)
            if count == len(group):
                break
            errors[k] += len(group) - count
    return [len(rows) - errors[k] for k in range(depth + 1)]


def summarize(rows, interval):
    scores = curve(rows, interval)

    def past(r):
        return r.history[r.start if interval else 0 : -1]

    return {
        "pairs": len(rows),
        "current": scores[0],
        "previous": scores[min(1, len(scores) - 1)],
        "depth": scores.index(len(rows)),
        "without_new": ceiling(((key(r, interval), past(r)), r.grades) for r in rows),
        "roster_only": ceiling((key(r, interval), r.grades) for r in rows),
        "ledger": len(rows),
        "filtered": len(rows),
    }, scores


def squares(rows, strict):
    cells = defaultdict(Counter)
    for r in rows:
        middle = r.history[r.start + 1 : -1] if strict else ()
        cells[key(r, True), middle][r.grades] += 1
    for ((course, goal, lag, shape), middle), counts in cells.items():
        if len(counts) == 4:
            yield dict(
                course=course,
                old=goal.old + 1,
                new=goal.new + 1,
                lag=lag,
                match="middle_grades" if strict else "roster",
                **{f"n{a}{b}": counts[a, b] for a, b in sorted(counts)},
                quartets_within_template=min(counts.values()),
            )


def collisions(rows, interval):
    """Return pairs that are indistinguishable even on the entire current paper."""
    groups = defaultdict(list)
    for r in rows:
        groups[key(r, interval), r.history[-1]].append(r)
    for group in groups.values():
        for a, b in combinations(group, 2):
            if a.grades == b.grades:
                continue
            shared = 0
            for x, y in zip(reversed(a.history), reversed(b.history)):
                if x != y:
                    break
                shared += 1
            if not 1 <= shared <= a.lag:
                raise RuntimeError("Invalid history collision")
            yield shared, a, b


def transfer_control(train, test):
    """Previous samples only. Keep old identities, discard all old grades at test."""
    groups = defaultdict(Counter)
    for r in train:
        h, y = r.grades
        for k in ((r.course, r.goal, y), (r.course, r.goal.old), ()):
            groups[k][h] += 1
    out = Counter(informed=0, correct=0, prior_batch=0)
    for r in test:
        h, y = r.grades
        prior = dict(r.history[-2].marks)
        c = next(
            (
                groups[k]
                for k in ((r.course, r.goal, y), (r.course, r.goal.old), ())
                if groups[k]
            ),
            None,
        )
        if c is None:
            continue
        guess = int(c[1] > c[0])
        out.update(
            informed=1,
            correct=int(guess == h),
            prior_batch=int(prior.get(r.goal.old, guess) == h),
        )
    return dict(out)


def rectangles(rows, interval):
    """K2,2 of observed trajectories. Never concatenate histories and new work.

    Within each template the entire graded past must repeat under both new
    papers, and the full new paper must repeat under both graded histories.
    Count unique observations once per rectangle even when several students
    supplied the same edge. Rectangles can overlap.
    """
    links = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        history = r.history[r.start :] if interval else r.history
        links[key(r, interval)][history[:-1]][history[-1]] = r
    for (_, g, lag, _), edges in links.items():
        for a, b in combinations(edges, 2):
            if dict(a[-lag].marks)[g.old] == dict(b[-lag].marks)[g.old]:
                continue
            common = [x for x in edges[a] if x in edges[b]]
            for x, y in combinations(common, 2):
                if dict(x.marks)[g.new] != dict(y.marks)[g.new]:
                    yield tuple(edges[p][q] for p in (a, b) for q in (x, y))


def flexible(groups):
    """One lesson per transfer case, with free choice among ALL truthful examples.

    The eligible choices are private. No preference for an opposite result.
    A matching old case, its mark and the current mark are necessary and
    sufficient for a common valid lesson because the syllabus is fixed.
    """
    depth = max((len(group[0].history) - 1 for group in groups), default=0)
    totals = []
    for k in range(depth + 1):
        observed = defaultdict(Counter)
        for group in groups:
            r = group[0]
            obs = (
                r.course,
                r.goal.new,
                tuple(b.shape for b in r.history),
                r.history[-1 - k :],
            )
            observed[obs].update({(p.goal.old, *p.grades) for p in group})
        totals.append(sum(max(c.values()) for c in observed.values()))
        if totals[-1] == len(groups):
            break
    return {
        "returns": len(groups),
        "alternatives": sum(len(g) > 1 for g in groups),
        "current": totals[0],
        "previous": totals[min(1, len(totals) - 1)],
        "depth": len(totals) - 1,
        "full": totals[-1],
    }
