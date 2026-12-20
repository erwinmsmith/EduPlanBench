"""Controlled evidence audit. Hold the submitted documents fixed while changing
which worked method was available when. These are not causal student trajectories.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from .evidence_filter import decode
from .fading import Record, frontier, opening
from .followup_text import digits


def resource(case, k, worked):
    """Give identical task quantities. One card asks, one supplies the operation."""
    title, op, *args = case["steps"][k]
    if op == "given":
        raise ValueError("No operation to teach")
    vals = [
        x
        if isinstance(x, str)
        else Fraction(*x)
        if isinstance(x, list)
        else Fraction(x)
        for x in args
    ]
    intro = (
        f"To find {title}, consider the quantities " + ", ".join(map(str, vals)) + ". "
    )
    method = {
        "+": "Add the quantities.",
        "-": "Start with the first and subtract each remaining quantity.",
        "*": "Multiply the quantities.",
        "/": "Start with the first and divide by each remaining quantity.",
    }
    return intro + (method[op] if worked else "Which operation would you use, and why?")


def answer(draft, events, k, position):
    r = Record(draft)
    for t, (teacher, changes) in enumerate(events):
        r.update(teacher | {k} if position == t else teacher, changes)
    return tuple(r.status)


def best(sets):
    return max(Counter(a for group in sets for a in group).values())


def study_access(data, events, streams):
    """Every computed node at every exchange, including already independent ones.
    Ask versus demonstrate on the same node. Also compare all release dates of
    that very same demonstration, including the last pre-reply opportunity.
    """
    rows = []
    for n, (j, i, s, c, _, _) in enumerate(data):
        draft = opening(c)
        graph = c["steps"]
        initial = answer(draft, events[n], None, None)
        base = frontier(graph, initial)
        pred = {
            mode: [decode(x, src[n, k])[-1] for k, x in enumerate(draft)]
            for mode, src in streams.items()
        }
        for k, (_, op, *_) in enumerate(graph):
            if op == "given":
                continue
            cards = [resource(c, k, b) for b in (False, True)]
            if digits(cards[0]) != digits(cards[1]):
                raise ValueError("Changed quantities")
            answers = []
            times = len(s.turns)
            cmp = Counter()
            for t in range(times):
                after = frontier(graph, answer(draft, events[n], k, t))
                answers.append(after)
                cmp["different"] += int(after != base)
                cmp["disjoint"] += int(after.isdisjoint(base))
                for mode, src in streams.items():
                    frozen = frontier(graph, pred[mode])
                    new = list(pred[mode])
                    new[k] = decode(draft[k], src[n, k], extra=t)[-1]
                    informed = frontier(graph, new)
                    # Matched controls rely on the same revision reader. One
                    # ignores the card, one treats every card as a worked method.
                    cmp[mode + "_ignore"] += int(frozen == base) + int(frozen == after)
                    cmp[mode + "_always"] += int(informed == base) + int(
                        informed == after
                    )
                    cmp[mode + "_with_action"] += int(frozen == base) + int(
                        informed == after
                    )
                    cmp[mode + "_paired"] += int(frozen == base and informed == after)
            rows.append(
                dict(
                    problem=j,
                    session=i,
                    node=k,
                    assumption=int("assumption" in c),
                    dates=times,
                    **cmp,
                    before_last=sum(a.isdisjoint(base) for a in answers[:-1]),
                    same_last_order_conflict=int(
                        any(a.isdisjoint(b) for a in answers[:-1] for b in answers[:-1])
                    ),
                    order_matters=int(len(set(answers)) > 1),
                    order_conflict=int(
                        any(a.isdisjoint(b) for a in answers for b in answers)
                    ),
                    timing_exact_missed=times - max(Counter(answers).values()),
                    timing_single_missed=times - best(answers),
                )
            )
    return rows


def collisions(data, events):
    """Repeated learner worksheet changes at different turns within a session."""
    results = []
    for n, (j, i, s, c, _, _) in enumerate(data):
        initial = opening(c)
        r = Record(initial)
        states = defaultdict(list)
        for t, (teacher, patch) in enumerate(events[n]):
            target = frontier(c["steps"], r.update(teacher, patch))
            states[patch].append((t, target))
        for cases in states.values():
            for pos, (start, first) in enumerate(cases):
                for end, second in cases[pos + 1 :]:
                    if first.isdisjoint(second):
                        results.append(
                            {
                                "problem": j,
                                "session": i,
                                "earlier": start,
                                "later": end,
                                "gap": end - start,
                                "first": " | ".join(
                                    a + " " + b for a, b in sorted(first)
                                ),
                                "second": " | ".join(
                                    a + " " + b for a, b in sorted(second)
                                ),
                            }
                        )
    return results


def schedules(k, left, right):
    """Same pair of materials, same time slots, opposite order."""
    if not 0 <= left < right:
        raise ValueError("Invalid order")
    return tuple(((k, left, b), (k, right, not b)) for b in (True, False))


def exchange_order(data, events, streams):
    """Cross all pairs of slots strictly before the final exchange.
    This also holds fixed the entire bag of words and cumulative teacher support.
    """
    rows = []
    for n, (j, i, s, c, _, _) in enumerate(data):
        graph, draft = c["steps"], opening(c)
        slots = range(len(s.turns) - 1)
        if len(slots) < 2:
            continue
        for k, (_, op, *_) in enumerate(graph):
            if op == "given":
                continue
            targets = [frontier(graph, answer(draft, events[n], k, t)) for t in slots]
            preds = {}
            baseline = {}
            for name, src in streams.items():
                other = [decode(x, src[n, a])[-1] for a, x in enumerate(draft)]
                baseline[name] = frontier(graph, other)
                values = []
                for t in slots:
                    out = other.copy()
                    out[k] = decode(draft[k], src[n, k], extra=t)[-1]
                    values.append(frontier(graph, out))
                preds[name] = values
            # Even an in-sample reader given the complete original transcript,
            # step and ordered cards has one answer per order if dates are lost.
            possibilities = list(combinations(targets, 2))
            cmp = Counter()
            cmp["rank_pair_misses"] = len(possibilities) - max(
                Counter(possibilities).values()
            )
            cmp["rank_move_misses"] = sum(
                len(v) - best(v) for v in zip(*possibilities, strict=True)
            )
            for left, right in combinations(slots, 2):
                a, b = targets[left], targets[right]
                cmp["pairs"] += 1
                cmp["different"] += int(a != b)
                cmp["disjoint"] += int(a.isdisjoint(b))
                for mode, series in preds.items():
                    both = series[left] == a and series[right] == b
                    cmp[mode + "_both"] += int(both)
                    cmp[mode + "_both_disjoint"] += int(both and a.isdisjoint(b))
                    # Strong timing shortcut. Treat a demonstration on the
                    # first card as immediate and on the second as post-session.
                    coarse = series[0] == a and baseline[mode] == b
                    cmp[mode + "_rank"] += int(coarse)
                    cmp[mode + "_rank_disjoint"] += int(coarse and a.isdisjoint(b))
            rows.append(
                dict(
                    problem=j,
                    session=i,
                    node=k,
                    assumption=int("assumption" in c),
                    **cmp,
                )
            )
    return rows
