"""Hindsight comparisons on the same public calendars. Never expose these to actors."""

from functools import cache

from .route_actor import menu, signature
from .workshop_records import check


def precede(order, top, others):
    """Require top before the other available topics, maintaining transitive closure."""
    after = {x: set(xs) for x, xs in order}
    new = set(others) - {top}
    for b in list(new):
        new.update(after.get(b, ()))
    if top in new:
        return None
    if not new:
        return order
    after.setdefault(top, set()).update(new)
    for v in after.values():
        if top in v:
            v.update(new)
    return tuple(sorted((k, tuple(sorted(v))) for k, v in after.items()))


def limits(topic, frames, pools):
    """Max distinct private outcomes, with the actual one-workshop and retry rules.

    All policies may wait, even if a valid application is available. The priority
    planner may choose its best fixed target order using the entire future.
    On a teaching turn it must take the highest currently available public target.
    The within-target choice of evidence, recipients and method remains free.
    """

    @cache
    def actions(t, spent):
        unique = set()
        for option in menu(pools[t], spent, {}, t + 1):
            reservations = set()
            earned = set()
            for x in option["audience"]:
                reservations.add((x["case"], x["target"]))
                a = {
                    "case": x["case"],
                    "turn": x["claim"]["turn"],
                    "card": x["material"],
                }
                hit, _ = check(topic, frames.get(t + 1, ()), a)
                if hit:
                    earned.add(hit.edge)
            # Discard different personal citations only after grading them.
            unique.add(
                (
                    option["lead"]["target"],
                    signature(option["lead"]),
                    frozenset(reservations),
                    frozenset(earned),
                )
            )
        return tuple(unique)

    def optimum(mode):
        @cache
        def solve(t, spent, earned, order):
            if t == len(pools):
                return len(earned)
            choices = actions(t, spent)
            best = solve(t + 1, spent, earned, order)
            available = {k for k, _, _, _ in choices}
            for k, rule, used, hits in choices:
                if mode == "free":
                    restriction = ()
                elif mode == "written":
                    if k != min(available):
                        continue
                    restriction = ()
                elif mode == "priority":
                    restriction = precede(order, k, available)
                    if restriction is None:
                        continue
                else:
                    raise ValueError(mode)
                best = max(best, solve(t + 1, spent | used, earned | hits, restriction))
            return best

        ans = solve(0, frozenset(), frozenset(), ())
        solve.cache_clear()
        return ans

    scores = {m: optimum(m) for m in ("written", "priority", "free")}
    actions.cache_clear()
    if not scores["written"] <= scores["priority"] <= scores["free"]:
        raise AssertionError("Inconsistent maxima")
    return scores
