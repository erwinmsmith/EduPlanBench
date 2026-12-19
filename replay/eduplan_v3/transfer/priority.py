"""Can one ordering per current case realize every hindsight optimum?"""

import itertools
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter


def observation(context, menu, view):
    if view == "fixed":
        return context.current
    if view == "menu":
        return context.current, menu
    if isinstance(view, int):
        return context.history[-view - 1 :], menu
    if view == "previous":
        return context.history[-2:], menu
    if view == "items":
        return (
            tuple(i for i, y in context.history),
            tuple(sorted(context.demonstrated)),
            menu,
        )
    raise ValueError(view)


def precedes(context, chosen, menu, view="fixed"):
    key = observation(context, menu, view)
    if view != "fixed":
        # Since the exact menu is part of this key, retain one equality.
        return frozenset([(key, chosen, None)]) if len(menu) > 1 else frozenset()
    return frozenset((key, chosen, a) for a in menu if chosen != a)


def minimal(options):
    """Smaller sufficient sets of constraints dominate their supersets."""
    keep = []
    smaller = []
    last = -1
    for rules in sorted(set(options), key=lambda r: (len(r), sorted(r))):
        if len(rules) > last:
            smaller = keep.copy()
            last = len(rules)
        if not any(k < rules for k in smaller):
            keep.append(rules)
    return tuple(keep)


def menu_policy(sets):
    """For an exact menu a decision is one value per visible observation.

    Project out keys used by only one session. Solve the remaining equality
    constraints, then restore each session's compatible local decisions.
    """
    owners = {}
    catalog = []
    for i, options in enumerate(sets):
        pool = []
        for rules in options:
            local = {}
            for key, a, _ in rules:
                if local.setdefault(key, a) != a:
                    break
            else:
                for key in local:
                    owners.setdefault(key, set()).add(i)
                pool.append(local)
        if not pool:
            return None
        catalog.append(pool)

    def unify(blocks, chosen):
        if not blocks:
            return chosen
        first, *rest = sorted(blocks, key=len)
        for opt in first:
            values = {**chosen, **dict(opt)}
            filtered = []
            for block in rest:
                valid = [
                    row for row in block if all(values.get(k, a) == a for k, a in row)
                ]
                if not valid:
                    break
                filtered.append(valid)
            else:
                result = unify(filtered, values)
                if result is not None:
                    return result
        return None

    blocks = []
    for pool in catalog:
        choices = minimal(
            frozenset((k, a) for k, a in o.items() if len(owners[k]) > 1) for o in pool
        )
        if frozenset() not in choices:
            blocks.append(choices)
    result = unify(blocks, {})
    if result is None:
        return None
    for pool in catalog:
        local = next(
            o for o in pool if all(result.get(k, a) == a for k, a in o.items())
        )
        result.update(local)
    return tuple(sorted(result.items()))


def compatible(sets):
    """Pick one sufficient order per record. Resolve cycles by exact search.

    A cycle cannot be present in any valid solution. At least one of its
    edges must be absent from *all* chosen paths. Branch on that missing
    edge instead of enumerating the Cartesian product of full paths.
    """
    groups = tuple(opts for opts in sets if frozenset() not in opts)
    if any(not opts for opts in groups):
        return None

    def solve(blocks):
        sorter = TopologicalSorter()
        for options in blocks:
            for case, a, b in sorted(options[0]):
                sorter.add((case, b), (case, a))
        try:
            return tuple(sorter.static_order())
        except CycleError as exc:
            cycle = exc.args[1]
        for (key, a), (_, b) in itertools.pairwise(cycle):
            edge = key, a, b
            filtered = []
            for options in blocks:
                kept = tuple(o for o in options if edge not in o)
                if not kept:
                    break
                filtered.append(kept)
            else:
                witness = solve(filtered)
                if witness is not None:
                    return witness
        return None

    return solve(groups)


def ranked(witness, view="fixed"):
    position = {entry: i for i, entry in enumerate(witness)}

    def choose(book, ctx, menu):
        return min(
            menu,
            key=lambda a: (
                position.get((observation(ctx, menu, view), a), len(witness)),
                a.example == -1,
                a,
            ),
        )

    return choose


def target_orders(env, branch):
    """All minimal precedence requirements for getting to a paired target."""

    @lru_cache(None)
    def options(state):
        choices = []
        ctx = state.context
        menu = env.book.menu(ctx)
        for a in menu:
            if not branch(state, a).all_paired_target:
                continue
            step = env.advance(state, a)
            now = precedes(ctx, a, menu)
            if step.response.case in env.book.focus:
                choices.append(now)
            else:
                choices.extend(now | suffix for suffix in options(step.following))
        return minimal(choices)

    return options
