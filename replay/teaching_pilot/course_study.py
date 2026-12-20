"""Compare policies on a full calendar, with matched random draws and exact bounds."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.signals import sha

from .course_kt import (
    Course,
    calendar,
    certificate,
    predictive,
    transfer,
    update_axis,
    work,
)
from .joint_kt import paired
from .preparation import calibration


def expect(beliefs, columns):
    return np.einsum("ik,jk->ij", beliefs, columns)


def update(beliefs, e, y):
    weights = beliefs * np.where(y[:, None], e, 1 - e)
    return weights / weights.sum(axis=1, keepdims=True)


def optimum(beliefs, v):
    values = expect(beliefs, v)
    # Canonical order for schedules tied to numerical precision.
    return np.isclose(
        values, values.max(axis=1, keepdims=True), rtol=1e-14, atol=0
    ).argmax(axis=1)


def simulate(c, reps, seed, *, compare_pairs=False):
    """Expected improvement using the sum of posterior values of revisions.
    Under any action, expected suffix value before observing equals its
    conditional expectation after observing plus the intervening test scores.
    """
    prior = c.unit.prior
    schedules, alpha = c.schedules(c.initial)
    if not schedules:
        raise ValueError("No complete schedule")
    root = optimum(prior[None, :], alpha[:, 0])[0]
    base = np.dot(prior, alpha[root, 1] - sum(c.reward)[1])
    rng = np.random.default_rng(seed)
    tape = rng.random((c.unit.questions + c.h, reps))
    dates = [t for t, *_ in c.days]
    n = len(prior)
    mapping = {}

    def advance_plan(d, plans):
        if d in mapping:
            return mapping[d]
        orders = defaultdict(list)
        for i, p in enumerate(plans):
            orders[p[0]].append(i)
        ans = []
        for k, nxt in c.actions(d):
            if not orders[k]:
                continue
            tails = {
                c.signature(sum(nxt), p): j for j, p in enumerate(c.schedules(nxt)[0])
            }
            target = np.full(len(plans), -1)
            for j in orders[k]:
                target[j] = tails[c.signature(sum(nxt), plans[j][1:])]
            ans.append((k, nxt, target))
        mapping[d] = ans
        return ans

    modes = ("rolling", "recent", "no_tests", "past_only", "returned")
    if compare_pairs:
        modes += ("skip_pairs",)
        is_pair = []
        for v in c.unit.visits:
            is_pair.extend(len(axes) == 2 for axes, *_ in v.tests)
            if v.choices:
                is_pair.append(False)

    def run(mode):
        # Controller p, evaluation q. Test scores and actual form parameters
        # enter q only. recent keeps just the new signals and prior exposure.
        p = q = z = np.broadcast_to(prior, (reps, n))
        if mode == "no_tests" and c.unit.solo_start is not None:
            p = np.broadcast_to(c.unit.solo_start, (reps, n))
        step = 0

        def see_test(p, q, z, a, b, u, pos):
            y = u < np.einsum("ij,j->i", q, b)
            return (
                (
                    p
                    if mode in ("no_tests", "past_only")
                    or (mode == "skip_pairs" and is_pair[pos])
                    else update(p, b if mode == "returned" else a, y)
                ),
                update(q, b, y),
                z,
            )

        last_date = max(
            (v.date for v in c.unit.visits if v.tests and v.date < dates[0]), default=-1
        )
        early_dates = [
            v.date for v in c.unit.visits if v.date < dates[0] for _ in v.tests
        ]
        for j, (a, b) in enumerate(c.early):
            if (
                mode == "recent"
                and early_dates[j] == last_date
                and (j == 0 or early_dates[j - 1] != last_date)
            ):
                p = z
            p, q, z = see_test(p, q, z, a, b, tape[step], step)
            step += 1
        frontier = [(c.initial, np.arange(reps), p, q, z, np.full(reps, root))]
        gain = np.full(reps, base)
        changed = np.zeros(reps, dtype=int)
        times = np.full(reps, np.inf)
        for t, (_, _, tests, count) in enumerate(c.days):
            new = []
            for d, idx, p, q, z, previous in frontier:
                plans, values = c.schedules(d)
                current = optimum(p, values[:, 0])
                # Keep the default if another permuted plan is equally good.
                best = np.einsum("ij,ij->i", p, values[current, 0])
                old = np.einsum("ij,ij->i", p, values[previous, 0])
                if mode != "recent":
                    current = np.where(
                        np.isclose(old, best, rtol=1e-14, atol=0), previous, current
                    )
                gain[idx] += np.einsum(
                    "ij,ij->i", q, values[current, 1] - values[previous, 1]
                )
                if mode == "once":
                    spent = current != previous
                    times[idx[spent]] = dates[t]
                    current = np.where(spent, -1, current)
                changed[idx] += current != previous
                if t + 1 == c.h:
                    continue
                for k, nxt, target in advance_plan(d, plans):
                    loc = np.flatnonzero((current >= 0) & (target[current] >= 0))
                    if len(loc) == 0:
                        continue
                    which = idx[loc]
                    a, b, r = (v[loc] for v in (p, q, z))
                    if mode == "recent":
                        a = r
                    for j, (e, f) in enumerate(tests[:count]):
                        a, b, r = see_test(
                            a, b, r, e, f, tape[step + j, which], step + j
                        )
                    item = c.item(d, k)
                    mark = tape[step + count, which] < np.einsum("ij,j->i", b, item)
                    a, b, r = (
                        update_axis(v, k, c.unit.move)
                        for v in (update(a, item, mark), update(b, item, mark), r)
                    )
                    later_dates = [
                        v.date
                        for v in c.unit.visits
                        if dates[t] < v.date < dates[t + 1]
                        for _ in v.tests
                    ]
                    for j, (e, f) in enumerate(tests[count:]):
                        if (
                            mode == "recent"
                            and later_dates[j] == later_dates[-1]
                            and (j == 0 or later_dates[j - 1] != later_dates[-1])
                        ):
                            a = r
                        a, b, r = see_test(
                            a,
                            b,
                            r,
                            e,
                            f,
                            tape[step + count + 1 + j, which],
                            step + count + 1 + j,
                        )
                    new.append((nxt, which, a, b, r, target[current[loc]]))
            frontier = new
            step += len(tests) + 1
        return gain, times, changed

    fixed = np.full(reps, base)
    if (
        c.h == 1
        and not c.early
        and (c.unit.solo_start is None or np.array_equal(c.unit.solo_start, prior))
    ):
        return {
            "locked": fixed,
            "once": fixed,
            **dict.fromkeys(modes, fixed),
        }, np.full(reps, np.inf)
    one, times, _ = run("once")
    return dict(
        locked=fixed,
        once=one,
        **{k: run(k)[0] for k in modes},
    ), times


def learner(units, reps, seed, leaves):
    empirical = []
    exact_value = np.zeros(2)
    extra = 0.0
    introduced = 0
    test_value = np.zeros(2)
    useful = 0
    revisits = 0
    scores = defaultdict(list)
    clocks = []
    cs = []
    covered = []
    slots = []
    for j, u in enumerate(units):
        empirical.extend(predictive(u))
        if not u.slots:
            continue
        c = Course(u)
        cs.append(c)
        informative = bool(c.early or any(x[2] for x in c.days[:-1]))
        useful += int(informative)
        revisits += int(len({v.date for v in u.visits if v.tests}) > 1)
        if work(c) <= leaves:
            covered.append(c)
            a, b = transfer(c)
            exact_value += a - b
            if informative:
                no_tests, _ = transfer(c, observe_tests=False)
                if no_tests[0] > a[0] + 1e-10:
                    raise ArithmeticError("Feedback lost a feasible policy")
                test_value += a - no_tests
            if len(u.tools) > 2:
                extra += a[1] - b[1]
                introduced += 1
        values, times = simulate(c, reps, [seed, j])
        for policy, v in values.items():
            scores[policy].append(v)
        clocks.append(times)
        slots.extend(v.date for v in u.visits if v.choices)
    loss = np.mean(empirical, axis=0)
    row = {
        "questions": len(empirical),
        "entry_brier": loss[0],
        "solo_brier": loss[1],
        "joint_brier": loss[2],
        "past_brier": loss[3],
        "units": len(cs),
        "dates": len(set(slots)),
        "slots": len(slots),
        "scored": sum(c.unit.questions for c in cs),
        "linked": sum(len(c.unit.tools) > 2 for c in cs),
        "covered": len(covered),
    }
    if not cs:
        return row, {}, {}
    rate = 100 / row["scored"]
    # When calendars tie, revise every affected independent component together.
    baseline = np.stack(scores["locked"])
    once = np.stack(scores["once"])
    moments = np.stack(clocks)
    first = np.min(moments, axis=0)
    course = np.where(moments == first, once, baseline)
    aggregate = {k: np.sum(values, axis=0) * rate for k, values in scores.items()}
    aggregate["course_once"] = course.sum(axis=0) * rate
    row.update(
        exact_delta=rate * exact_value[1],
        connected_delta=rate * extra,
        linked_exact=introduced,
        with_feedback=useful,
        repeat_units=revisits,
        test_public=rate * test_value[0],
        test_hidden=rate * test_value[1],
    )
    bounds = {}
    for form, kind in enumerate(("public", "informed")):
        cert = certificate(covered, form)
        if not form and not np.isclose(exact_value[0], cert["local_gap"]):
            raise ArithmeticError("Incorrect public gap")
        bounds[kind] = {k: v * rate if k != "chains" else v for k, v in cert.items()}
    return row, aggregate, bounds


def study(cache, production, raw, fit, out, reps, leaves, solo_prefix=False):
    if reps < 2 or leaves < 0:
        raise ValueError("Invalid numerical settings")
    db, _tags, items, model, samples, index, pairs, pool, bank, solo, frozen = (
        calibration(cache, production, raw, fit)
    )
    details = []
    comparisons = []
    stats = []
    for sample, users in samples.items():
        for form in ("additive", "both"):
            grouped = defaultdict(list)
            for i, uid in enumerate(users):
                units = list(
                    calendar(
                        db[uid],
                        items,
                        model,
                        index,
                        pairs,
                        pool,
                        bank,
                        solo,
                        frozen[form],
                        history=not solo_prefix,
                    )
                )
                common = {
                    "sample": sample,
                    "model": form,
                    "learner": i,
                    "prefix": "solo" if solo_prefix else "joint",
                }
                if not units:
                    details.append(common)
                    continue
                seed = int(sha("course-tapes|" + uid)[:16], 16)
                record, result, bounds = learner(units, reps, seed, leaves)
                row = {**common, **record}
                if result:
                    for name, x in result.items():
                        row[name] = x.mean()
                        grouped[name].append(x)
                    for setting, c in bounds.items():
                        row.update({setting + "_" + k: x for k, x in c.items()})
                details.append(row)
            for policy, x in grouped.items():
                y = np.array(grouped["rolling"])
                delta = y - np.array(x)
                stats.append(
                    dict(
                        sample=sample,
                        model=form,
                        policy=policy,
                        learners=len(x),
                        reps=reps,
                        leaves=leaves,
                        average=np.mean(x),
                        mc_se=delta.mean(axis=0).std(ddof=1) / np.sqrt(reps),
                        **paired(y.mean(axis=1), np.mean(x, axis=1)),
                    )
                )
            for ref in ("no_tests", "past_only"):
                delta = np.array(grouped["returned"]) - np.array(grouped[ref])
                comparisons.append(
                    dict(
                        sample=sample,
                        model=form,
                        policy="returned_minus_" + ref,
                        learners=len(delta),
                        reps=reps,
                        leaves=leaves,
                        average=delta.mean(),
                        mc_se=delta.mean(axis=0).std(ddof=1) / np.sqrt(reps),
                        **paired(delta.mean(axis=1), np.zeros(len(delta))),
                    )
                )
            print(sample, form, len(grouped["rolling"]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    keys = dict.fromkeys((k for row in details for k in row), "")
    save(out / "T3_students.csv", [{**keys, **row} for row in details])
    save(out / "T3_course.csv", stats)
    save(out / "T3_returned.csv", comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reps", type=int, required=True)
    p.add_argument("--leaves", type=int, required=True)
    p.add_argument("--solo-prefix", action="store_true")
    study(**vars(p.parse_args()))
