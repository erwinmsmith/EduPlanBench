"""Rechecking and transferring a specific learning objective across course units."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix

from construct_audit.dialogue import save
from eduplan_v3.clinic.core import syllabus

from .strand_review import (
    PANELS,
    Seminar,
    agendas,
    gather,
    integrate,
    load,
    manifest,
    project,
    rubric,
    views,
)


@dataclass(frozen=True, order=True)
class Choice:
    error: int
    goal: str
    example: int
    probe: int
    stage: str


def calendar(book, spec, history, roots, rates):
    days = tuple(tuple(i for i, y in b) for b in history)
    goals = {g: tuple(src + dst) for g, _, src, dst in spec}
    course = Seminar(days, goals, roots, book.text, rates)
    course.reuse = False
    course.lessons = {g: prompt for g, prompt, src, dst in spec}
    course.chapter = {i: book.rank[i - 1] for i in course.days}
    course.initial = {
        g: tuple(i for i in course.days if i in src) for g, _, src, dst in spec
    }
    course.final = {
        g: tuple(i for i in course.days if i in dst) for g, _, src, dst in spec
    }
    # Structural competition available before any learner grades. This one
    # conservative estimate includes every potential earlier error.
    structural = defaultdict(set)
    for g, src in course.initial.items():
        for k in src:
            for e in src:
                if (
                    course.days[e] >= course.days[k]
                    or course.chapter[e] > course.chapter[k]
                ):
                    continue
                if not any(
                    course.days[a] < course.days[k]
                    and course.days[a] != course.days[e]
                    and course.chapter[a] <= course.chapter[k]
                    for a in src
                ):
                    continue
                for x in course.final[g]:
                    if (
                        course.days[x] > course.days[k]
                        and course.chapter[x] > course.chapter[k]
                    ):
                        structural[x].add(e)
                        structural[k].add(e)
    course.structure = {i: max(1, len(structural[i])) for i in course.days}
    return course


def licensed(c, earlier):
    if not c.reuse:
        return (earlier.goal,)
    return tuple(
        goal
        for goal, src in c.initial.items()
        if all(i in src for i in (earlier.error, earlier.example, earlier.probe))
    )


def candidates(c, w, seen, passed, closed):
    """All routes with a still possible transfer, without consulting any sealed mark."""
    when = c.days
    result = defaultdict(dict)
    for e, r in passed.items():
        if e in closed:
            continue
        for g in licensed(c, r):
            for k in c.final[g]:
                if when[k] >= w and c.chapter[k] > c.chapter[r.probe]:
                    result[e].setdefault(k, []).append(
                        Choice(e, g, r.probe, k, "transfer")
                    )
    for g, src in c.initial.items():
        old = [i for i in src if i in seen]
        later = [
            k
            for k in src
            if when[k] >= w
            and any(
                when[x] > when[k] and c.chapter[x] > c.chapter[k] for x in c.final[g]
            )
        ]
        if not later:
            continue
        for e in old:
            if seen[e] or e in passed or e in closed:
                continue
            for a in reversed(old):
                if not seen[a] or when[a] == when[e]:
                    continue
                for k in later:
                    if max(c.chapter[e], c.chapter[a]) <= c.chapter[k]:
                        result[e].setdefault(k, []).append(Choice(e, g, a, k, "check"))
                # Use the most recent eligible comparison in each goal,
                # including in the delayed-credit control.
                # Keep alternatives if this one is too late in the syllabus.
                if all(c.chapter[a] <= c.chapter[k] for k in later):
                    break
    return result


def valid(c, w, r, passed, closed):
    d = c.days
    if r.error in closed or d.get(r.probe) != w:
        return False
    if r.stage == "transfer":
        prev = passed.get(r.error)
        return (
            prev is not None
            and r.goal in licensed(c, prev)
            and prev.probe == r.example
            and d[r.example] < w
            and r.probe in c.final[r.goal]
            and c.chapter[r.probe] > c.chapter[r.example]
        )
    return (
        r.stage == "check"
        and r.error not in passed
        and r.goal in c.initial
        and all(i in c.initial[r.goal] for i in (r.error, r.example, r.probe))
        and d[r.error] != d[r.example]
        and max(d[r.error], d[r.example]) < w
        and max(c.chapter[r.error], c.chapter[r.example]) <= c.chapter[r.probe]
    )


def extensions(c, r):
    return tuple(
        i
        for i in c.final[r.goal]
        if c.days[i] > c.days[r.probe] and c.chapter[i] > c.chapter[r.probe]
    )


def select(c, w, seen, passed, closed, mode):
    pool = candidates(c, w, seen, passed, closed)
    now = c.calendar[w]
    at = {i: ks for i, ks in pool.items() if any(k in ks for k in now)}

    def rank(r):
        span = len(c.final[r.goal]) if r.stage == "transfer" else len(c.initial[r.goal])
        return (
            r.stage != "transfer",
            span if mode == "scarce" else 0,
            r.error,
            r.goal,
            -c.days[r.example],
            r.example,
        )

    if mode in ("schedule", "structural"):
        # Fixed key for every possible stage, goal, error and slot before
        # grades are revealed. Only discard infeasible or conflicting rows.
        def announced(r):
            src = c.initial[r.goal] if r.stage == "check" else c.final[r.goal]
            options = [i for i in src if c.days[i] > c.days[r.probe]]

            def capacity(i):
                return c.structure[i] if mode == "structural" else 1

            def chance(i):
                if r.stage == "transfer":
                    return c.rate[i]
                later = (
                    x
                    for x in c.final[r.goal]
                    if c.days[x] > c.days[i] and c.chapter[x] > c.chapter[i]
                )
                return c.rate[i] * (
                    1 - prod(1 - c.rate[x] / capacity(x) for x in later)
                )

            return (
                -chance(r.probe) * prod(1 - chance(i) / capacity(i) for i in options),
                r.stage != "transfer",
                r,
            )

        selected = []
        used = set()
        errors = set()
        for r in sorted(
            (r for ks in at.values() for k in now for r in ks.get(k, ())), key=announced
        ):
            if r.error not in errors and r.probe not in used:
                selected.append(r)
                used.add(r.probe)
                errors.add(r.error)
        return selected
    if mode in ("fixed", "scarce"):
        seq = []
        for k in now:
            choices = [r for i, ks in at.items() for r in ks.get(k, ())]
            if choices:
                r = min(choices, key=rank)
                seq.append(r)
                del at[r.error]
        return seq
    if not at:
        return []
    if mode == "shared":
        # Count competing student needs once per prospective assessment.
        # A future slot with d eligible needs is valued under a uniform
        # tie, with no parameter controlling the strength of the penalty.
        demand = Counter()
        for ks in pool.values():
            demand.update(
                set(ks)
                | {
                    k
                    for opts in ks.values()
                    for r in opts
                    if r.stage == "check"
                    for k in extensions(c, r)
                }
            )

        def opportunity(r):
            if r.stage == "transfer":
                return c.rate[r.probe]
            return c.rate[r.probe] * (
                1 - prod(1 - c.rate[k] / demand[k] for k in extensions(c, r))
            )

        weights = np.zeros((len(at), len(now)))
        actions = {}
        for i, ks in enumerate(at.values()):
            rest = prod(
                1 - max(map(opportunity, opts)) / demand[k]
                for k, opts in ks.items()
                if c.days[k] > w
            )
            for j, k in enumerate(now):
                if k not in ks:
                    continue
                r = max(ks[k], key=opportunity)
                actions[i, j] = r
                weights[i, j] = opportunity(r) * rest
        # At identical value prefer making a check to idling. Complete any
        # residual disjoint assignments after the positive-value matching.
        a, b = linear_sum_assignment(weights, maximize=True)
        used = {(i, j) for i, j in zip(a, b, strict=True) if (i, j) in actions}
        for i, j in actions:
            if all(i != u and j != v for u, v in used):
                used.add((i, j))
        return [actions[i, j] for i, j in sorted(used)]
    options = {}
    issues = sorted(at)
    mat = np.zeros((len(issues), len(now)))
    # Local control maximizes expected successful transfers, then estimated
    # successful checks. The horizon rule estimates the marginal chance of
    # completing a route if the current return is used instead of waiting.
    for i, e in enumerate(issues):
        ks = at[e]

        def gain(r):
            if r.stage == "transfer":
                return c.rate[r.probe]
            return c.rate[r.probe] * (1 - prod(1 - c.rate[x] for x in extensions(c, r)))

        future = prod(
            1 - max(map(gain, opts)) for k, opts in ks.items() if c.days[k] > w
        )
        for j, k in enumerate(now):
            if k not in ks:
                continue
            if mode == "local":
                r = ks[k][0]
                value = c.rate[k] + (1 + min(mat.shape) if r.stage == "transfer" else 0)
            elif mode == "horizon":
                r = max(ks[k], key=gain)
                value = gain(r) * future
            else:
                raise ValueError(mode)
            mat[i, j] = value
            options[i, j] = r
    # Unused slots carry zero value.
    rows, cols = linear_sum_assignment(mat, maximize=True)
    return [options[i, j] for i, j in zip(rows, cols, strict=True) if mat[i, j] > 0]


def collision_audit(c, w, seen, passed, closed, pool, context, records):
    """Compare attainable error targets at the same probe, not imputed marks or
    just the one choice a specific heuristic happened to make.
    """
    course, citations, past = context
    old = tuple((i, y) for i, y, day in past if day < w)
    marks = dict(old)
    legacy = tuple(
        any(not marks[i] for i in group if i in marks)
        for _, lesson in citations
        for _, group in lesson
        if group
    )
    latest = tuple((i, seen[i]) for i in c.calendar[w - 1]) if w else ()
    base = (
        course,
        c.calendar,
        w,
        citations,
        latest,
        frozenset(passed.items()),
        frozenset(closed),
    )
    flags = tuple(
        any(i in seen and not seen[i] for i in src) for src in c.initial.values()
    )
    for k in c.calendar[w]:
        options = frozenset(e for e, ks in pool.items() if k in ks)
        if not options:
            continue
        for label, extra in (
            ("legacy", legacy),
            ("roots", old),
            ("roots_goal_flags", (old, flags)),
        ):
            records[label][base, extra, k].append(options)


def summarize_collisions(records):
    result = []
    for label, rows in records.items():
        total = shared = distinct = disjoint = losses = 0
        for cases in rows.values():
            total += len(cases)
            if len(cases) < 2:
                continue
            shared += 1
            distinct += int(len(set(cases)) > 1)
            disjoint += int(
                any(a.isdisjoint(b) for j, a in enumerate(cases) for b in cases[:j])
            )
            hits = Counter(e for choices in cases for e in choices)
            losses += len(cases) - max(hits.values())
        result.append(
            {
                "view": label,
                "queries": total,
                "groups": len(rows),
                "repeated": shared,
                "different": distinct,
                "disjoint": disjoint,
                "min_missed": losses,
            }
        )
    return result


def run(c, history, method, cap="all", agent=None, audit=None):
    if tuple(tuple(i for i, _ in b) for b in history) != c.calendar:
        raise ValueError("Calendar changed")
    seen = {}
    passed = {}
    closed = set()
    tally = Counter(
        checks=0,
        supported=0,
        verified=0,
        transfers=0,
        completed=0,
        conflicts=0,
        competing=0,
        divergent=0,
        disjoint=0,
    )
    for w, pub in enumerate(views(c, history, cap)):
        if not c.calendar[w]:
            continue
        if agent is None:
            for i in seen:
                pub.setdefault(i, int(c.rate[i] >= 0.5))
            chosen = select(c, w, pub, passed, closed, method)
        else:
            chosen = tuple(agent(c, w, dict(pub), dict(passed), frozenset(closed)))
        for key in ("error", "probe"):
            if len({getattr(r, key) for r in chosen}) != len(chosen):
                raise ValueError("Duplicate allocation")
        if any(not valid(c, w, r, passed, closed) for r in chosen):
            raise ValueError("Uncertified chain")
        if method == "shared" and cap == "all":
            pool = candidates(c, w, seen, passed, closed)
            if audit is not None:
                collision_audit(c, w, seen, passed, closed, pool, *audit)
            for k in c.calendar[w]:
                rows = [r for ks in pool.values() for r in ks.get(k, ())]
                tally["conflicts"] += int(len({r.error for r in rows}) > 1)
                tally["competing"] += int(len({r.goal for r in rows}) > 1)
                choices = defaultdict(set)
                for r in rows:
                    if r.stage == "check":
                        choices[r.error].add(frozenset(extensions(c, r)))
                tally["divergent"] += int(any(len(v) > 1 for v in choices.values()))
                tally["disjoint"] += int(
                    any(a.isdisjoint(b) for v in choices.values() for a in v for b in v)
                )
        current = dict(history[w])
        for r in chosen:
            if r.stage == "transfer":
                tally["transfers"] += 1
                if current[r.probe]:
                    closed.add(r.error)
            else:
                tally["checks"] += 1
                if not seen[r.error] and seen[r.example]:
                    tally["supported"] += 1
                    if current[r.probe]:
                        passed[r.error] = r
        seen.update(current)
    tally.update(verified=len(passed), completed=len(closed))
    return tally


def ceiling(c, history):
    """Hindsight packing of complete, actually supported routes. No policy receives it."""
    seen = {}
    routes = set()
    truth = dict(z for b in history for z in b)
    for w, b in enumerate(history):
        if b:
            for e, ks in candidates(c, w, seen, {}, set()).items():
                for k, y in b:
                    if y:
                        for r in ks.get(k, ()):
                            routes.update(
                                (e, k, x) for x in extensions(c, r) if truth[x]
                            )
        seen.update(b)
    if not routes:
        return 0
    rows = {}
    rr = []
    cc = []
    for j, (e, k, x) in enumerate(sorted(routes)):
        for key in (("error", e), ("slot", k), ("slot", x)):
            rr.append(rows.setdefault(key, len(rows)))
            cc.append(j)
    a = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(rows), len(routes))).tocsc()
    result = milp(
        -np.ones(len(routes)),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(a, 0, 1),
        options={"mip_rel_gap": 0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return round(-result.fun)


def study(base, old, out, sources, narrow=False):
    lib, lookup = integrate(load(base, "catalog"))
    tags = rubric(lookup)
    specs = json.loads(Path(__file__).with_name("transfer_goals.json").read_text())
    units = list(agendas(lib, tags))
    positions = {
        g: {int(s): dict(v) for s, v in rows.items()}
        for g, rows in load(old, "placements").items()
    }
    counts = defaultdict(Counter)
    for group in manifest(linked=True):
        for rec in gather(old, lib, tags, positions, group, "streams")[0]:
            counts[rec.course].update((i + 1, y) for i, y in rec.marks().items())
    rates = {
        g: {i: ct[i, 1] / (ct[i, 1] + ct[i, 0]) for i, y in ct}
        for g, ct in counts.items()
    }
    summaries = defaultdict(Counter)
    diffs = defaultdict(Counter)
    audit = defaultdict(Counter)
    collisions = defaultdict(lambda: defaultdict(list))
    for panel, folder in sources.items():
        for group in PANELS[panel]:
            for rec in gather(folder, lib, tags, positions, group, "streams")[0]:
                tasks = [t for u in units if (t := project(rec, u)) is not None]
                if not tasks:
                    continue
                g = rec.course
                book = lib[g]
                spec = specs[book.name]
                if narrow:
                    # Same origin chapter for all three items. No goal receives
                    # support from a different unit before its transfer.
                    groups = []
                    for label, prompt, src, dst in spec:
                        for unit in sorted({book.rank[i - 1] for i in src}):
                            origin = [i for i in src if book.rank[i - 1] == unit]
                            groups.append((f"{label} ({unit})", prompt, origin, dst))
                    spec = groups
                ids = {i for _, _, src, dst in spec for i in src + dst}
                history = tuple(
                    tuple((i + 1, y) for i, y in b.marks if i + 1 in ids)
                    for b in rec.stream
                )
                roots = {
                    i for u in units if u.lesson.course == g for i in u.lesson.past
                }
                c = calendar(book, spec, history, roots, rates[g])
                # Keep the entire old citation map and each already returned
                # root grade, even when a root is outside the new projection.
                citations = tuple(
                    (
                        t.request.module.name,
                        tuple(
                            (r.item, r.earlier)
                            for r in syllabus(t.request, "bridge", waves=t.waves)
                        ),
                    )
                    for t in tasks
                )
                past = tuple(
                    sorted(
                        (i + 1, y, w)
                        for w, b in enumerate(rec.stream)
                        for i, y in b.marks
                        if i + 1 in roots
                    )
                )
                context = (g, citations, past)
                upper = ceiling(c, history)
                scores = {}
                for mode, cap in [
                    ("fixed", "all"),
                    ("scarce", "all"),
                    ("schedule", "all"),
                    ("structural", "all"),
                    ("local", "all"),
                    ("horizon", "all"),
                    ("reuse_schedule", "all"),
                    ("reuse_structural", "all"),
                    ("reuse_shared", "all"),
                    *[("shared", v) for v in ("all", 0, 2, 8, 16, 32, 64)],
                ]:
                    c.reuse = mode.startswith("reuse_")
                    result = run(
                        c,
                        history,
                        mode.removeprefix("reuse_"),
                        cap,
                        audit=(context, collisions)
                        if mode == "shared" and cap == "all"
                        else None,
                    )
                    key = f"{mode}_{cap}"
                    n = result["completed"]
                    assert n <= upper
                    scores[key] = n
                    conflicts = result.pop("conflicts")
                    competing = result.pop("competing")
                    divergent = result.pop("divergent")
                    disjoint = result.pop("disjoint")
                    for label in (panel, "ALL"):
                        summaries[label, key].update(result)
                        summaries[label, key].update(
                            courses=1,
                            upper=upper,
                            reachable=int(upper > 0),
                            any_hit=int(n > 0),
                        )
                        if key == "shared_all":
                            audit[label].update(
                                contested_slots=conflicts,
                                multi_goal_slots=competing,
                                courses_contested=int(conflicts > 0),
                                courses_multi_goal=int(competing > 0),
                                different_paths=divergent,
                                disjoint_paths=disjoint,
                                courses_disjoint=int(disjoint > 0),
                            )
                for key, n in scores.items():
                    diffs[key][panel, rec.owner] += scores["shared_all"] - n
        print(panel, summaries[panel, "shared_all"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T1_collisions.csv", summarize_collisions(collisions))
    save(
        out / "T1_routes.csv",
        [dict(panel=p, method=m, **v) for (p, m), v in summaries.items()],
    )
    save(out / "T1_conflicts.csv", [dict(panel=p, **v) for p, v in audit.items()])
    save(
        out / "T1_students.csv",
        [
            {
                "reference": m,
                "learners": len(v),
                "wins": sum(d > 0 for d in v.values()),
                "ties": sum(d == 0 for d in v.values()),
                "losses": sum(d < 0 for d in v.values()),
            }
            for m, v in diffs.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "old", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("panels", nargs="+")
    p.add_argument("--one-chapter", action="store_true")
    a = p.parse_args()
    study(
        a.base,
        a.old,
        a.out,
        {k: Path(v) for k, v in (s.split("=", 1) for s in a.panels)},
        a.one_chapter,
    )
