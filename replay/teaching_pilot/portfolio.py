"""Rolling MOOCCubeX case conferences. Keep the original cohort and its return order."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from construct_audit.dialogue import save
from eduplan_v3.clinic.audit import PANELS
from eduplan_v3.derivation.source import manifest
from eduplan_v3.portfolio.source import load
from eduplan_v3.rounds.audit import gather
from eduplan_v3.seminar.core import agendas, project
from eduplan_v3.transfer.integrated import integrate
from eduplan_v3.unitreview.core import rubric

from .memory import describe, memory_checks, menus, sizes, slots
from .retry import recommend


@dataclass(frozen=True)
class Route:
    problem: int
    example: int
    check: int


@dataclass(frozen=True)
class Course:
    # The calendar lists submitted item IDs, never timestamps or future grades.
    calendar: tuple
    landmarks: tuple
    routes: tuple
    prompts: dict
    titles: dict

    def material(self, r):
        def pair(i, j):
            return self.prompts[tuple(sorted((i, j)))]

        i, j, k = r.problem, r.example, r.check
        dates = {case: w for w, row in enumerate(self.calendar) for case in row}
        role = (
            "review prior error using later example"
            if dates[i] < dates[j]
            else "revisit prior success after a new error"
        )
        return {
            "role": role,
            "error": self.titles[i],
            "example": self.titles[j],
            "compare": pair(i, j),
            "followup": self.titles[k],
            "after_check": self.prompts.get(tuple(sorted((i, k)))) or pair(j, k),
        }


def course(calendar, roots, prompts, titles, both=False, triangle=False):
    when = {i: w for w, b in enumerate(calendar) for i in b}
    if len(when) != sum(map(len, calendar)):
        raise ValueError("Repeated case")
    links = defaultdict(set)
    for i, j in prompts:
        if i in when and j in when:
            links[i].add(j)
            links[j].add(i)
    trips = []
    for i, date in when.items():
        for j in sorted(links[i]):
            if date >= when[j]:
                continue
            for k in sorted(
                (links[i] & links[j]) if triangle else (links[i] | links[j])
            ):
                if when[j] < when[k]:
                    trips.append(Route(i, j, k))
                    if both:
                        trips.append(Route(j, i, k))
    return Course(calendar, tuple(sorted(roots)), tuple(trips), prompts, titles)


def records(
    base, old, folders, panels, train=False, both=False, operation=False, triangle=False
):
    lib, lookup = integrate(load(base, "catalog"))
    tags = rubric(lookup)
    units = list(agendas(lib, tags))
    positions = {
        g: {int(s): dict(v) for s, v in rows.items()}
        for g, rows in load(old, "placements").items()
    }
    roots = defaultdict(set)
    links = defaultdict(dict)
    for unit in units:
        m = unit.lesson
        roots[m.course].update(m.past)
        for r in m.rules + m.contrasts:
            # Never split an AND-premise into single-premise lessons.
            if len(r.parents) == 1:
                edge = tuple(sorted((r.parents[0], r.child)))
                links[m.course].setdefault(edge, r.prompt)
    if operation:
        for g, table in tags.items():
            for i, ti in table.items():
                for j, tj in table.items():
                    if i < j and ti["operation"] and ti["operation"] == tj["operation"]:
                        links[g].setdefault(
                            (i + 1, j + 1),
                            f"比较「{ti['cue']}」与「{tj['cue']}」，分别列出执行的基本操作，说明代价差异。",
                        )
    for panel in panels:
        for group in manifest(linked=True) if train else PANELS[panel]:
            rows, _ = gather(
                old if train else folders[panel], lib, tags, positions, group, "streams"
            )
            for rec in rows:
                tasks = sum(project(rec, u) is not None for u in units)
                if not train and not tasks:
                    continue
                g = rec.course
                history = tuple(
                    tuple((i + 1, y) for i, y in b.marks if i in tags[g])
                    for b in rec.stream
                )
                cal = tuple(tuple(i for i, y in block) for block in history)
                c = course(
                    cal,
                    roots[g],
                    links[g],
                    {i + 1: v["cue"] for i, v in tags[g].items()},
                    both,
                    triangle,
                )
                yield panel, g, (panel, rec.owner), tasks, c, history


def eligible(r, marks):
    return marks.get(r.problem) == 0 and marks.get(r.example) == 1


def match(options):
    """Maximum number of distinct open needs and distinct assessment slots."""
    chosen = {}

    def add(k, checked):
        for r in options[k]:
            i = r.problem
            if i in checked:
                continue
            checked.add(i)
            if i not in chosen or add(chosen[i].check, checked):
                chosen[i] = r
                return True
        return False

    for k in options:
        add(k, set())
    return {r.check: r for r in chosen.values()}


def policy(method, c, marks, latest, closed, now, later, frequencies):
    """A policy sees the published timetable and the permitted summary of past grades."""
    pool = defaultdict(list)
    for r in c.routes:
        if r.check not in later or r.problem in closed:
            continue
        if method == "catalog" or eligible(r, marks):
            pool[r.check].append(r)

    def support(r):
        return frequencies[r.problem, 0] * frequencies[r.example, 1]

    opportunities = defaultdict(set)
    if method in ("fixed_scarcity", "remaining"):
        for r in c.routes:
            if method == "fixed_scarcity" or r.check in later and eligible(r, marks):
                opportunities[r.problem].add(r.check)

    def priority(r):
        return len(opportunities[r.problem]), -support(r), r.problem, r.example

    for k in pool:
        pool[k].sort(key=priority)
    if method == "retry":
        return recommend(c.calendar, pool, now, frequencies)
    if method == "calendar":
        plan = match({k: pool[k] for k in later if k in pool})
        return [plan[k] for k in now if k in plan]
    selected = []
    for k in now:
        available = [
            r for r in pool[k] if all(s.problem != r.problem for s in selected)
        ]
        if available:
            selected.append(available[0])
    return selected


def transcript(c, history, decide, view="full", freq=None):
    """Commit before observing any result in a return. Apply feedback simultaneously."""
    assert tuple(tuple(i for i, y in b) for b in history) == c.calendar
    seen = {}
    latest = {}
    closed = set()
    log = []
    valid = set(c.routes)
    memo = {}
    landmarks = {}
    latest_material = {}
    if isinstance(view, tuple):
        addresses = slots(c, view[1], freq, view[0])
        start = next(addresses, ())
        assert not start
    for w, now in enumerate(c.calendar):
        later = tuple(k for b in c.calendar[w:] for k in b)
        if isinstance(view, tuple):
            # Evict irrevocably. The evaluator's private history supplies no lost mark.
            public = landmarks | memo | latest
            memo = {i: public[i] for i in next(addresses, ())}
        elif view == "full":
            public = dict(seen)
        elif view == "last_material":
            public = landmarks | latest_material
        elif view in ("roots", "latest", "summary"):
            public = {
                i: y for i, y in seen.items() if view == "roots" and i in c.landmarks
            }
            if view == "summary":
                # A compact but lossless transcript of the item outcomes.
                failures = {i for i, y in seen.items() if not y}
                public = {i: int(i not in failures) for i in seen}
            public.update(latest)
        else:
            raise ValueError(view)
        if freq is not None:
            for i in seen:
                public.setdefault(i, int(freq[i, 1] > freq[i, 0]))
        plan = tuple(decide(c, public, dict(latest), frozenset(closed), now, later))
        if len({r.check for r in plan}) != len(plan) or len(
            {r.problem for r in plan}
        ) != len(plan):
            raise ValueError(
                "Only one unaided check per item and open problem in a batch"
            )
        if any(
            r not in valid or r.check not in now or r.problem in closed for r in plan
        ):
            raise ValueError("Unscheduled or repeated check")
        landmarks.update({i: y for i, y in latest.items() if i in c.landmarks})
        latest = dict(history[w])
        if latest:
            latest_material = latest
        for r in plan:
            ok = eligible(r, seen)
            result = latest[r.check]
            if ok and result:
                closed.add(r.problem)
            log.append((r, ok, result))
        seen.update(latest)
    return log


def glimpses(c, history):
    """Structural ambiguity before any policy-specific closures, one probe at a time."""
    seen = {}
    latest = {}
    by = defaultdict(list)
    for r in c.routes:
        by[r.check].append(r)
    for w, block in enumerate(history):
        for k, _ in block:
            if not by[k]:
                continue
            good = frozenset((r.problem, r.example) for r in by[k] if eligible(r, seen))
            if not good:
                continue
            key = (
                c.calendar,
                k,
                tuple((i, seen[i]) for i in c.landmarks if i in seen),
                tuple(sorted(latest.items())),
            )
            yield key, good
        latest = dict(block)
        seen.update(latest)


def ambiguity(groups):
    n = bound = multi = disjoint = conflicts = 0
    for choices in groups.values():
        n += len(choices)
        support = Counter(p for s in choices for p in s)
        high = max(support.values())
        bound += high
        if len(choices) > 1:
            multi += len(choices)
            if high < len(choices):
                conflicts += len(choices)
                disjoint += sum(
                    not a.intersection(b)
                    for i, a in enumerate(choices)
                    for b in choices[i + 1 :]
                )
    return {
        "opportunities": n,
        "shared_input": multi,
        "incompatible": conflicts,
        "disjoint_pairs": disjoint,
        "oracle_summary_bound": bound,
        "unavoidable_misses": n - bound,
    }


def study(base, old, paths, out, panels, both=False, operation=False, triangle=False):
    counts = defaultdict(Counter)
    for _, g, _, _, c, history in records(base, old, {}, ["ref"], True):
        for b in history:
            counts[g].update(b)
    freq = {
        g: {(i, y): v / sum(ct[i, b] for b in (0, 1)) for (i, y), v in ct.items()}
        for g, ct in counts.items()
    }
    groups = defaultdict(list)
    totals = defaultdict(Counter)
    contrasts = defaultdict(Counter)
    memory = []
    states = defaultdict(list)
    witness = None
    tests = []
    for panel, g, uid, n, c, history in records(
        base, old, paths, panels, both=both, operation=operation, triangle=triangle
    ):
        if both:
            memory.append(list(sizes(c)))
            for state, feasible in menus(c, history):
                states[g, state].append(feasible)
        f = Counter(freq[g])
        assert all(f[r.check, 0] + f[r.check, 1] == 1 for r in c.routes)
        for key, options in glimpses(c, history):
            if witness is None and len(options) == 1:
                for r in groups[g, key]:
                    if len(r) == 1 and r.isdisjoint(options):
                        witness = [
                            {
                                "side": side,
                                "earlier_error": c.titles[e],
                                "independent_example": c.titles[a],
                                "next_check": c.titles[key[1]],
                            }
                            for side, choices in zip(
                                ("X", "Y"), (r, options), strict=True
                            )
                            for e, a in choices
                        ]
                        break
            groups[g, key].append(options)
        marks = dict(pair for block in history for pair in block)
        errors = sum(y == 0 for y in marks.values())
        by = defaultdict(list)
        for r in c.routes:
            if eligible(r, marks) and marks[r.check]:
                by[r.check].append(r)
        best = len(match(by))
        results = {}
        methods = [
            ("fixed", "catalog", "full"),
            ("recent", "retry", "latest"),
            ("roots_recent", "retry", "roots"),
            ("last_material", "retry", "last_material"),
            ("fixed_filter", "fixed", "full"),
            ("fixed_scarcity", "fixed_scarcity", "full"),
            ("remaining", "remaining", "full"),
            ("replan", "calendar", "full"),
            ("retry", "retry", "full"),
            ("item_bits", "retry", "summary"),
        ]
        if both:
            methods.extend(
                (f"{rule}_{k}", "retry", (rule, k))
                for rule in ("degree", "uncertainty")
                for k in (1, 2, 4, 8, 16)
            )
        for name, mode, view in methods:

            def decide(*args, mode=mode, f=f):
                return policy(mode, *args, f)

            log = transcript(c, history, decide, view, f)
            hits = sum(ok and y for r, ok, y in log)
            assert hits <= best
            results[name] = (hits, log)
            for label in (panel, "ALL"):
                totals[label, name].update(
                    courses=1,
                    original_lessons=n,
                    with_routes=int(bool(c.routes)),
                    attempts=len(log),
                    supported=sum(ok for _, ok, _ in log),
                    successful=hits,
                    errors=errors,
                    supported_ceiling=best,
                    with_success=int(hits > 0),
                    with_ceiling=int(best > 0),
                    repeated_attempt=sum(ok for _, ok, _ in log)
                    - len({r.problem for r, ok, _ in log if ok}),
                )
        assert results["item_bits"] == results["retry"]
        for other in sorted(results.keys() - {"retry", "fixed", "item_bits"}):
            contrasts[other][uid] += results["retry"][0] - results[other][0]
        tests.append((uid, g))
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "T1_courses.csv",
        [dict(panel=p, policy=m, **v) for (p, m), v in totals.items()],
    )
    save(
        out / "T1_students.csv",
        [
            {
                "reference": k,
                "students": len(d),
                "better": sum(x > 0 for x in d.values()),
                "ties": sum(x == 0 for x in d.values()),
                "worse": sum(x < 0 for x in d.values()),
            }
            for k, d in contrasts.items()
        ],
    )
    save(out / "T1_collision.csv", [ambiguity(groups)])
    if both:
        save(out / "T1_observed.csv", memory_checks(states, groups))
    if witness:
        save(out / "T1_example.csv", witness)
    if both:
        save(
            out / "T1_capacity.csv",
            [
                describe("return", [i for row in memory for i in row]),
                describe("course_peak", [max(r, default=0) for r in memory]),
            ],
        )
    print(len({u for u, _ in tests}), len(tests), ambiguity(groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "old", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("sources", nargs="+", help="Panel=folder")
    p.add_argument("--both", action="store_true")
    p.add_argument("--operation", action="store_true")
    p.add_argument("--triangle", action="store_true")
    args = p.parse_args()
    paths = {k: Path(v) for k, v in (s.split("=", 1) for s in args.sources)}
    study(
        args.base,
        args.old,
        paths,
        args.out,
        tuple(paths),
        args.both,
        args.operation,
        args.triangle,
    )
