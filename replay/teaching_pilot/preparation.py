"""Observed teaching dates and early preparation for the second assessment."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from construct_audit.dialogue import save
from construct_audit.milestones import update
from construct_audit.signals import Plain, boundary, sha

from .crossover import oriented
from .joint_kt import annotation, paired, prefix, table
from .pooled_skills import fit_sparse
from .relay import opening_plans
from .retest import lik, matrices


@dataclass(frozen=True)
class PairLesson:
    abc: tuple
    start: tuple
    ability: float
    intro: tuple
    end: tuple
    duration: int
    source: str
    first_start: tuple = ()
    pre_slots: int = 1
    sizes: tuple = ()


def sequence(records, items, m, tags, index, pairs, solo):
    """All slots and dates come from the same learner. Only prior solo answers
    contribute to the pre-teaching snapshot. Multi-tag marks never train a solo skill.
    """
    p, ability, seed = prefix(records, m, items)
    begin = boundary(records, 150)
    history = []
    previous = {}
    for _, block in groupby(records[seed:], lambda x: x[0]):
        rows = tuple(block)
        if seed >= begin:
            tests = defaultdict(lambda: defaultdict(list))
            for _, q, _, _ in rows:
                if q in pairs:
                    a, b = pairs[q]
                    tests[a][b].append(q)
                    tests[b][a].append(q)
            for a, mapping in tests.items():
                earlier = previous.pop(a, None)
                if len(mapping) != 1:
                    continue
                c, end = next(iter(mapping.items()))
                if earlier and earlier[1] != c:
                    pos, b, first = earlier
                    abc = (a, b, c)
                    middle = history[pos + 1 :]
                    late = [r for r in middle if r[0].intersection((a, c))]
                    solo_dates = len(late)
                    if not late:
                        late = [r for r in middle if r[1].intersection((a, c))]
                    # A mixed task may provide a practice time if no solo date
                    # exists. Preserve every original timetable without extra doses.
                    h = len(late)
                    past = history[:pos]
                    # Prefer all solo opportunities. Keep the old last-only
                    # starting point for exact comparisons on the same windows.
                    dates = [r for r in past if r[0].intersection(abc)] or [
                        r for r in past if r[1].intersection(abc)
                    ]
                    if dates and h:
                        singles, mixed, snapshot, _ = dates[-1]
                        if not solo_dates or not singles.intersection(abc):
                            source = "mixed"
                        elif {a, b} & singles:
                            source = "original"
                        else:
                            source = "c_first"
                        yield PairLesson(
                            abc,
                            tuple(snapshot[k] for k in abc),
                            ability,
                            first,
                            tuple(end),
                            h,
                            source,
                            tuple(dates[0][2][k] for k in abc),
                            len(dates),
                            tuple(sum(r[3][k] for k in abc) or 1 for r in dates)
                            + tuple(sum(r[3][k] for k in (a, c)) or 1 for r in late),
                        )
                previous[a] = (len(history), c, tuple(end))
            singles = {k for _, q, k, _ in rows if q in solo}
            mixed = {
                k for _, q, _, _ in rows if len(tags[q]) > 1 for k in tags[q] if k in p
            }
            # Keep the beginning of a tied timestamp, even if the slot is mixed.
            history.append(
                (
                    singles,
                    mixed,
                    p.copy(),
                    Counter(k for _, q, k, _ in rows if q in solo),
                )
            )
        for _, q, k, y in rows:
            if q in solo:
                p[k] = update(m, index[q], p[k], y)
        seed += len(rows)


def cohorts(db, bank):
    """One evaluation roster and an equal-size development sample by locked hash."""
    dev = []
    roster = []
    for uid in db:
        key = sha("kt4-student|" + uid)
        fold = int(sha("v2-raw-locked|" + uid)[:16], 16) % 5
        if key in bank:
            if fold != 4:
                raise ValueError("Wrong cohort")
            roster.append(uid)
        elif fold == 3:
            dev.append((key, uid))
    if len(roster) != len(bank):
        raise ValueError("Missing roster")
    return {"roster": roster, "development": [u for _, u in sorted(dev)[: len(roster)]]}


def calibration(cache, production, raw, fit):
    def load(key):
        return json.loads((production / "art" / (key + ".json")).read_text())

    with gzip.open(raw) as f:
        tags = annotation(map(json.loads, f))
    with cache.open("rb") as f:
        db = Plain(f).load()
    items, m, report = fit_sparse(db, tags, load("items"), load("pooled"))
    frozen = json.loads(fit.read_text())
    for k, v in frozen.items():
        if not np.allclose(v, report[k]):
            raise ValueError("Refit mismatch")
    if set(report) != set(frozen):
        raise ValueError("Different calibration")
    samples = cohorts(db, {r["key"] for r in load("T3")})
    index = {q: i for i, (_, q) in enumerate(items["items"])}
    pairs = {q: tags[q] for q in index if len(tags[q]) == 2}
    pool = defaultdict(list)
    bank = defaultdict(list)
    solo = set(index) - set(pairs)
    for q in solo:
        pool[tags[q][0]].append(q)
    for q, ks in pairs.items():
        bank[tuple(sorted(ks))].append(q)
    for qs in pool.values():
        qs.sort(key=lambda q: (-items["n"][index[q]], q))
    return db, tags, items, m, samples, index, pairs, pool, bank, solo, frozen


def instruments(lesson, model, items, index, pairs, bank, frozen):
    a, b, c = lesson.abc
    params = np.asarray(frozen[model])

    def emit(q, key, params=params, ability=lesson.ability):
        return oriented(
            pairs[q],
            key,
            table(params, items["rate"][index[q]], ability),
        )

    public = [
        np.mean([emit(q, key) for q in bank[tuple(sorted(key))]], axis=0)
        for key in ((a, b), (a, c))
    ]
    sealed = [
        [emit(q, (a, b)) for q in lesson.intro],
        [emit(q, (a, c)) for q in lesson.end],
    ]
    return public, sealed


def study(cache, production, raw, fit, out):
    db, tags, items, m, samples, index, pairs, pool, bank, solo, frozen = calibration(
        cache, production, raw, fit
    )
    trans = matrices(m["T"][0])
    coverage = []
    stats = []
    combos = []
    for sample, users in samples.items():
        rows = []
        skipped = Counter()
        for uid in users:
            records = db[uid]
            used = {q for _, q, _, _ in records}
            for lesson in sequence(records, items, m, tags, index, pairs, solo):
                a, b, c = lesson.abc
                h = lesson.duration
                tools = tuple(
                    [lik(m["E"][index[q]], bit) for q in pool[k] if q not in used][
                        : h + 1
                    ]
                    for k, bit in ((a, 0), (b, 1), (c, 1))
                )
                if (
                    len(tools[0]) < 2
                    or not tools[1]
                    or not tools[2]
                    or len(tools[0]) + len(tools[2]) <= h
                ):
                    skipped[lesson.source] += 1
                    continue
                scores = {}
                for model in ("additive", "both"):
                    public, sealed = instruments(
                        lesson, model, items, index, pairs, bank, frozen
                    )
                    scores[model] = opening_plans(
                        lesson.start, public, sealed, tools, trans, h, preview=True
                    )
                rows.append((uid, lesson, scores))
        panels = {
            "original": {"original"},
            "solo": {"original", "c_first"},
            "added": {"c_first", "mixed"},
            "mixed": {"mixed"},
            "union": {"original", "c_first", "mixed"},
        }
        for name, kinds in panels.items():
            matched = [x for x in rows if x[1].source in kinds]
            groups = defaultdict(list)
            for uid, lesson, scores in matched:
                groups[uid].append(scores)
            counts = Counter(r.abc for _, r, _ in matched)
            coverage.append(
                {
                    "sample": sample,
                    "panel": name,
                    "roster": len(users),
                    "learners": len(groups),
                    "windows": len(matched),
                    "combinations": len(counts),
                    "multi": sum(r.duration > 1 for _, r, _ in matched),
                    "slots": sum(1 + r.duration for _, r, _ in matched),
                    "unavailable": sum(skipped[k] for k in kinds),
                }
            )
            if name == "union":
                for (a, b, c), n in sorted(counts.items()):
                    combos.append(
                        {"sample": sample, "A": a, "B": b, "C": c, "count": n}
                    )
            if len(groups) < 2:
                continue
            for model in ("additive", "both"):

                def aggregate(method, model=model, groups=groups):
                    return np.array(
                        [
                            np.mean([r[model][method][1:] for r in entries], axis=0)
                            for entries in groups.values()
                        ]
                    )

                full = aggregate("both_goals")
                for method in matched[0][2][model]:
                    x = aggregate(method)
                    actions = [s[model][method][0] for _, _, s in matched]
                    stats.append(
                        dict(
                            sample=sample,
                            panel=name,
                            model=model,
                            strategy=method,
                            learners=len(groups),
                            A=actions.count(0),
                            B=actions.count(1),
                            C=actions.count(2),
                            changed=sum(
                                s[model][method][0] != s[model]["both_goals"][0]
                                for _, _, s in matched
                            ),
                            early=x[:, 0].mean(),
                            late=x[:, 1].mean(),
                            total=x[:, 2].mean(),
                            **paired(full[:, 2], x[:, 2]),
                        )
                    )
        print(sample, coverage[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T3_scope.csv", coverage)
    save(out / "T3_plans.csv", stats)
    save(out / "T3_topics.csv", combos)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "production", "raw", "fit", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
