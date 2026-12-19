"""Old-cohort fit, sealed learners, contextual memory tests and offline certificates."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from functools import partial
from itertools import combinations
from math import comb
from pathlib import Path

from ..curriculum.audit import csv_file
from ..portfolio.source import load
from ..transfer.integrated import integrate
from ..unitreview.core import chapters, record, rubric
from ..unitreview.materials import guide, teaching_library
from .core import Teacher, measure, replay, simulate
from .orders import Defer, Model, Pairs, ceiling
from .sensitivity import controls, hindsight
from .source import earlier, manifest
from .strands import evaluate_menu, report

METHODS = (
    "syllabus",
    "fixed",
    "adaptive",
    "greedy",
    "fixed_joint",
    "joint",
    "defer",
    "rescan",
    "pair_fixed",
    "pair_adaptive",
    "pair_easy",
    "pair_hard",
    "pair_first",
    "pair_uncertain",
)
CONTROLS = (
    ("fixed", "adaptive"),
    ("syllabus", "adaptive"),
    ("fixed_joint", "joint"),
    ("greedy", "adaptive"),
    ("defer", "adaptive"),
    ("pair_fixed", "pair_adaptive"),
    ("pair_easy", "pair_adaptive"),
    ("pair_hard", "pair_adaptive"),
    ("pair_first", "pair_adaptive"),
    ("pair_uncertain", "pair_adaptive"),
)


def gather(folder, library, labels, positions, name, arm):
    data = load(folder, name)
    enrolled = set()
    rows = []
    for t in data[arm]:
        g = t["graph"]
        if g not in labels:
            continue
        rec = record(name, t, library[g], positions.get(g, {}), ())
        if (rec.owner, g) in enrolled:
            raise ValueError("Repeated course")
        enrolled.add((rec.owner, g))
        rows.append(rec)
    return rows, {k: data["stats"][k] for k in ("sampled", "with_answers")}


def fit(records):
    index = defaultdict(list)
    for rec in records:
        index[rec.course].append(rec.marks())
    return index


def model_for(index, bank):
    g, _, ids = bank
    return Model(
        len(ids),
        [tuple(m[j] for j in ids) for m in index[g] if all(j in m for j in ids)],
    )


def compare(diffs):
    gains = [x for x in diffs if x > 0]
    losses = [x for x in diffs if x < 0]
    n = len(gains) + len(losses)
    # Descriptive only. The same menus and fitted model are shared.
    sign = min(
        1, 2 * sum(comb(n, i) for i in range(min(len(gains), len(losses)) + 1)) / 2**n
    )
    return {
        "gain": float(sum(diffs)),
        "won": len(gains),
        "lost": len(losses),
        "tied": len(diffs) - n,
        "drop_one_min": float(sum(diffs) - max(diffs, default=0)),
        "sign_two_sided": sign,
    }


def select(m, pairs, defer, mode):
    if mode == "defer":
        return defer.choose
    return partial(pairs.choose if mode.startswith("pair_") else m.choose, mode)


def verify(m, pairs, defer, start):
    if not m.total:
        return
    scale = m.total**m.n
    n2 = m.total**2
    if (
        not m.order(start)[0] * scale
        <= defer.optimum(start)[0] * n2
        <= m.marginal(start, m.ids)[0] * n2
    ):
        raise RuntimeError("Inconsistent fixed, deferred or live optimum")
    if pairs.fixed(start)[0] > pairs.solve(start, m.ids)[0]:
        raise RuntimeError("Inconsistent pair optimum")
    f, d, _ = m.certificate(start)
    for policy, x in (("fixed_joint", f), ("joint", d)):
        cost = 0
        for row, c in m.support:
            log = simulate(row, start, partial(m.choose, policy))
            cost += c * measure(start, tuple(y for i, y in log))["links"]
        if cost != x:
            raise RuntimeError("Reference solver and playback disagree")


def witnesses(eps, m, proofs):
    """Match even the assignment roster and last complete grades, without identifiers."""
    by = defaultdict(list)
    full = defaultdict(list)
    for owner, e in eps:
        for i, y, lag in e.old:
            key = (
                e.menu,
                tuple(b.shape for b in e.history),
                e.history[-1],
                e.current.shape,
                i,
            )
            by[key].append((owner, e, y, lag))
            full[e.menu, e.history, e.current.shape, i].append((owner, e, y, lag))
    stats = Counter(
        collisions=0,
        root_conflicts=0,
        strict=0,
        also_same_paper=0,
        depth=0,
        exact_groups=0,
        exact_improvements=0,
    )
    examples = []
    for key, rows in by.items():
        for (u, a, y, lag), (v, b, z, _) in combinations(rows, 2):
            if y == z or u == v:
                continue
            k = 0
            for r, t in zip(reversed(a.history), reversed(b.history), strict=True):
                if r != t:
                    break
                k += 1
            stats.update(collisions=1)
            ay, az = proofs[y], proofs[z]
            if not ay[2] or not az[2] or set(ay[2]) & set(az[2]):
                continue
            stats.update(root_conflicts=1)
            if ay[0] == ay[1] and az[0] == az[1]:
                continue
            stats.update(strict=1, also_same_paper=int(a.current == b.current))
            stats["depth"] = max(stats["depth"], k)
            if not examples or k > examples[0]["shared"]:
                examples = [
                    {
                        "shared": k,
                        "anchor_lag": lag,
                        "anchor": key[-1],
                        "cases": a.menu.cases,
                        "histories": (y, z),
                        "roots": (m.root_costs(y), m.root_costs(z)),
                        "observed": (a.answers, b.answers),
                        "support": m.support,
                        "proof": (ay, az),
                    }
                ]
    # Hindsight upper bound on general fixed planners that can exploit all prior work.
    for rows in full.values():
        if len(rows) > 1:
            empirical = Model(m.n, [e.answers for u, e, h, lag in rows])
            f, d, _ = empirical.certificate(rows[0][2])
            stats.update(exact_groups=1, exact_improvements=int(d > f))
    return stats, examples


def anchored(m, pairs, defer, book, tags, spec, e, anchor, h, methods):
    traces = {}
    for method in methods:
        choose = select(m, pairs, defer, method)
        retire = method.startswith("pair_")
        teacher = Teacher(book, tags, spec, choose, disjoint=retire)
        log = replay(book, tags, spec, e, anchor, teacher, disjoint=retire)
        marks = tuple(a.grade for a in log)
        stats = measure(h, marks)
        expected = stats["pairs" if retire else "links"]
        if expected != sum(
            s.mode in ("apply_then_correct", "revisit_with_example") for s in log
        ):
            raise ValueError("Invalid discussion links")
        stats["matched_operation"] = sum(
            s.mode in ("apply_then_correct", "revisit_with_example")
            and bool(tags[s.proposal.previous]["operation"])
            and tags[s.proposal.previous]["operation"]
            == tags[s.proposal.next_case]["operation"]
            for s in log
        )
        traces[method] = (stats, log)
    return traces


def panel(library, labels, spec, index, records, head, reports, cases, sources):
    banks = defaultdict(list)
    for rec in records:
        for name, e in chapters(library[rec.course], labels[rec.course], rec):
            if name == "cumulative":
                banks[e.bank].append((rec.owner, e))
    controls(banks, sources, head, reports)
    hindsight(banks, index, head, reports)
    totals = {k: Counter() for k in METHODS}
    learners = defaultdict(Counter)
    counts = Counter(
        tasks=0, items=0, errors=0, queries=0, unseen=0, possible=0, one_item=0
    )
    findings = Counter()
    strand_counts = defaultdict(Counter)
    strand_people = defaultdict(Counter)
    seen = defaultdict(list)
    for bank, eps in sorted(banks.items()):
        g, _, ids = bank
        m = model_for(index, bank)
        pairs = Pairs(m)
        defer = Defer(m)
        evaluate_menu(m, pairs, labels[g], eps, strand_counts, strand_people)
        proofs = {y: m.certificate(y) for y in (0, 1)}
        for y in (0, 1):
            verify(m, pairs, defer, y)
        memory, examples = witnesses(eps, m, proofs)
        findings["depth"] = max(findings["depth"], memory.pop("depth"))
        findings.update(memory)
        for example in examples:
            seen["matched"].append(dict(course=library[g].name, **example))
        for owner, e in eps:
            w = Fraction(1, len(e.old))
            counts.update(
                tasks=1,
                items=m.n,
                errors=e.answers.count(0),
                queries=len(e.old),
                unseen=int(not m.total),
                one_item=int(m.n == 1),
            )
            for anchor, h, lag in e.old:
                counts["possible"] += w * ceiling(h, e.answers)
                logs = anchored(
                    m, pairs, defer, library[g], labels[g], spec, e, anchor, h, METHODS
                )
                for method, (metrics, trace) in logs.items():
                    if method.startswith("pair_"):
                        metrics = {
                            "pairs": metrics["pairs"],
                            "matched_operation": metrics["matched_operation"],
                            "repaired": metrics["repaired"],
                        }
                    for metric, value in metrics.items():
                        totals[method][metric] += w * value
                        learners[owner][method, metric] += w * value
                if logs["adaptive"] != logs["rescan"]:
                    raise ValueError("Rescan not equivalent")
                delta = logs["adaptive"][0]["links"] - logs["fixed"][0]["links"]
                if delta:
                    bucket = "gain" if delta > 0 else "loss"
                    if not seen[bucket] or lag > seen[bucket][0]["lag"]:
                        seen[bucket] = [
                            {
                                "course": library[g].name,
                                "anchor": anchor,
                                "mark": h,
                                "lag": lag,
                                "previous_gap": e.gaps[lag - 1],
                                "cases": ids,
                                "grades": e.answers,
                                "support": m.total,
                                "correct": m.ones,
                                "traces": {
                                    k: [asdict(a) for a in logs[k][1]]
                                    for k in (
                                        "fixed",
                                        "greedy",
                                        "adaptive",
                                        "pair_adaptive",
                                    )
                                },
                            }
                        ]
            for name in ("fixed", "adaptive", "fixed_joint", "joint"):
                out = simulate(e.answers, None, partial(m.choose, name))
                totals[name]["no_anchor"] += measure(None, tuple(y for i, y in out))[
                    "links"
                ]
        defer.solve.cache_clear()
    report(strand_counts, strand_people, head, reports)
    cases["_".join(head.values())] = seen
    reports["evidence"].append({**head, **findings})
    for method, v in totals.items():
        if v["repaired"] != counts["errors"]:
            raise ValueError("Missed corrections")
        reports["policies"].append(
            {**head, "method": method, **{k: float(y) for k, y in v.items()}}
        )
    for a, b in CONTROLS:
        key = "pairs" if a.startswith("pair_") else "links"
        diffs = [v[b, key] - v[a, key] for v in learners.values()]
        reports["paired"].append(
            {**head, "baseline": a, "policy": b, "metric": key, **compare(diffs)}
        )
    return {
        **counts,
        "possible": float(counts["possible"]),
        "learners": len(learners),
        "menus": len(banks),
    }


def audit(transfer, folder, out):
    out.mkdir(exist_ok=True, parents=True)
    library, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    teachers = teaching_library(library, labels, load(folder, "lectures"))
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(folder, "placements").items()
    }
    cases = {}
    reports = defaultdict(list)
    names = manifest()
    previous = earlier()
    for arm, label in (("streams", "extended"), ("direct_streams", "direct")):
        rows = {k: gather(folder, library, labels, positions, k, arm) for k in names}
        index = fit([r for k in previous for r in rows[k][0]])
        sources = {k: fit(rows[k][0]) for k in previous}
        for k in names:
            if k in previous:
                continue
            records, stats = rows[k]
            head = {"panel": label, "cohort": k}
            counts = panel(
                teachers, labels, guide(), index, records, head, reports, cases, sources
            )
            reports["coverage"].append({**head, **stats, **counts})
    for name, table in reports.items():
        csv_file(out / (name + ".csv"), table)
    (out / "examples.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for term in ("transfer", "folder", "out"):
        parser.add_argument(term, type=Path)
    options = parser.parse_args()
    audit(options.transfer, options.folder, options.out)
