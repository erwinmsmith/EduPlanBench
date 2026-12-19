"""Paired source and policy audit. The evaluator retains the dated stream, not the planner."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .certificate import Partners, local_possible
from .core import (
    Evidence,
    Workshop,
    annotate,
    graph_prefix,
    merge,
    needs,
    shortest,
    witnesses,
)
from .sequence import run as linked
from .source import bank


def grouped_requests(d):
    return list(d.values())


def audit_one(task, workshop, collisions):
    tid = workshop["tid"]
    materials = workshop["order"]
    env = Workshop(task, materials)
    prefix = graph_prefix(env.graph)
    for action in prefix[:-1]:
        if env.prepare(action) != "progress":
            raise AssertionError("Invalid graph prefix")
    n = len(materials)
    template = tuple(range(n))
    fixed = template + template
    counts = Counter()
    methods = defaultdict(Counter)
    history = []
    latest = {}
    retained = {}
    previous = None
    frozen = None
    all_pairs = set()
    solutions = []
    first_day = {}
    last_day = {}
    delays = []
    conflicts = []
    peers = Partners(n)
    roster = {}
    for date, batch in workshop["series"]:
        delta = env.reveal(
            date,
            {roster.setdefault(w, len(roster)): Evidence(t, a) for w, t, a in batch},
        )
        counts["meetings"] += 1
        old = retained
        latest = merge(latest, delta, latest=True)
        retained = merge(retained, delta)
        history.append(delta)
        replay = {}
        for day in history:
            replay = merge(replay, day)
        if replay != retained:
            raise AssertionError("Invalid compression")
        actual = needs(retained, n)
        # A collision uses an individual's most recent observation. The key has
        # no ID, date or future event. A pair of disjoint valid response sets is
        # an impossibility witness for a deterministic local placement rule.
        for w, e in delta.items():
            key = (tid, workshop["unit"], e.touched, e.anchor)
            state = retained[w].options(n)
            collisions[key].add(state)
            if w in old:
                counts["return"] += 1
                counts["older_needed_status"] += int(bool(e.options(n)) != bool(state))
                counts["older_changes_options"] += int(e.options(n) != state)
                delays.append(
                    (date - first_day[w], date - last_day[w], e.options(n) != state)
                )
            first_day.setdefault(w, date)
            last_day[w] = date
        counts["no_pair_assignments"] += len(retained) - len(actual)
        if previous is not None:
            old_order, old_map, old_requests = previous
            counts["next_updates"] += 1
            counts["changed_roster"] += int(set(old_requests) != set(actual))
            if not env.inspect(old_order, old_map)["valid"]:
                counts["draft_invalidated"] += 1
            broken = [
                w
                for w in old_requests
                if w in delta
                and (w not in actual or not witnesses(old_order, actual[w], old_map[w]))
            ]
            counts["old_pair_lost"] += len(broken)
            counts["old_pair_replaceable"] += sum(w in actual for w in broken)
            counts["old_pair_exhausted"] += sum(w not in actual for w in broken)
            if actual:
                counts["still_active"] += 1
                counts["prior_order_unusable"] += int(
                    len(annotate(old_order, actual)) != len(actual)
                )
        if not actual:
            counts["empty"] += 1
            previous = None
            continue
        peers.observe(date, actual)
        pairs = grouped_requests(actual)
        all_pairs.update(pairs)
        optimum = shortest(n, pairs)
        single = shortest(n, pairs, single=True)
        if frozen is None:
            frozen = optimum
        counts["active"] += 1
        counts["assignments"] += len(actual)
        counts["single_impossible"] += int(single is None)
        counts["min_presentations"] += len(optimum)
        solutions.append((pairs, len(optimum)))
        if single is None:
            for a, b in pairs:
                if a.bit_count() == b.bit_count() == 1 and (b, a) in pairs and a < b:
                    conflicts.append((a.bit_length() - 1, b.bit_length() - 1))
        recent = needs(latest, n)
        daily = needs(delta, n)
        # Fixed schedules receive an advantage: optimal deletion and full ledger.
        # If a fixed sequence cannot serve the whole audience, retain every
        # pair that its original unpruned ordering can actually serve.
        selected = sorted(
            {pos for pair in annotate(fixed, actual).values() for pos in pair}
        )
        local = tuple(fixed[j] for j in selected)
        for method, sequence, requests in [
            ("double_first_fit", local, actual),
            (
                "syllabus_skip",
                shortest(n, pairs, template=template) or template,
                actual,
            ),
            ("double_skip", shortest(n, pairs, template=fixed), actual),
            ("frozen_first", frozen, actual),
            ("today", shortest(n, grouped_requests(daily)), daily),
            ("last_visit", shortest(n, grouped_requests(recent)), recent),
            ("persistent", optimum, actual),
            (
                "full_log",
                shortest(n, grouped_requests(needs(replay, n))),
                needs(replay, n),
            ),
        ]:
            if sequence is None:
                raise AssertionError("Unreachable two-pass fallback")
            handout = annotate(sequence, requests)
            score = env.inspect(sequence, handout)
            m = methods[method]
            m["valid"] += int(score["valid"])
            m["hits"] += score["hits"]
            m["unsupported"] += score["unsupported"]
            if score["valid"]:
                m["presentations"] += len(sequence)
                m["best_length"] += int(len(sequence) == len(optimum))
                m["avoidable"] += len(sequence) - len(optimum)
            if method == "persistent":
                if (
                    env.submit(prefix[-1], sequence, handout)
                    not in ("progress", "retained")
                    or env.state["progress"] != 1
                ):
                    raise AssertionError("Failed original T1 transition")
                previous = sequence, handout, actual
    counts["workshops"] = 1
    counts["learner_workshops"] = len(retained)
    if solutions:
        counts["supported_workshops"] = 1
        counts["repeat_required_workshops"] = int(bool(counts["single_impossible"]))
        # All dates combined. The future-aware plan never drives a policy.
        counts["no_common_permutation"] = int(
            shortest(n, all_pairs, single=True) is None
        )
        hindsight = shortest(n, all_pairs)
        counts["no_static_pair_lookup"] = int(
            not local_possible(n, [pairs for pairs, k in solutions])
        )
        counts["multiple_active_dates"] = int(len(solutions) > 1)
        counts["no_common_optimum"] = int(
            any(len(hindsight) != k for ps, k in solutions)
        )
        for pairs, k in solutions:
            order = shortest(n, pairs, template=hindsight)
            m = methods["hindsight_skip"]
            m["valid"] += 1
            m["hits"] += len(pairs)
            m["best_length"] += int(len(order) == k)
            m["avoidable"] += len(order) - k
            m["presentations"] += len(order)
    peer_counts, witness = peers.results()
    counts.update(peer_counts)
    return counts, methods, delays, conflicts, witness


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=0)
        w.writeheader()
        w.writerows(rows)


def audit(data, tasks):
    totals = Counter()
    methods = defaultdict(Counter)
    goals = defaultdict(Counter)
    delays = []
    collisions = defaultdict(set)
    examples = []
    partner_examples = []
    for w in data["workshops"]:
        tid = w["tid"]
        stats, perf, gaps, conflicts, witness = audit_one(tasks[tid], w, collisions)
        if witness:
            d, e, x, y = witness

            def render(pairs, labels=w["names"]):
                return " | ".join(
                    labels[i] + " → " + labels[j] for i, j in sorted(pairs)
                )

            partner_examples.append(
                {
                    "tid": tid,
                    "topic": tasks[tid]["goal"],
                    "chapter": w["chapter"],
                    "days": e - d,
                    "valid_with_first": render(x),
                    "valid_with_other": render(y),
                }
            )
        totals.update(stats)
        goals[tid].update(stats)
        delays.extend(gaps)
        for method, counter in perf.items():
            methods[method].update(counter)
        for a, b in sorted(set(conflicts)):
            examples.append(
                {
                    "tid": tid,
                    "topic": tasks[tid]["goal"],
                    "course": w["course"],
                    "chapter": w["chapter"],
                    "A": w["names"][a],
                    "B": w["names"][b],
                    "content_A": w["order"][a],
                    "content_B": w["order"][b],
                }
            )
    # Report incompatible same-observation responses, not just changes in a tie-break.
    for states in collisions.values():
        if len(states) < 2:
            continue
        nonempty = [s for s in states if s]
        totals["ambiguous_keys"] += 1
        totals["incompatible_status"] += int(None in states)
        if any(not (a & c and b & d) for a, b in nonempty for c, d in nonempty):
            totals["incompatible_pairs"] += 1
    totals["return_span_days_max"] = max((d[0] for d in delays), default=0)
    totals["return_span_days_median"] = (
        statistics.median([d[0] for d in delays]) if delays else None
    )
    totals["memory_change_span_days_max"] = max(
        (d[0] for d in delays if d[2]), default=0
    )
    totals["source_rows"] = data["rows"]
    totals["original_goals"] = data["goals"]
    totals["linked_goals"] = data["linked_goals"]
    totals["observed_goals"] = len(goals)
    totals["supported_goals"] = sum(bool(g["active"]) for g in goals.values())
    totals["conflict_goals"] = sum(bool(g["single_impossible"]) for g in goals.values())
    return {
        "summary": [dict(totals)],
        "sequence": [linked(data)],
        "policies": [
            dict(method=m, drafts=totals["active"], eligible=totals["assignments"], **r)
            for m, r in methods.items()
        ],
        "goals": [
            dict(
                tid=tid,
                subject=tasks[tid]["public"]["subject"],
                topic=tasks[tid]["goal"],
                **r,
            )
            for tid, r in sorted(goals.items())
        ],
        "conflicts": examples,
        "partners": partner_examples,
        "lags": [
            {"span_days": d[0], "since_previous_days": d[1], "changed": int(d[2])}
            for d in delays
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    tasks = bank()
    for split in (
        "development",
        "check",
        "sealed",
        "development_broad",
        "check_broad",
        "sealed_broad",
    ):
        with gzip.open(args.directory / (split + ".json.gz"), "rt") as f:
            results = audit(json.load(f), tasks)
        for label, rows in results.items():
            write(args.directory / (split + "_" + label + ".csv"), rows)
        print(split, results["summary"][0])


if __name__ == "__main__":
    main()
