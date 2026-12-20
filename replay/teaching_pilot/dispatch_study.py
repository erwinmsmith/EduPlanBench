"""Evaluate consecutive issued lessons against public controls and hindsight bounds."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from construct_audit.dialogue import save

from .archive_reader import match
from .case_file import annotations
from .dispatch import Dispatch, ceilings, grade, initial, inspect_steps, reference
from .dispatch_reader import event_control, fitted
from .dispatch_worker import conditions
from .fading import evidence, lessons
from .followup_text import digits, number
from .joint_kt import paired
from .lesson_edit import export_case
from .lesson_worker import digest
from .marked import policies, shared_work
from .worksheet import derive


def replay(data, archive):
    rows = [json.loads(x) for x in archive.read_text().splitlines()]
    answers = {r["key"]: r["answer"] for r in rows}
    if len(answers) != len(rows) or any(r["model"] != "deepseek-flash" for r in rows):
        raise ValueError("Wrong or repeated response")
    used = set()

    def ask(payload):
        key = digest(payload)
        used.add(key)
        return answers[key]

    runs = [conditions(export_case(s, c, row), ask) for j, i, s, c, spec, row in data]
    if used != set(answers):
        raise ValueError("Unexpected receipts")
    print(
        "Receipts", len(rows), "tokens", sum(r["usage"]["total_tokens"] for r in rows)
    )
    return runs


def controls(s, c):
    start = initial(c)
    yield "unchanged", [start] * len(s.turns)
    for kind in ("transfer", "model", "reuse", "check", "justify"):
        yield (
            "always_" + kind,
            [
                tuple(
                    ("reuse", -1)
                    if a == "reuse"
                    else (kind, t if kind in ("transfer", "reuse") else -1)
                    for a, _ in start
                )
                for t in range(len(s.turns))
            ],
        )
    path = []
    for t in range(len(s.turns)):
        prefix = s.turns[: t + 1]
        guess = match(c, prefix)
        notes = list(start)
        for k, (a, date) in guess.items():
            if a == "transfer":
                key = number(list(derive(c["steps"]).values())[k])
                date = next(n for n, (q, _) in enumerate(prefix) if key in digits(q))
            notes[k] = (a, date)
        path.append(tuple(notes))
    yield "match", path


def differences(rows, ref):
    values = defaultdict(dict)
    for r in rows:
        key = (r["problem"], r["session"])
        values[r["rubric"], r["policy"]][key] = r
    for (rule, policy), x in values.items():
        if ref == policy or (rule, ref) not in values:
            continue
        y = values[rule, ref]
        if x.keys() != y.keys():
            raise ValueError("Different sessions")
        for key, denom in (
            ("correct", "turns"),
            ("grounded", "turns"),
            ("transition", "changes"),
            ("stay", "stable"),
            ("final", None),
            ("complete", None),
            ("complete_grounded", None),
        ):
            grouped = defaultdict(list)
            for j, i in sorted(x):
                a, b = y[j, i], x[j, i]
                count = a[denom] if denom else 1
                if count:
                    grouped[j].append((a[key] - b[key]) / count)
            yield dict(
                rubric=rule,
                reference=ref,
                policy=policy,
                metric=key,
                problems=len(grouped),
                **paired([fmean(g) for g in grouped.values()], 0.0),
            )


def collisions(j, i, c, s, spec, events, examples, path):
    """Only pool exact equality under the specified observation. No fuzzy matching."""
    board = list(c["draft"])
    local = spec["sessions"][i]
    edits = (c if local.get("base") else local)["replies"]
    numbers = []
    for t, (patch, (q, y)) in enumerate(zip(edits, s.turns, strict=True)):
        for k, v in patch.items():
            board[int(k)] = v
        raw = json.dumps(board, sort_keys=True)
        latest = json.dumps(patch, sort_keys=True)
        marks = latest, events[t][0], frozenset(examples[t])
        numbers.append((digits(q), digits(y)))
        signals = {
            "claims": raw,
            "claims_date": (raw, t),
            "claims_patch": (raw, latest),
            "claims_exchange": (raw, marks),
            "latest_pair": (t, q, y),
            "numbers": tuple(numbers),
            "exchange_labels": marks,
            "labels_prior_tasks": (marks, path[t]),
        }
        if t + 1 == len(s.turns):
            signals["final_claims"] = raw
        for key, value in signals.items():
            yield (key, j, value), (i, path[t + 1])


def ambiguity(views, rule):
    for (view, problem), groups in views.items():
        conflicts = 0
        distinct = 0
        misses = 0
        for g in groups.values():
            counts = Counter(sheet for _, sheet in g)
            misses += len(g) - max(counts.values())
            if len(counts) > 1:
                conflicts += 1
                distinct += int(len({s for s, _ in g}) > 1)
        yield {
            "problem": problem,
            "rubric": rule,
            "view": view,
            "groups": len(groups),
            "turns": sum(map(len, groups.values())),
            "conflicts": conflicts,
            "across_sessions": distinct,
            "minimum_errors": misses,
        }


def study(bank, source, out, archive=None, exchanges=None):
    data = list(lessons(bank, source))
    authored = annotations(data)
    runs = replay(data, archive) if archive else [{} for _ in data]
    if exchanges:
        for r, pol in zip(runs, event_control(data, exchanges), strict=True):
            r.update(pol)
    details = []
    ceiling = []
    lookup = []
    matched = []
    for rule in ("relation", "value"):
        labels = {}
        views = defaultdict(lambda: defaultdict(list))
        for j, i, s, c, spec, row in data:
            events = evidence(c, spec, row, i, rule)
            gold = list(reference(c, events, authored[j, i]))
            labels[j, i] = gold
            path = [inspect_steps(c, x)[0] for x in [initial(c), *gold]]
            ceiling.append(
                dict(
                    problem=j,
                    session=i,
                    rubric=rule,
                    assumption=int("assumption" in c),
                    **ceilings(path),
                )
            )
            for (key, problem, value), entry in collisions(
                j, i, c, s, spec, events, authored[j, i], path
            ):
                views[key, problem][value].append(entry)
        lookup.extend(ambiguity(views, rule))
        for mode in ("full", "latest", "numbers", "hybrid"):
            for r, path in zip(runs, fitted(data, labels, mode), strict=True):
                r["fit_" + mode] = path
        for r, paths in zip(runs, policies(data, authored, rule), strict=True):
            r.update(paths)
        records = {}
        for (j, i, s, c, spec, row), run in zip(data, runs, strict=True):
            for name, seq in {**dict(controls(s, c)), **run}.items():
                lesson = Dispatch(s, c, row)
                for notes in seq:
                    lesson.submit(notes)
                for t in range(len(s.turns)):
                    lesson.handoff(t)
                    actual = inspect_steps(c, labels[j, i][t])[0]
                    _, issued, _, invalid = lesson.log[t]
                    records.setdefault((j, i, t), (actual, {}))[1][name] = (
                        None if invalid else issued
                    )
                score = grade(lesson, labels[j, i])
                details.append(
                    dict(
                        problem=j,
                        session=i,
                        rubric=rule,
                        assumption=int("assumption" in c),
                        policy=name,
                        **score,
                        stable=score["turns"] - score["changes"],
                    )
                )
        matched.extend(shared_work(data, records, rule))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_same_work.csv", matched)
    save(out / "T2_dispatch.csv", details)
    save(out / "T2_observations.csv", lookup)
    save(out / "T2_dispatch_bounds.csv", ceiling)
    save(
        out / "T2_dispatch_effects.csv",
        [
            r
            for ref in (
                "full",
                "linked",
                "match",
                "fit_full",
                "event_full_trace",
                "marked_full",
            )
            for r in differences(details, ref)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--exchanges", type=Path)
    study(**vars(p.parse_args()))
