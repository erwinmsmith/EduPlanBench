"""Test whether quantity-level evidence changes what the tutor needs to repair."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from construct_audit.dialogue import save

from .claim_lesson import (
    assignment,
    audit,
    first_change,
    limited_review,
    plan,
    read_claims,
    tasks,
    unavoidable,
)
from .claim_reader import infer
from .fading import evidence, lessons
from .followup_text import digits
from .joint_kt import paired


def study(bank, source, out):
    data = list(lessons(bank, source))
    claims = read_claims(data)
    records = []
    bounds = []
    conflicts = []
    scores = []
    for j in sorted({j for j, i in claims}):
        groups = defaultdict(list)
        texts = defaultdict(list)
        for (problem, i), seq in claims.items():
            if problem == j:
                for turn in seq:
                    for z, code in turn:
                        groups[digits(z)].append(code)
                        texts[z].append(code)
        conflicts.append(
            {
                "problem": j,
                "lines": sum(map(len, groups.values())),
                "numeric_min": unavoidable(groups),
                "text_min": unavoidable(texts),
                "collisions": sum(len(set(v)) > 1 for v in groups.values()),
            }
        )
    for marked in (False, True):
        forecasts = {
            mode: infer(data, claims, mode, marked)
            for mode in ("digits", "form", "words")
        }
        for rubric in ("claims", "given", "relation"):
            for j, i, s, c, sp, r in data:
                lines = claims[j, i]
                help_log = (
                    None
                    if rubric == "claims"
                    else [
                        x
                        for x, _ in evidence(
                            c, sp, r, i, "value" if rubric == "given" else "relation"
                        )
                    ]
                )
                info, target, options = audit(c, lines, help_log)
                if not marked:
                    bounds.append(dict(problem=j, session=i, rubric=rubric, **info))
                for mode in ("digits", "form", "words", "latest", "hybrid"):
                    readings = forecasts[mode if mode in forecasts else "words"][j, i]
                    guess = plan(
                        c,
                        readings,
                        latest=mode == "latest",
                        help_log=help_log,
                        past=forecasts["digits"][j, i] if mode == "hybrid" else None,
                    )
                    guess = list(guess)
                    locked, optimistic = limited_review(guess, options)
                    row = Counter(
                        first_update=sum(
                            p in allowed
                            for p, allowed in zip(
                                first_change(guess), options, strict=True
                            )
                        ),
                        first_activity=sum(
                            p in allowed
                            for p, allowed in zip(
                                first_change(guess, actions_only=True),
                                options,
                                strict=True,
                            )
                        ),
                        locked=locked,
                        one_review=optimistic,
                        line_ok=0,
                        repair_ok=0,
                        errors_found=0,
                        errors_called=0,
                        actions=0,
                        exact=0,
                        valid=0,
                        changes=0,
                        stale=0,
                    )
                    old = None
                    for t, (line, proposed, expected) in enumerate(
                        zip(lines, guess, target, strict=True)
                    ):
                        assignment(c, s.turns[: t + 1], proposed)
                        if mode in forecasts:
                            for (_, label), predicted in zip(
                                line, readings[t], strict=True
                            ):
                                row["line_ok"] += predicted == label
                                row["repair_ok"] += (
                                    predicted == label and label[-1] in "maw"
                                )
                                row["errors_found"] += (
                                    label[-1] in "maw" and predicted[-1] in "maw"
                                )
                                row["errors_called"] += predicted[-1] in "maw"
                        row["actions"] += tasks(proposed) == tasks(expected)
                        row["exact"] += proposed == expected
                        row["valid"] += proposed in options[t]
                        if t and tasks(target[t - 1]) != tasks(expected):
                            row["changes"] += old == tasks(target[t - 1]) and tasks(
                                proposed
                            ) == tasks(expected)
                            row["stale"] += old == tasks(proposed)
                        old = tasks(proposed)
                    if mode not in forecasts:
                        for key in (
                            "line_ok",
                            "repair_ok",
                            "errors_found",
                            "errors_called",
                        ):
                            row[key] = ""
                    records.append(
                        dict(
                            problem=j,
                            session=i,
                            marked=int(marked),
                            policy=mode,
                            rubric=rubric,
                            **info,
                            **row,
                        )
                    )
            ref = {
                (v["problem"], v["session"]): v
                for v in records
                if v["rubric"] == rubric
                and v["marked"] == marked
                and v["policy"] == "words"
            }
            for mode in ("digits", "form", "latest", "hybrid"):
                for metric, total in (
                    ("exact", "turns"),
                    ("valid", "turns"),
                    ("actions", "turns"),
                    ("line_ok", "sentences"),
                    ("changes", "agenda_changes"),
                ):
                    x = defaultdict(list)
                    for row in records:
                        if (
                            row["rubric"] != rubric
                            or row["marked"] != marked
                            or row["policy"] != mode
                            or not row[total]
                            or row[metric] == ""
                        ):
                            continue
                        j, i = row["problem"], row["session"]
                        x[j].append(
                            (ref[j, i][metric] - row[metric]) * 100 / row[total]
                        )
                    if len(x) > 1:
                        scores.append(
                            dict(
                                marked=int(marked),
                                comparison=mode,
                                rubric=rubric,
                                metric=metric,
                                problems=len(x),
                                **paired([fmean(y) for y in x.values()], 0.0),
                            )
                        )
    out.mkdir(exist_ok=True, parents=True)
    for key, rows in [
        ("bounds", bounds),
        ("conflicts", conflicts),
        ("sessions", records),
        ("effects", scores),
    ]:
        save(out / f"T2_claim_{key}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
