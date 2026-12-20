"""Compare updating the plan with updating a learner file while still responding."""

import argparse
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from construct_audit.dialogue import save

from . import claim_reader, turn_reader
from .claim_lesson import hindsight, limited_review, read_claims, unavoidable
from .conference import handout, sequence, tasks
from .fading import evidence, lessons
from .joint_kt import paired


def count(path, answers):
    return sum(a in b for a, b in zip(path, answers, strict=True))


def update(case, readings, log):
    """Schedules indexed by a time (zero means never) and one visible trigger."""
    paths = {
        t: list(sequence(case, readings, refresh=t, help_log=log))
        for t in range(len(readings))
    }
    locked = paths[0]
    fire = next((t for t, x in enumerate(locked) if tasks(x) != tasks(locked[0])), 0)
    paths["change"] = paths[fire]
    return paths


def train_timing(rows):
    """Select the time on reference readings of the other problems only.
    No out-of-fold predictions that trained on the test problem enter this fit.
    Ties prefer no change, then earlier times. A session ending before
    the scheduled refresh keeps the first memory throughout."""
    for row, scores, _ in rows:
        train = [(r, sc) for r, _, sc in rows if r["problem"] != row["problem"]]
        candidates = list(range(max(r["turns"] for r, _ in train))) + ["change"]

        def avg(k, train=train):
            groups = defaultdict(list)
            for r, sc in train:
                groups[r["problem"]].append(sc.get(k, sc[0]) / r["turns"])
            return fmean(fmean(s) for s in groups.values())

        k = max(candidates, key=avg)
        row["learned_time"] = k
        row["learned"] = scores.get(k, scores[0])


def evaluate(data, claims, readers, rubric):
    output = defaultdict(list)
    for j, i, s, c, sp, r in data:
        gold = [[code for _, code in row] for row in claims[j, i]]
        log = (
            None
            if rubric == "claims"
            else [x for x, _ in evidence(c, sp, r, i, "relation")]
        )
        labels = list(sequence(c, gold, help_log=log, reference=True))
        perfect = update(c, gold, log)
        words = readers["words"][j, i]
        numbers = readers["digits"][j, i]
        responses = update(c, words, log)
        policies = {}
        for k in ("words", "digits", "form"):
            policies[k] = list(sequence(c, readers[k][j, i], help_log=log))
        for k, kw in [
            ("latest", {"window": 1}),
            ("previous", {"window": 2}),
            ("hybrid", {"past": numbers}),
        ]:
            policies[k] = list(sequence(c, words, help_log=log, **kw))
        for t, valid in enumerate(labels):
            if len({tasks(x) for x in valid}) != 1:
                raise ArithmeticError("Ambiguous activity list")
            for path in policies.values():
                handout(c, r["probes"], s.turns[: t + 1], path[t])
        expected = [next(iter(v)) for v in labels]
        info = {
            "problem": j,
            "session": i,
            "rubric": rubric,
            "turns": len(labels),
            "stages": sum(any(x.after for x in row) for row in expected),
            "comparisons": sum(
                any(x.compare is not None for x in row) for row in expected
            ),
            "changes": sum(tasks(a) != tasks(b) for a, b in pairwise(expected)),
        }
        for metric in ("valid", "activities"):

            def view(path, metric=metric):
                return list(map(tasks, path)) if metric == "activities" else path

            valid = [{tasks(x)} for x in expected] if metric == "activities" else labels
            forecasts = {k: count(view(p), valid) for k, p in policies.items()}
            static, once = limited_review(view(policies["words"]), valid)
            oracle_static, oracle_once = hindsight(valid)
            timing = {k: count(view(p), valid) for k, p in perfect.items()}
            best = max(timing.values())
            scores = {k: count(view(p), valid) for k, p in responses.items()}
            row = dict(
                **info,
                metric=metric,
                **forecasts,
                static=static,
                once=once,
                oracle_static=oracle_static,
                oracle_once=oracle_once,
                reactive=scores[0],
                first_change=scores["change"],
                reactive_once=max(scores.values()),
                perfect_reactive_once=best,
            )
            output[metric].append((row, scores, timing))
    for rows in output.values():
        train_timing(rows)
        for row, _, _ in rows:
            yield row


def history_depth(data, claims, predictions):
    """Replay every suffix length on every prefix, keeping the same source indices.
    A state rebuilt from a suffix can differ even without an observation collision.
    Count genuine collisions separately. No turn number or learner ID is given."""
    longest = max(len(v) for v in claims.values())
    for j in sorted({j for j, i in claims}):
        cases = [c for key, _, _, c, *_ in data if key == j]
        if any(
            (c["steps"], c["draft"]) != (cases[0]["steps"], cases[0]["draft"])
            for c in cases
        ):
            raise ValueError("Cannot compare different starting conditions")
        for w in range(1, longest + 1):
            student = defaultdict(list)
            exchange = defaultdict(list)
            row = {
                "problem": j,
                "window": w,
                "turns": 0,
                "truncated": 0,
                "valid": 0,
                "activities": 0,
                "perfect_valid": 0,
                "perfect_activities": 0,
            }
            for key, i, s, c, *_ in data:
                if key != j:
                    continue
                lines = claims[j, i]
                gold = [[code for _, code in r] for r in lines]
                options = list(sequence(c, gold, reference=True))
                perfect = sequence(c, gold, window=w)
                pred = sequence(c, predictions[j, i], window=w)
                replies = [tuple(z for z, _ in r) for r in lines]
                pairs = [
                    (turn[0], reply)
                    for turn, reply in zip(s.turns, replies, strict=True)
                ]
                for t, (allowed, a, b) in enumerate(
                    zip(options, perfect, pred, strict=True)
                ):
                    target = tasks(next(iter(allowed)))
                    row["turns"] += 1
                    row["truncated"] += t >= w
                    row["valid"] += b in allowed
                    row["activities"] += tasks(b) == target
                    row["perfect_valid"] += a in allowed
                    row["perfect_activities"] += tasks(a) == target
                    suffix = slice(max(0, t + 1 - w), t + 1)
                    student[tuple(replies[suffix])].append(target)
                    exchange[tuple(pairs[suffix])].append(target)
            yield dict(
                **row,
                student_min=unavoidable(student),
                exchange_min=unavoidable(exchange),
            )


def study(bank, source, out):
    data = list(lessons(bank, source))
    claims = read_claims(data)
    records = []
    effects = []
    depth = []
    for name, module in (("sentence", claim_reader), ("exchange", turn_reader)):
        predictions = {
            mode: module.infer(data, claims, mode)
            for mode in ("words", "digits", "form")
        }
        if name == "sentence":
            depth = list(history_depth(data, claims, predictions["words"]))
        for rubric in ("claims", "relation"):
            rows = list(evaluate(data, claims, predictions, rubric))
            records.extend(dict(reader=name, **row) for row in rows)
            for metric in ("valid", "activities"):
                group = [r for r in rows if r["metric"] == metric]
                for key in (
                    "digits",
                    "form",
                    "latest",
                    "previous",
                    "hybrid",
                    "static",
                    "once",
                    "reactive",
                    "first_change",
                    "learned",
                    "reactive_once",
                    "oracle_once",
                    "perfect_reactive_once",
                ):
                    diff = defaultdict(list)
                    for r in group:
                        diff[r["problem"]].append(
                            100 * (r["words"] - r[key]) / r["turns"]
                        )
                    effects.append(
                        dict(
                            reader=name,
                            rubric=rubric,
                            metric=metric,
                            policy=key,
                            full=sum(r["words"] for r in group),
                            control=sum(r[key] for r in group),
                            **paired([fmean(d) for d in diff.values()], 0.0),
                        )
                    )
    out.mkdir(exist_ok=True, parents=True)
    save(out / "T2_depth.csv", depth)
    save(out / "T2_conference.csv", records)
    save(out / "T2_conference_effects.csv", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
