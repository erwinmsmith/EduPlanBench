"""Directional practice from original MathDial probes. No synthetic request in this protocol."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .active_questions import topics
from .inquiry_plan import window
from .inquiry_roles import MODES
from .inquiry_work import exercise
from .linked_practice import ancestors
from .reasoning_class import dependencies
from .reasoning_plan import split


@dataclass(frozen=True)
class Probe:
    question: str
    previous: tuple[str, str]
    time: int
    end: int


def probes(topic):
    """Teacher acts select existing probes. The hidden derivation determines the endpoint."""
    for i, case in enumerate(topic.cases):
        previous = (topic.question, topic.draft)
        for t, ((q, r), event) in enumerate(
            zip(case.record.turns, case.steps, strict=True), 1
        ):
            if (
                q.strip()
                and {"focus", "probing"}.intersection(event.roles)
                and "telling" not in event.roles
                and len(event.derived) == 1
            ):
                yield (
                    i,
                    Probe(q, previous, t, len(case.steps)),
                    next(iter(event.derived)),
                )
            previous = (q, r)


def features(topic, k, probe, mode):
    return window(
        topic.lesson,
        k,
        probe.question,
        probe.previous,
        probe.time,
        probe.end,
        mode,
        topic.question,
    )


def readers(training):
    y = []
    rows = {m: [] for m in MODES}
    for topic in training:
        if topic.bank:
            raise ValueError("Bank topic in training")
        for _, probe, target in probes(topic):
            for step in ancestors(topic.lesson):
                y.append(step == target)
                for m in MODES:
                    rows[m].append(features(topic, step, probe, m))
    return {
        m: make_pipeline(
            DictVectorizer(),
            LogisticRegression(solver="liblinear", random_state=0, max_iter=1000),
        ).fit(rows[m], y)
        for m in MODES
    }


def prepare(lesson, problem, probe, reader, mode):
    """Predict over the whole solution before any pairing, with no reply or private labels."""
    steps = ancestors(lesson)
    rows = [
        window(
            lesson,
            k,
            probe.question,
            probe.previous,
            probe.time,
            probe.end,
            mode,
            problem,
        )
        for k in steps
    ]
    p = reader.predict_proba(rows)[:, 1]
    return steps[p.argmax()]


def evaluate(topic, models):
    history = []
    groups = defaultdict(list)
    scores = {m: {"aligned": 0, "both": 0} for m in MODES}
    for i, probe, target in probes(topic):
        guess = {
            m: prepare(topic.lesson, topic.question, probe, models[m], m) for m in MODES
        }
        groups[target].append((probe, guess))
        for m in MODES:
            scores[m]["aligned"] += guess[m] == target
        history.append(
            {
                "case": i,
                "time": probe.time,
                "end": probe.end,
                "previous": probe.previous,
                "question": probe.question,
                "target": target,
                "predicted": guess,
            }
        )
    pairs = edges = 0
    for p, k in dependencies(topic.lesson):
        left, right = groups[p], groups[k]
        if not left or not right:
            continue
        forward = exercise(topic.lesson, p, k, p)
        reverse = exercise(topic.lesson, p, k, k)
        if not reverse:
            continue
        forward.verify()
        reverse.verify()
        edges += 1
        for x, a in left:
            for y, b in right:
                if x == y:
                    continue
                pairs += 1
                for m in MODES:
                    scores[m]["both"] += a[m] == p and b[m] == k
    results = {"probes": len(history), "pairs": pairs, "edges": edges}
    for m in MODES:
        results[m + "_aligned"] = scores[m]["aligned"] if history else ""
        results[m + "_both"] = scores[m]["both"] if pairs else ""
    return results, history


def run(source, bank, out, limit=None, export=False):
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive prefix")
    train, test = split(topics(source, bank))
    models = readers(train)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (
        gzip.open(out / "T2_questions.jsonl.gz", "wt", encoding="utf-8")
        if export
        else nullcontext()
    ) as f:
        for topic in test[:limit]:
            result, history = evaluate(topic, models)
            rows.append({"unit": topic.unit, **result})
            if f and history:
                f.write(
                    json.dumps(
                        {
                            "unit": topic.unit,
                            "problem": topic.question,
                            "reference": topic.solution,
                            "probes": history,
                        }
                    )
                    + "\n"
                )
    with (out / "T2_questions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stats = {
        "questions": len(rows),
        "with_probes": sum(bool(r["probes"]) for r in rows),
        "with_pairs": sum(bool(r["pairs"]) for r in rows),
        "training_probes": sum(1 for t in train for _ in probes(t)),
    }
    for key in rows[0]:
        if key != "unit":
            stats[key] = sum(r[key] or 0 for r in rows)
    for m in MODES:
        for field, den in (("aligned", "probes"), ("both", "pairs")):
            rates = [r[m + "_" + field] / r[den] for r in rows if r[den]]
            stats[m + "_" + field + "_macro"] = (
                sum(rates) / len(rates) if rates else None
            )
    (out / "T2_questions.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "bank", "out"):
        parser.add_argument(field)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--export", action="store_true", help="Private teacher and learner records"
    )
    print(run(**vars(parser.parse_args())))
