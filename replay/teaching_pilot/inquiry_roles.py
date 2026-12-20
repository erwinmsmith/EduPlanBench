"""Build and solve paired directions on the same personal dialogue evidence for every policy."""

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .active_questions import topics
from .inquiry import opportunities
from .inquiry_plan import resource
from .inquiry_work import exercise, requests
from .linked_practice import ancestors
from .quantity_return import exchanges
from .reasoning_class import dependencies, sentences
from .reasoning_plan import split

MODES = ("numbers", "stems", "full")


def evidence(topic, case):
    stream = exchanges(case.record, topic.lesson)
    next(stream)
    steps = ancestors(topic.lesson)
    for t, ((q, r), work) in enumerate(zip(case.record.turns, stream, strict=True), 1):
        matched = defaultdict(dict)
        for (j, k), claim in opportunities(case, topic.lesson, t, work, steps).items():
            matched[j][k] = claim
        for j, line in sentences(r).items():
            if len(matched[j]) != 1:
                continue
            k, c = next(iter(matched[j].items()))
            yield t, (q, line), k, c.entry is not None


def build(topic):
    """All unambiguous timestamped pairs, whether or not a scheduling policy found them."""
    edges = set(dependencies(topic.lesson))
    for i, c in enumerate(topic.cases):
        for (s, first, a, _), (t, second, b, stated) in combinations(
            evidence(topic, c), 2
        ):
            if (
                s >= t
                or not stated
                or first[1] == second[1]
                or tuple(sorted((a, b))) not in edges
            ):
                continue
            group = requests(topic.question, topic.lesson, (first, second), a, b)
            if group:
                yield i, (s, t), group


def fit(training):
    y = []
    rows = {mode: [] for mode in MODES}
    for topic in training:
        if topic.bank:
            raise ValueError("Evaluation problem in training")
        for case in topic.cases:
            for t, (q, line), target, _ in evidence(topic, case):
                for k in ancestors(topic.lesson):
                    y.append(k == target)
                    for mode in MODES:
                        rows[mode].append(
                            resource(
                                topic.lesson,
                                k,
                                q,
                                line,
                                t,
                                len(case.steps),
                                mode,
                                topic.question,
                            )
                        )
    return {
        mode: make_pipeline(
            DictVectorizer(),
            LogisticRegression(solver="liblinear", random_state=0, max_iter=1000),
        ).fit(x, y)
        for mode, x in rows.items()
    }


def author(lesson, public, times, end, mode, reader):
    """A controlled-language instruction reader shared by every numerical and text variant."""
    steps = ancestors(lesson)
    candidates = [
        resource(lesson, k, q, line, t, end, mode, public["problem"])
        for t, (q, line) in zip(times, public["discussion"], strict=True)
        for k in steps
    ]
    probabilities = reader.predict_proba(candidates)[:, 1].reshape(2, len(steps))
    scores = {
        (a, b): probabilities[0, steps.index(a)] * probabilities[1, steps.index(b)]
        for p, k in dependencies(lesson)
        for a, b in ((p, k), (k, p))
    }
    binding = max(scores, key=scores.get)
    known = re.search(
        r"Use the checked value for the quantity in the (first|second) response",
        public["instruction"],
    )
    if not known:
        return None
    start = binding[0 if known[1] == "first" else 1]
    task = exercise(lesson, *sorted(binding), start)
    if task is None:
        return None
    record = task.verify()
    return (task.source, task.target, record["setup"], record["value"])


def run(source, bank, out, limit=None, export=False):
    train, test = split(topics(source, bank))
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive prefix")
    readers = fit(train)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (
        gzip.open(out / "T2_roles.jsonl.gz", "wt", encoding="utf-8")
        if export
        else nullcontext()
    ) as f:
        for topic in test[:limit]:
            totals = Counter()
            groups = set()
            for i, times, group in build(topic):
                if len({tuple(sorted(r.instruction.split())) for r in group}) != 1:
                    raise AssertionError("Changed words")
                replies = {mode: [] for mode in MODES}
                for request in group:
                    for mode, reader in readers.items():
                        answer = author(
                            topic.lesson,
                            request.public(),
                            times,
                            len(topic.cases[i].steps),
                            mode,
                            reader,
                        )
                        replies[mode].append(bool(answer and request.submit(*answer)))
                totals["sets"] += 1
                groups.add(i)
                for mode, answers in replies.items():
                    totals[mode] += all(answers)
                if f:
                    f.write(
                        json.dumps(
                            {
                                "unit": topic.unit,
                                "case": i,
                                "times": times,
                                "items": [
                                    {"public": r.public(), "key": r._exercise.verify()}
                                    for r in group
                                ],
                                "passed": replies,
                            }
                        )
                        + "\n"
                    )
            rows.append(
                {
                    "unit": topic.unit,
                    "cases": len(groups),
                    "sets": totals["sets"],
                    **{m: totals[m] if totals["sets"] else "" for m in MODES},
                }
            )
    with (out / "T2_roles.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    available = [r for r in rows if r["sets"]]
    stats = {
        "questions": len(rows),
        "covered": len(available),
        **{k: sum(r[k] for r in available) for k in ("cases", "sets", *MODES)},
    }
    for mode in MODES:
        stats[mode + "_macro"] = (
            sum(r[mode] / r["sets"] for r in available) / len(available)
            if available
            else None
        )
    (out / "T2_roles.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "bank", "out"):
        parser.add_argument(field)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--export", action="store_true", help="Private prompts and keys"
    )
    print(run(**vars(parser.parse_args())))
