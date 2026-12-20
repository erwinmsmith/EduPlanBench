"""Reuse a previous class's directed worked example in a different MathDial problem."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .active_questions import topics
from .calculations import Slot, evaluate, render, replace
from .inquiry_questions import Probe, features, probes, readers
from .inquiry_roles import MODES
from .inquiry_study import POLICIES
from .inquiry_work import exercise, isolate
from .linked_practice import ancestors
from .reasoning_class import dependencies
from .reasoning_plan import split, structure


def template(tree):
    """Parameterize each literal independently, preserving the argument to be taught."""
    if isinstance(tree, Slot):
        return ("input",)
    if not isinstance(tree, tuple):
        return ("constant",)
    op, a, b = tree
    x, y = template(a), template(b)
    if op in ("+", "*") and y < x:
        x, y = y, x
    return op, x, y


def bind(example, target):
    """Apply the example's operators to a new set of quantities."""
    if template(example) != template(target):
        raise ValueError("Incompatible relation or role")
    if not isinstance(example, tuple):
        return target
    op, x, y = example
    _, a, b = target
    if template(x) != template(a):
        if op not in ("+", "*"):
            raise ValueError("Swapped operands")
        a, b = b, a
    return op, bind(x, a), bind(y, b)


def direction(task):
    return task.target < task.source, template(task.relation)


def apply(example, target):
    if direction(example) != direction(target):
        raise ValueError("Different teaching objective")
    tree = bind(example.relation, target.relation)
    if target.source < target.target:
        calculation = replace(tree, {Slot(target.source): target.given})
    else:
        calculation = isolate(tree, Slot(target.target), target.given)
    if calculation is None:
        raise ValueError("Ambiguous reconstruction")
    setup, value = render(calculation), evaluate(calculation)
    if not target.answer(setup, value):
        raise AssertionError("Unverified transfer")
    return {"setup": setup, "value": str(value)}


@dataclass(frozen=True)
class Example:
    unit: str
    shape: tuple
    case: int
    task: object


def publish(topic, work, library):
    """Only a completed, directed link in a previous class supplies a worked example."""
    for link in work["links"]:
        if "directed" not in link:
            continue
        task = exercise(
            topic.lesson, link["input"], link["application"], link["first"]["step"]
        )
        if not task or task.verify() != link["directed"]:
            raise ValueError("Mismatched lesson export")
        example = Example(topic.unit, structure(topic.lesson), link["case"], task)
        library[direction(task)].append(example)


def catalog(topic, library):
    shape = structure(topic.lesson)
    pairs = {}
    for p, k in dependencies(topic.lesson):
        for start in (p, k):
            target = exercise(topic.lesson, p, k, start)
            if not target:
                continue
            # Use the latest already taught example with a different complete derivation.
            for example in reversed(library.get(direction(target), ())):
                if example.unit != topic.unit and example.shape != shape:
                    pairs[start, target.target] = (example, target)
                    break
    return pairs


def pages(actions):
    result = {}
    for t, record in enumerate(actions, 1):
        if not (a := record["action"]):
            continue
        for i, (s, j, move) in a["citations"]:
            if i in record["accepted"] and s == t:
                result.setdefault((i, a["step"]), (s, j, move))
    return result


def propose(pairs, opened, case, time, scores):
    """Two lesson plans made independently of the current answer and scoring labels."""
    available = [
        (a, b) for a, b in pairs if (case, a) in opened and opened[case, a][0] < time
    ]

    def choose(options):
        return max(options, key=lambda ab: scores[ab[1]], default=None)

    return choose(pairs), choose(available)


def predict(topic, models):
    """Predict for every prompt, including turns that will receive no evaluation."""
    steps = ancestors(topic.lesson)
    examples = {}
    for i, case in enumerate(topic.cases):
        prior = topic.question, topic.draft
        for t, (q, r) in enumerate(case.record.turns, 1):
            examples[i, t] = Probe(q, prior, t, len(case.steps))
            prior = (q, r)
    result = {}
    for m in MODES:
        rows = [
            features(topic, k, probe, m) for probe in examples.values() for k in steps
        ]
        prob = models[m].predict_proba(rows)[:, 1].reshape(len(examples), len(steps))
        result[m] = {
            key: dict(zip(steps, values, strict=True))
            for key, values in zip(examples, prob, strict=True)
        }
    return result


def plan(topic, scores, library, work):
    pairs = catalog(topic, library)
    opened = pages(work["actions"])
    outputs = []
    for (i, t), prediction in scores.items():
        general, personal = propose(pairs, opened, i, t, prediction)
        choices = {}
        for name, pair in (("general", general), ("personal", personal)):
            if pair:
                exemplar, task = pairs[pair]
                choices[name] = {
                    "from": exemplar.unit,
                    "source_case": exemplar.case,
                    "example": exemplar.task.verify(),
                    "given": task.source,
                    "target": task.target,
                    "result": apply(exemplar.task, task),
                }
                if name == "personal":
                    choices[name]["page"] = opened[i, task.source]
        outputs.append({"case": i, "time": t, "choices": choices})
    return outputs


def score(topic, proposals):
    hidden = {(i, probe.time): k for i, probe, k in probes(topic)}
    counts = Counter()
    for record in proposals:
        k = hidden.get((record["case"], record["time"]))
        if k is None:
            continue
        record["observed"] = k
        for name, item in record["choices"].items():
            counts[name + "_proposed"] += 1
            counts[name] += item["target"] == k
    return {
        key: counts[key]
        for key in ("general_proposed", "general", "personal_proposed", "personal")
    }


def run(source, bank, out, limit=None, export=False):
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive prefix")
    train, test = split(topics(source, bank))
    models = readers(train)
    out = Path(out)
    libs = {p: defaultdict(list) for p in POLICIES}
    rows = []
    with (
        gzip.open(out / "T2_inquiry.jsonl.gz", "rt", encoding="utf-8") as source_log,
        (
            gzip.open(out / "T2_transfer.jsonl.gz", "wt", encoding="utf-8")
            if export
            else nullcontext()
        ) as dst,
    ):
        for topic in test[:limit]:
            row = {
                "unit": topic.unit,
                "eligible": int(bool(topic.cases)),
                "probes": sum(1 for _ in probes(topic)),
            }
            rows.append(row)
            if not topic.cases:
                continue
            scores = predict(topic, models)
            for policy in POLICIES:
                work = json.loads(next(source_log))
                if work["unit"] != topic.unit or work["policy"] != policy:
                    raise ValueError("Run the matching inquiry export first")
                m = (
                    "stems"
                    if policy == "stem_order"
                    else policy
                    if policy in MODES
                    else "full"
                )
                proposals = plan(topic, scores[m], libs[policy], work)
                summary = score(topic, proposals)
                row.update(
                    {
                        policy + "_" + k: v if row["probes"] else ""
                        for k, v in summary.items()
                    }
                )
                if dst:
                    dst.write(
                        json.dumps(
                            {"unit": topic.unit, "policy": policy, "plans": proposals}
                        )
                        + "\n"
                    )
                publish(topic, work, libs[policy])
    stats = {"questions": len(rows), "probes": sum(r["probes"] for r in rows)}
    for policy in POLICIES:
        stats[policy] = {
            k: sum(r.get(policy + "_" + k) or 0 for r in rows)
            for k in ("general_proposed", "general", "personal_proposed", "personal")
        }
        stats[policy]["questions_with_personal"] = sum(
            bool(r.get(policy + "_personal")) for r in rows
        )
    with (out / "T2_transfer.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    (out / "T2_transfer.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "bank", "out"):
        parser.add_argument(field)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--export", action="store_true", help="Private worked examples and keys"
    )
    print(run(**vars(parser.parse_args())))
