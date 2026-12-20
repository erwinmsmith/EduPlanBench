"""Build an integrated follow-up lesson and check its mathematical dependencies."""

import argparse
import json
from collections import defaultdict
from itertools import combinations, product
from math import fsum
from pathlib import Path

from construct_audit.dialogue import save

from .access import resource
from .archive_reader import File, match, verify
from .case_file import MODES, Work, annotations, grade, parents, targets
from .fading import evidence, lessons, opening
from .followup_text import digits
from .joint_kt import paired
from .lesson_worker import conditions, digest
from .worksheet import derive


def export_case(s, c, row):
    return {
        "common": {
            "question": s.question,
            "initial_work": s.draft,
            "reference_steps": c["steps"],
            "reference_values": [str(v) for v in derive(c["steps"]).values()],
            "draft_assessment": opening(c),
        },
        "records": s.turns,
        "graph": [(k, sorted(x)) for k, x in parents(c).items()],
        "probes": row["probes"],
    }


def export(bank, source, path):
    cases = [export_case(s, c, row) for j, i, s, c, spec, row in lessons(bank, source)]
    path.mkdir(parents=True, exist_ok=True)
    (path / "inputs.json").write_text(json.dumps(cases, ensure_ascii=False))


def assemble(case, plan, s, probes):
    """Instantiate the worksheet. A changed operand propagates through every
    dependent expression, even across steps that were correct in the draft.
    """
    expressions = {}
    output = {}
    links = parents(case)
    for k, (title, op, *args) in enumerate(case["steps"]):
        deps = [expressions[a] for a in args if isinstance(a, str)]
        changed = any(d[1] for d in deps)
        if k in links:
            kind, t = plan[k]
            if kind not in MODES:
                raise ValueError("No activity")
            citation = kind in ("reuse", "contrast")
            if citation and (type(t) is not int or not 0 <= t < len(s.turns)):
                raise ValueError("Invalid source")
            if not citation and t != -1:
                raise ValueError("Unexpected source")
            changed |= kind != "reuse"
            prompts = {
                "reuse": "Apply your earlier reasoning to the revised inputs."
                if changed
                else "Explain why your previous method works.",
                "transfer": "Try this independent exercise.",
                "check": "Keep the relationship and check the calculation.",
                "model": "Represent the quantities and the relationship before solving.",
                "justify": "Explain the relationship in your own words.",
                "contrast": "Compare your earlier reasoning to your revision. Where did the relationship change?",
            }
            output[k] = {
                "quantity": title,
                "task": prompts[kind],
                "source": s.turns[t][1] if citation else None,
                "exercise": probes[k] if changed else None,
                "inputs": [i[0] for i in deps],
                "changed": changed,
            }
        # Recompute even initially clear intermediate relationships if an
        # upstream value changed. Never inject the old result into a new task.
        expressions[title] = (
            (title, "new" if changed else "original", tuple(i[0] for i in deps)),
            changed,
        )
    return output


def score(case, s, probes, truth, plan):
    links = parents(case)
    results = grade(plan, truth, links)
    invalid = set()
    repaired = {}
    for k, (kind, t) in plan.items():
        cite = kind in ("reuse", "contrast")
        if kind not in MODES or (not 0 <= t < len(s.turns) if cite else t != -1):
            invalid.add(k)
            repaired[k] = ("model", -1)  # only to render the other, unaffected branches
        else:
            repaired[k] = (kind, t)
    pages = assemble(case, repaired, s, probes)
    for k, row in results.items():
        row["invalid"] = int(k in invalid)
        row["ready"] = int(
            row["grounded"]
            and k not in invalid
            and all(results[j]["ready"] for j in links[k])
        )
        row["dependent"] = int(bool(links[k]))
        row["applied"] = int(
            plan[k][0] == "reuse" and pages[k]["changed"] and k not in invalid
        )
    return results


def replay(data, archive):
    rows = [json.loads(line) for line in archive.read_text().splitlines()]
    lookup = {r["key"]: r["answer"] for r in rows}
    if len(rows) != len(lookup) or any(r["model"] != "deepseek-flash" for r in rows):
        raise ValueError("Invalid response set")
    used = set()

    def ask(payload):
        key = digest(payload)
        used.add(key)
        return lookup[key]

    runs = [conditions(export_case(s, c, row), ask) for _, _, s, c, _, row in data]
    if used != set(lookup):
        raise ValueError("Unmatched response set")
    print(
        "Requests", len(rows), "tokens", sum(r["usage"]["total_tokens"] for r in rows)
    )
    return runs


def choices(c, s, run):
    rules = {
        "match": match(c, s.turns),
        "always_transfer": {k: ("transfer", -1) for k in parents(c)},
        "always_reuse": {k: ("reuse", len(s.turns) - 1) for k in parents(c)},
    }
    for name, plan in rules.items():
        yield name, [(k, v, (), False, None) for k, v in plan.items()]
    yield from run.items()


def activity_frontier(c, truth):
    """The next actionable repairs. Defer descendants until every input has
    an independently established solution. A finished branch can advance."""
    links = parents(c)
    clear = {}
    todo = []
    for k, deps in links.items():
        ready = all(clear[j] for j in deps)
        clear[k] = ready and truth[k][0] == "reuse"
        if ready and not clear[k]:
            todo.append((k, truth[k][0]))
    return tuple(todo)


def packet(c, k, coverage, worked):
    if k not in coverage:
        raise ValueError("Missing target")
    return " ".join(
        resource(c, j, worked) for j in sorted(coverage) if c["steps"][j][1] != "given"
    )


def quoted_examples(data, labels):
    """Does pasting an authentic worked example expose a later derivation?"""
    from .followup_text import number

    for j, i, s, c, spec, row in data:
        work = labels[j, i]
        truth = targets(c, spec, row, i, work, "relation")
        values = list(derive(c["steps"]).values())
        links = parents(c)
        for t, shown in enumerate(work):
            for parent in sorted(shown):
                for k, needed in links.items():
                    if parent not in needed:
                        continue
                    yield {
                        "problem": j,
                        "session": i,
                        "turn": t,
                        "parent": parent,
                        "child": k,
                        "gives_solution": int(k in shown),
                        "current_independent": int(
                            t in truth[k][1] and truth[k][0] == "reuse"
                        ),
                        "contains_number": int(
                            number(values[k]) in digits(s.turns[t][1])
                        ),
                    }


def controls(s, c, spec, row, i, anchors, worked_path=False):
    """Pair the order of earlier inquiry and worked example for ALL disputed
    operations. Preserve every transcript, quantity, card and latest exchange.
    A retrieval decision concerns one operation's material log.
    """
    eligible = [k for k in parents(c) if c["steps"][k][1] != "given"]
    agenda = parents(c)
    if not eligible:
        return
    for k in eligible:
        if digits(resource(c, k, False)) != digits(resource(c, k, True)):
            raise ValueError("Mismatched numbers")
    events = evidence(c, spec, row, i, "relation")

    def status(k, when):
        w = Work(opening(c)[k])
        for t, ((shown, changes), marks) in enumerate(
            zip(events, anchors, strict=True)
        ):
            w.observe(
                t, k in shown or t == when, dict(changes).get(k, "keep"), k in marks
            )
        return w.target()

    coverage = {}
    for k, deps in agenda.items():
        coverage[k] = {k}
        if worked_path:
            for parent in deps:
                coverage[k].update(coverage[parent])
    # A full method card names the same upstream operations as its
    # interrogative twin. Both give exactly the same numerical literals.
    for k in eligible:
        for kind in (False, True):
            text = packet(c, k, coverage[k], kind)
            if not text:
                raise ValueError("Missing material")
        if digits(packet(c, k, coverage[k], False)) != digits(
            packet(c, k, coverage[k], True)
        ):
            raise ValueError("Unmatched path")
    unchanged = {k: status(k, None) for k in agenda}
    for a, b in combinations(range(len(s.turns) - 1), 2):
        cases = {}
        for bits in product((0, 1), repeat=len(eligible)):
            truth = unchanged.copy()
            time = dict(zip(eligible, bits, strict=True))
            for k in eligible:
                earliest = min(bit for h, bit in time.items() if k in coverage[h])
                truth[k] = status(k, (a, b)[earliest])
            cases[bits] = activity_frontier(c, truth)
        yield a, b, eligible, cases


def optimal_reads(cases):
    """Exact cost of determining all next repairs. All orientations have
    equal multiplicity. A static reader can stop as soon as the answer is fixed.
    """
    from functools import cache
    from itertools import permutations

    universe = tuple(cases)
    n = len(universe[0])
    if set(universe) != set(product((0, 1), repeat=n)):
        raise ValueError("Incomplete orientation table")

    def determined(rows):
        return len({cases[r] for r in rows}) == 1

    @cache
    def adaptive(rows):
        if determined(rows):
            return 0
        options = []
        for k in range(n):
            parts = [tuple(x for x in rows if x[k] == v) for v in (0, 1)]
            if all(parts):
                options.append(sum(adaptive(group) for group in parts))
        return len(rows) + min(options)

    def cost(order):
        groups = [universe]
        total = 0
        for k in order:
            new = []
            for rows in groups:
                if determined(rows):
                    continue
                total += len(rows)
                new.extend(tuple(x for x in rows if x[k] == v) for v in (0, 1))
            groups = new
        return total

    def skip(order):
        if not order:
            return 0

        def walk(rows):
            if determined(rows):
                return 0
            for k in order:
                # A strong order control skips an audit if it can never
                # change the answer under any remaining completion.
                def flip(x, index=k):
                    return x[:index] + (1 - x[index],) + x[index + 1 :]

                if any(flip(x) in rows and cases[x] != cases[flip(x)] for x in rows):
                    return len(rows) + sum(
                        walk(tuple(x for x in rows if x[k] == v)) for v in (0, 1)
                    )
            raise ValueError("Missing informative dimension")

        return walk(universe)

    orders = list(permutations(range(n)))
    return adaptive(universe), min(map(cost, orders)), min(map(skip, orders))


def audit(data, labels):
    from collections import Counter

    cache = {}
    for j, i, s, c, spec, row in data:
        for whole in (False, True):
            for a, b, goals, cases in controls(s, c, spec, row, i, labels[j, i], whole):
                # Ignore action identities for caching identical partitions.
                labels_seen = {}
                key = tuple(
                    labels_seen.setdefault(y, len(labels_seen)) for y in cases.values()
                )
                if key not in cache:
                    cache[key] = optimal_reads(cases)
                active, fixed, skip = cache[key]
                if active > skip or skip > fixed:
                    raise ValueError("Bad read order")
                yield {
                    "bundle": "path" if whole else "local",
                    "problem": j,
                    "session": i,
                    "first": a,
                    "second": b,
                    "steps": len(goals),
                    "variants": len(cases),
                    "distinct": len(set(cases.values())),
                    "unavoidable": len(cases) - max(Counter(cases.values()).values()),
                    "active": active,
                    "fixed": fixed,
                    "skip": skip,
                }


def crossfit(data, labels, runs, rubric):
    """Hold out all sessions of the current problem, including its source choices."""
    truths = [
        targets(c, spec, row, i, labels[j, i], rubric) for j, i, s, c, spec, row in data
    ]
    combined = [{} for _ in data]
    for view, semantics in [("numbers", False), ("full", True)]:
        files = [File(j, i, c, s.turns, semantics) for j, i, s, c, *_ in data]
        guesses = {
            (j, i, k, view): answer
            for (j, i, *_), run in zip(data, runs, strict=True)
            for k, answer, *_ in run.get(view, ())
        }
        for name, source in [("check", None), ("flash_check", guesses)]:
            if source == {}:
                continue
            checked = verify(files, truths, source, view)
            for result, plan in zip(combined, checked, strict=True):
                result[view + "_" + name] = [
                    (k, v, (), False, None) for k, v in plan.items()
                ]
    return combined


def study(bank, source, out, archive=None):
    data = list(lessons(bank, source))
    labels = annotations(data)
    runs = replay(data, archive) if archive else [{} for _ in data]
    details = []
    summaries = []
    readers = {r: crossfit(data, labels, runs, r) for r in ("relation", "value")}
    for n, (jdata, run) in enumerate(zip(data, runs, strict=True)):
        j, i, s, c, spec, row = jdata
        for rubric in ("relation", "value"):
            truth = targets(c, spec, row, i, labels[j, i], rubric)
            repairs = activity_frontier(c, truth)
            for name, seq in choices(c, s, {**run, **readers[rubric][n]}):
                plan = {k: v for k, v, *_ in seq}
                grades = score(c, s, row["probes"], truth, plan)
                base = {
                    "rubric": rubric,
                    "problem": j,
                    "session": i,
                    "method": name,
                    "assumption": int("assumption" in c),
                }
                reads = set()
                for k, answer, opened, failed, issued in seq:
                    if reads.intersection(opened):
                        raise ValueError("Duplicate reply")
                    if (
                        issued
                        and name != "separate"
                        and not any(g["invalid"] for g in grades.values())
                    ):
                        actual = assemble(c, plan, s, row["probes"])[k]
                        if issued["changed"] != actual["changed"]:
                            raise ValueError("Incompatible materials")
                    reads.update(opened)
                    details.append(
                        dict(
                            **base,
                            step=k,
                            consults=len(opened),
                            seen=len(reads),
                            error=int(failed),
                            **grades[k],
                        )
                    )
                summaries.append(
                    dict(
                        **base,
                        steps=len(grades),
                        available=len(s.turns) - 1,
                        reads=len(reads),
                        prior_text=(
                            len(s.turns) - 1
                            if name
                            in ("full", "separate", "full_check", "full_flash_check")
                            else len(reads)
                        ),
                        actions=int(all(g["correct"] for g in grades.values())),
                        complete=int(all(g["ready"] for g in grades.values())),
                        next_repair=int(activity_frontier(c, plan) == repairs),
                        correct=sum(g["correct"] for g in grades.values()),
                        supported=sum(g["ready"] for g in grades.values()),
                        dependent=sum(g["dependent"] for g in grades.values()),
                        supported_child=sum(
                            g["ready"] * g["dependent"] for g in grades.values()
                        ),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_quotes.csv", list(quoted_examples(data, labels)))
    save(out / "T2_steps.csv", details)
    save(out / "T2_lessons.csv", summaries)
    save(out / "T2_order.csv", list(audit(data, labels)))
    if not archive:
        return
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in summaries:
        for metric in ("correct", "supported", "complete", "next_repair"):
            scale = row["steps"] if metric in ("correct", "supported") else 1
            grouped[row["rubric"], metric][row["method"]][row["problem"]].append(
                row[metric] / scale
            )
    contrasts = []
    for (rubric, metric), values in grouped.items():
        by = {
            name: [fsum(x[p]) / len(x[p]) for p in sorted(x)]
            for name, x in values.items()
        }
        for name in ("full", "active", "search", "full_flash_check"):
            for other, ref in by.items():
                if name != other:
                    contrasts.append(
                        dict(
                            rubric=rubric,
                            metric=metric,
                            method=name,
                            reference=other,
                            problems=len(ref),
                            **paired(by[name], ref),
                        )
                    )
    save(out / "T2_differences.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.bank, args.source, args.out)
    else:
        study(args.bank, args.source, args.out, args.archive)
