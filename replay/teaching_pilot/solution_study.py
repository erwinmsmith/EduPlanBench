"""Same-question MathDial workshops. Each record keeps its own student endpoint."""

import argparse
import gzip
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from .board_language import redact
from .board_plan import drafting
from .calculations import (
    Calculation,
    Lesson,
    Slot,
    clean,
    compile_lesson,
    equations,
    evaluate,
    literal,
)
from .consult_actor import remote_run
from .repair_stream import Transcript, transcripts
from .solution_session import play
from .workshop_actor import Receipts, dump


@dataclass(frozen=True)
class Member:
    record: Transcript


@dataclass(frozen=True)
class Group:
    unit: str
    question: str
    draft: str
    lesson: Lesson
    cases: tuple
    raw_count: int
    parsed: str


def reference(question, answer):
    """Keep valid original equations. Handle conventional mathematical notation in prose."""
    ref = compile_lesson(question, answer)
    if ref.final >= 0:
        return ref, "original"
    text = re.sub(r"(?<=\d) (?=\d{3}(?:\D|$))", "", answer)
    text = re.sub(r"(?<=\d)(?:kg|km|cm|mm|m|A)\b", "", text)
    text = re.sub(r"(?<=\d)\s+times(?=\s*[.]|\s*$)", "", text, flags=re.MULTILINE)
    text = re.sub(
        r"(?<=\d)\s+(?:equals|is equal to)\s+(?=[.$\d])",
        " = ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"=\s*=", "=", text)
    text = re.sub(r"\b(an?|the)\b", " ", text, flags=re.IGNORECASE)
    # In arithmetic prose, “add ... to ...” can join two explicit sums.
    text = re.sub(r"(?im)\badd ([^=\n]+?)\bto\b(?=[^=\n]*=)", r"add \1 + ", text)
    text = re.sub(r"(?m)^([^\d\n:]+\s*\d+):(?=\d)", r"\1: ", text)
    text = re.sub(r"(?<=\d)\((?=\.\d)", "*(", text)
    parsed = compile_lesson(question, text)
    if parsed.final >= 0:
        return parsed, "notation"
    # If the source switches units at the final line, keep the conversion explicit.
    try:
        target = literal(
            clean(answer.splitlines()[-1].strip().removeprefix("####").strip())
        )
    except (ValueError, ArithmeticError):
        return ref, "unresolved"
    if parsed.nodes:
        last = len(parsed.nodes) - 1
        explanation = " ".join(answer.splitlines()[:-1]).casefold()
        amount = parsed.nodes[last].stated

        def finish(tree, parents, why):
            if evaluate(tree, parsed.run()) != target:
                return None
            return Lesson(
                parsed.nodes + (Calculation(tree, target, why),),
                parsed.parents + (parents,),
                last + 1,
            )

        if ("cents" in question.lower() and "$" in answer) or (
            "percent" in question.lower() and "%" in answer
        ):
            converted = finish(
                ("*", Slot(last), literal("100")),
                (last,),
                "Convert the stated amount to hundredths",
            )
            if converted:
                return converted, "unit"
        # Per-member weight and a stated total across a pair.
        pair = re.search(r"\bper (hand|foot|ear|eye|arm|leg)\b", question.casefold())
        if (
            pair
            and pair[0] in explanation
            and "total" in question.casefold()
            and "total" in explanation
        ):
            converted = finish(
                ("*", Slot(last), literal("2")),
                (last,),
                f"Total for both members of the pair, {pair[0]}",
            )
            if converted:
                return converted, "pair"
        # A fractional subtotal on the right of '=' can be the entire divisor
        # of the next line. Prove both equations before binding that fraction.
        lines = text.strip().splitlines()
        if len(lines) >= 3 and "=" in lines[-2] and "=" in lines[-3]:
            lhs, _, rhs = clean(lines[-3]).rpartition("=")
            ratio = re.fullmatch(r"\s*(\d+)/(\d+)\s*", rhs)
            if ratio and int(ratio[2]):
                fraction = literal(ratio[1]) / literal(ratio[2])
                first = list(equations(lhs.split(":")[-1].strip() + " = 0"))
                follow = clean(lines[-2]).split(":")[-1].strip()
                follow = re.fullmatch(
                    r"([.\d]+)\s*/\s*" + re.escape(rhs.strip()) + r"\s*=\s*([.\d]+)",
                    follow,
                )
                if (
                    follow
                    and fraction
                    and len(first) == 1
                    and evaluate(first[0].tree) == fraction
                    and literal(follow[1]) == amount
                    and literal(follow[2]) == target
                    and amount / fraction == target
                ):
                    ratio_node = Calculation(first[0].tree, fraction, lines[-3])
                    final = Calculation(
                        ("/", Slot(last), Slot(last + 1)), target, lines[-2]
                    )
                    return Lesson(
                        parsed.nodes + (ratio_node, final),
                        parsed.parents + ((), (last, last + 1)),
                        last + 2,
                    ), "fraction"
        # The source must explicitly state numerator, denominator and rate.
        rate = re.search(
            r"(\d+(?:\.\d+)?) (\w+?)s? per (\w+)\b[^.\n]*?\b(\d+(?:\.\d+)?) \2s? in (\d+(?:\.\d+)?) \3s?\b",
            explanation,
        )
        if (
            rate
            and last
            and amount
            and literal(rate[1]) == target
            and literal(rate[4]) == parsed.nodes[last - 1].stated
            and literal(rate[5]) == amount
        ):
            converted = finish(
                ("/", Slot(last - 1), Slot(last)), (last - 1, last), rate[0]
            )
            if converted:
                return converted, "rate"
    return ref, "unresolved"


def material(source, bank):
    with open(bank) as f:
        required = [json.loads(line)["unit"] for line in f]
    if len(required) != len(set(required)):
        raise ValueError("Repeated question in bank")
    grouped = {}
    for rec in transcripts(source, bank):
        if not rec.bank:
            continue
        rows = grouped.setdefault(rec.unit, [])
        if rows and (rec.problem, rec.draft, rec.answer) != (
            rows[0].problem,
            rows[0].draft,
            rows[0].answer,
        ):
            raise ValueError("Incompatible records for a shared draft")
        rows.append(rec)
    if set(required) != set(grouped):
        raise ValueError("Missing original question")
    result = []
    for unit, rows in grouped.items():
        head = rows[0]
        lesson, method = reference(head.problem, head.answer)
        cases = tuple(Member(r) for r in rows if r.turns)
        result.append(
            Group(unit, head.problem, head.draft, lesson, cases, len(rows), method)
        )
    return result


def curriculum(lesson):
    """Public exercise catalog compiled before reading any dialogue.

    The calculator knows the textbook relations. The selector sees masked
    captions and links. Do not put worked answers into learner questions.
    """
    nodes = []
    for k, node in enumerate(lesson.nodes):
        name = redact(node.line)
        name = re.sub(
            r"\s+", " ", name.replace("[work]", "____").replace("[amount]", "____")
        ).strip()
        nodes.append(replace(node, line=f"Step {chr(65 + k)} — {name}"))
    return replace(lesson, nodes=tuple(nodes))


def prepare(topics, preparation, guide):
    if guide:
        return [curriculum(t.lesson) for t in topics]
    return [
        x[0]
        for x in drafting(
            [{"problem": t.question} for t in topics], Receipts(preparation)
        )
    ]


def status(t):
    if not t.cases:
        return "no_dialogue"
    if t.lesson.final < 0:
        return "unresolved_reference"
    return "ready"


def run(
    topics,
    plans,
    out,
    api=None,
    *,
    share=True,
    revisit=True,
    explain=True,
    horizon=None,
    paired=False,
    guide=False,
    scales=False,
    start=1,
):
    out.mkdir(exist_ok=True, parents=True)
    modes = ["order", "final", "cue", "latest", "plan", "reserve_latest", "reserve"] + (
        ["flash"] if api else []
    )
    if api and paired:
        modes.append("flash_last")
    stats = {name: Counter() for name in modes}
    with gzip.open(out / "lessons.jsonl.gz", "wt") as f:
        for q, (t, p) in enumerate(zip(topics, plans, strict=True), start):
            for name in modes:
                if status(t) != "ready":
                    e = {
                        "unit": t.unit,
                        "mode": name,
                        "pupils": len(t.cases),
                        "log": [],
                        "summary": {},
                    }
                else:
                    e = play(
                        t,
                        p,
                        name,
                        api,
                        share=share,
                        revisit=revisit,
                        explain=explain,
                        horizon=horizon,
                        scales=scales,
                    )
                    stats[name].update(e["summary"])
                    stats[name]["groups_solved"] += bool(e["summary"]["complete"])
                    stats[name]["all_solved"] += e["summary"]["complete"] == len(
                        t.cases
                    )
                print(dump(dict(q=q, status=status(t), **e)), file=f)
    report = {
        "questions": len(topics),
        "coverage": Counter(status(t) for t in topics),
        "reference": Counter(t.parsed for t in topics),
        "records": sum(t.raw_count for t in topics),
        "eligible_records": sum(len(t.cases) for t in topics if status(t) == "ready"),
        "empty_outline": sum(
            not p.nodes
            for t, p in zip(topics, plans, strict=True)
            if status(t) == "ready"
        ),
        "sharing": share,
        "revisions": revisit,
        "explanations": explain,
        "horizon": horizon,
        "scale_identities": scales,
        "curriculum": guide,
        "totals": stats,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("bank")
    p.add_argument("preparation", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--scales", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--no-share", action="store_true")
    p.add_argument("--fixed-pages", action="store_true")
    p.add_argument("--no-explanations", action="store_true")
    p.add_argument("--horizon", type=int)
    p.add_argument("--worker", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if (
        a.start <= 0
        or (a.horizon is not None and a.horizon <= 0)
        or (a.limit is not None and a.limit < a.start)
    ):
        p.error("Use a positive period count and a nonempty question interval")
    if a.worker and not a.ledger:
        p.error("Remote decisions require a private ledger")
    topics = material(a.source, a.bank)[a.start - 1 : a.limit]
    if not topics:
        p.error("Empty question interval")
    plans = prepare(topics, a.preparation, a.curriculum)

    def go(api):
        return run(
            topics,
            plans,
            a.out,
            api,
            share=not a.no_share,
            revisit=not a.fixed_pages,
            explain=not a.no_explanations,
            horizon=a.horizon,
            paired=a.paired,
            guide=a.curriculum,
            scales=a.scales,
            start=a.start,
        )

    result = (
        remote_run(a.worker, a.ledger, go, "solution_group")
        if a.worker
        else go(Receipts(a.ledger) if a.ledger else None)
    )
    print(dump(result))


if __name__ == "__main__":
    main()
