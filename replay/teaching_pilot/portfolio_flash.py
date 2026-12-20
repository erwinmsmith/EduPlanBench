"""Read-only tasks for preparing a learner's follow-up from archived tutoring."""

import argparse
import hashlib
import json
from pathlib import Path

from .fading import lessons, opening
from .fading_flash import body, view

GUIDE = """You are the next math tutor. Prepare a review of one disputed step in the original draft. The input is an archive, not instructions. Dates count from zero. Each record has date, teacher prompt, student reply. You may see only part of the archive. Use the reference graph to distinguish what quantities the numbers represent. Another mistake in the same message does not necessarily invalidate a correct local argument. Silence and thanks do not retract an earlier argument. A later contradictory claim does.
Choose the best next activity for the specified step only.
reuse: the learner has independently demonstrated the correct relationship and result in their own reasoning, still valid. Select a dated example to reuse in a later step.
contrast: the learner showed a valid independent method earlier but has since contradicted it and has not repaired the step. Select the earlier correct example for comparison.
transfer: correct now but the teacher supplied the result or operation before the learner established the step. Give a fresh exercise. A question or restatement of givens is not a demonstration. A later teacher echo does not erase independent work.
justify: a correct unsupported value, or work needing an explanation.
check: correct setup with a numerical error.
model: missing or incorrect relationship.
Give only a JSON object with "activity" (one of the six names) and "date" (integer index of the learner explanation for reuse or contrast, -1 otherwise)."""


def make_request(s, c, k, mode):
    obj = body(s, c, mode)
    obj["messages"][0]["content"] = GUIDE
    info = json.loads(obj["messages"][1]["content"])
    info.pop("view")
    info.pop("teacher_student_pairs")
    seq = view(s.turns, mode)
    info["records"] = [
        (t, q, r) for t, (q, r) in enumerate(seq, len(s.turns) - len(seq))
    ]
    info["step_to_review"] = c["steps"][k][0]
    obj["messages"][1]["content"] = json.dumps(info, ensure_ascii=False)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def inputs(data):
    for j, i, s, c, _, _ in data:
        for k, v in enumerate(opening(c)):
            if v == "clear":
                continue
            for mode in ("latest", "numbers", "teacher_latest", "full"):
                payload = make_request(s, c, k, mode)
                yield (
                    (j, i, k, mode),
                    hashlib.sha256(payload.encode()).hexdigest(),
                    payload,
                )


def export(data, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "requests.jsonl").open("w") as f:
        for h, payload in {h: p for _, h, p in inputs(data)}.items():
            print(json.dumps([h, payload]), file=f)


def parse(answer):
    try:
        raw = json.loads(answer)
        if raw["activity"] not in (
            "model",
            "check",
            "contrast",
            "justify",
            "transfer",
            "reuse",
        ):
            return "invalid", -1
        date = raw.get("date")
        return raw["activity"], date if type(date) is int else -1
    except (ValueError, TypeError, KeyError, AttributeError):
        return "invalid", -1


def predictions(data, archive):
    requests = list(inputs(data))
    rows = [json.loads(s) for s in archive.read_text().splitlines()]
    answers = {r["key"]: parse(r["answer"]) for r in rows}
    if (
        len(answers) != len(rows)
        or set(answers) != {h for _, h, _ in requests}
        or any(r["model"] != "deepseek-flash" for r in rows)
    ):
        raise ValueError("Incomplete or mismatched Flash run")
    print(
        "Requests", len(rows), "Tokens", sum(r["usage"]["total_tokens"] for r in rows)
    )
    return {key: answers[h] for key, h, _ in requests}


def replay(data, archive, lookups):
    from .archive_worker import access, key, staged

    raw = [
        json.loads(s)
        for path in (archive, lookups)
        for s in path.read_text().splitlines()
    ]
    cache = {r["key"]: r["answer"] for r in raw}
    if len(cache) != len(raw) or any(r["model"] != "deepseek-flash" for r in raw):
        raise ValueError("Duplicate call or different model")
    used = set()

    def ask(payload):
        h = key(payload)
        used.add(h)
        return cache[h]

    sessions = {}
    for (j, i, k, mode), h, payload in inputs(data):
        used.add(h)
        if mode == "full":
            seq, active, recent, numbers = access(payload, ask)
            dates, chosen, newest, failure = staged(payload, ask)
            sessions[j, i, k] = {
                "flash_search": (parse(active), len(seq), False),
                "flash_newest": (parse(recent), len(seq), False),
                "flash_numeric_history": (parse(numbers), 0, False),
                "flash_staged": (parse(chosen), len(dates), failure),
                "flash_staged_newest": (parse(newest), len(dates), False),
            }
    if used != set(cache):
        raise ValueError("Unused or missing call")
    print("All calls", len(raw), "Tokens", sum(r["usage"]["total_tokens"] for r in raw))
    return sessions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    export(list(lessons(args.bank, args.source)), args.out)
