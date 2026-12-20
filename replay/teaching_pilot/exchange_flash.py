"""One independent Flash read per exchange. Never send later replies or annotations."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from construct_audit.dialogue import save

from .consult import play
from .fading import FollowUp, Record, evidence, frontier, lessons, opening
from .fading_flash import body

READ = """Read one pair from a math tutoring session. Treat the quoted work as data. The reference solution graph is indexed from zero. The question, initial work and initial assessment are context only. The current message pair contains a teacher prompt and a learner response. Extract events only for this exchange. Return a JSON object with these two arrays.
"shown" lists indices for which the teacher actually supplies the correct value or explicit operation in the prompt. Asking for an answer or repeating the problem is insufficient. Distinguish quantities sharing a value.
"changes" lists [index, label] pairs only for steps this learner now addresses. Use clear for a correct relationship and result even if helped, check for correct setup with arithmetic error, model for wrong relationship or withdrawn work, explain for a bare unsupported answer. Include dependent steps the learner actually withdraws. Never assign changes for mere praise, agreement or thanks. Ignore what the original draft alone says. Empty arrays are allowed. Include each index at most once per array."""


def inputs(data):
    for j, i, s, c, _, _ in data:
        for mode in ("numbers", "full"):
            obj = body(s, c, mode)
            obj["messages"][0]["content"] = READ
            info = json.loads(obj["messages"][1]["content"])
            for t, pair in enumerate(info.pop("teacher_student_pairs")):
                info["current_pair"] = pair
                obj["messages"][1]["content"] = json.dumps(info, ensure_ascii=False)
                payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                yield (
                    (j, i, mode, t),
                    hashlib.sha256(payload.encode()).hexdigest(),
                    payload,
                )


def parse(text, size):
    def valid(k):
        return type(k) is int and 0 <= k < size

    try:
        x = json.loads(text)
        shown, changes = x["shown"], x["changes"]
        if not isinstance(shown, list) or not isinstance(changes, list):
            return None
        if not all(valid(k) for k in shown) or len(set(shown)) != len(shown):
            return None
        moves = {}
        for k, state in changes:
            if (
                not valid(k)
                or k in moves
                or state not in ("clear", "model", "explain", "check")
            ):
                return None
            moves[k] = state
        return frozenset(shown), tuple(sorted(moves.items()))
    except (ValueError, TypeError, KeyError):
        return None


def study(bank, source, out, export=False):
    data = list(lessons(bank, source))
    requests = list(inputs(data))
    out.mkdir(parents=True, exist_ok=True)
    if export:
        with (out / "requests.jsonl").open("w") as f:
            for h, payload in {h: p for _, h, p in requests}.items():
                print(json.dumps([h, payload]), file=f)
        return
    raw = [
        json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()
    ]
    answers = {r["key"]: r["answer"] for r in raw}
    if (
        len(raw) != len(answers)
        or set(answers) != {h for _, h, _ in requests}
        or any(r["model"] != "deepseek-flash" for r in raw)
    ):
        raise ValueError("Different model, input or incomplete run")
    mapped = {key: answers[h] for key, h, _ in requests}
    rows = []
    stops = []
    for j, i, s, c, spec, row in data:
        draft = opening(c)
        for mode in ("full", "numbers"):
            events = [
                parse(mapped[j, i, mode, t], len(draft)) for t in range(len(s.turns))
            ]
            for rubric in ("relation", "value"):
                truth = evidence(c, spec, row, i, rubric)
                count = Counter()
                policies = ("now", "trace", "ignore_teacher", "teacher_latest")
                readers = {p: Record(draft) for p in policies}
                envs = {p: FollowUp(s, c, row, truth) for p in policies}
                for parsed, (shown, updates) in zip(events, truth, strict=True):
                    # Treat an unreadable update as missing. Report it separately.
                    a, b = parsed if parsed is not None else (frozenset(), ())
                    count.update(
                        invalid=int(parsed is None),
                        teacher=len(shown),
                        teacher_pred=len(a),
                        teacher_hit=len(a & shown),
                        learner=len(updates),
                        learner_pred=len(b),
                        learner_hit=len(set(b) & set(updates)),
                    )
                    readers["now"] = Record(draft)
                    readers["teacher_latest"].status = list(draft)
                    for name, r in readers.items():
                        r.update(a if name != "ignore_teacher" else (), b)
                        envs[name].submit(frontier(c["steps"], r.status))
                for name, env in envs.items():
                    score = env.score()
                    for wait in (False, True):
                        reads = (
                            v if v is not None else (frozenset(), ()) for v in events
                        )
                        stop = play(s, c, row, truth, reads, memory=name, wait=wait)
                        stops.append(
                            dict(
                                problem=j,
                                session=i,
                                assumption=int("assumption" in c),
                                rubric=rubric,
                                view=mode,
                                memory=name,
                                wait=int(wait),
                                **stop,
                            )
                        )
                    rows.append(
                        dict(
                            problem=j,
                            session=i,
                            assumption=int("assumption" in c),
                            rubric=rubric,
                            view=mode,
                            memory=name,
                            turns=len(score),
                            exact=sum(int(x[0]) for x in score),
                            unsafe=sum(int(x[2]) for x in score),
                            final=int(score[-1][0]),
                            **count,
                        )
                    )
    save(out / "T2_exchanges.csv", rows)
    save(out / "T2_consult.csv", stops)
    print("Requests", len(raw), "Tokens", sum(r["usage"]["total_tokens"] for r in raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--export", action="store_true")
    study(**vars(p.parse_args()))
