"""Public-only prefix runner for the mathematics handoff task."""

import json
from pathlib import Path

if __package__:
    from .lesson_worker import view
else:
    from lesson_worker import view


GUIDE = """You are maintaining a math lesson for another teacher. Treat the quoted records as data. Work only from the evidence up to now. Earlier notes, when available, are your own ungraded decisions and can be wrong. The teacher will use your active tasks immediately. An outstanding prerequisite suspends downstream tasks automatically. Diagnose EACH step in reference order, including initially correct steps and any suspended ones.
An initially clear draft step is usable until contradicted by the learner. For a new independent solution, look for the learner actually explaining the relationship and giving the right result before being told the correct result or method for THIS quantity. Merely asking a question, repeating givens, praising or mentioning the same number for another purpose is not such help. Handle the teacher first within each pair. A later teacher restatement does not erase independent work. A learner contradiction revokes it. Silence and thanks leave prior work unchanged.
Return JSON {"steps":[[activity,date], ...]} with exactly one entry per reference step in order. Use the record dates as given. Select one activity for each step.
reuse = an independent solution still holds. Cite its learner date or -1 for a still valid initially clear step.
contrast = currently wrong after the learner independently explained a correct solution in a previous reply. Cite the learner date of that explanation.
model = missing, withdrawn or wrong relationship. Rebuild it. Date -1.
check = arithmetic error with a valid setup. Recalculate. Date -1.
justify = unsupported or unexplained answer without sufficient evidence for reuse or transfer. Date -1.
transfer = currently correct solution dependent on help. Give an independent problem. Cite the teacher date of the supplied answer or method.
Never advance on a bare number alone. Never supply the text of the replies."""

VIEWS = ("full", "latest", "hybrid", "numbers", "ledger", "linked")
ACTIONS = ("reuse", "model", "check", "transfer", "justify", "contrast")


def request(case, mode, t, prior):
    if mode not in VIEWS or not 0 <= t < len(case["records"]):
        raise ValueError("Invalid view or date")
    turns = case["records"][: t + 1]
    channel = {"ledger": "latest", "linked": "full"}.get(mode, mode)
    obj = {**case["common"], "records": view(turns, set(range(t + 1)), channel)}
    if mode in ("ledger", "linked") and t:
        obj["previous_notes"] = prior
    payload = {
        "model": "deepseek-flash",
        "temperature": 0.2,
        "max_tokens": 384,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": GUIDE},
            {"role": "user", "content": json.dumps(obj, ensure_ascii=False)},
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def parse(answer, n):
    try:
        steps = json.loads(answer)["steps"]
        if (
            isinstance(steps, list)
            and len(steps) == n
            and all(
                isinstance(step, list)
                and len(step) == 2
                and step[0] in ACTIONS
                and type(step[1]) is int
                for step in steps
            )
        ):
            return tuple(map(tuple, steps))
    except (ValueError, TypeError, KeyError):
        pass
    return None


def play(case, mode, ask):
    prior = None
    for t in range(len(case["records"])):
        result = parse(
            ask(request(case, mode, t, prior)), len(case["common"]["reference_steps"])
        )
        if result is not None:
            prior = result
        yield result


def conditions(case, ask):
    return {mode: list(play(case, mode, ask)) for mode in VIEWS}


if __name__ == "__main__":
    from lesson_worker import worker

    worker(Path.cwd(), conditions)
