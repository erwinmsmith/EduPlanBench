"""Hand back a marked calculation sheet. Leave the provenance of the work unresolved."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from .archive_reader import Reader
from .case_file import Work
from .evidence_filter import signals
from .fading import classify, evidence, opening
from .followup_text import digits
from .worksheet import derive


def sheets(case, spec, i):
    """Public marking service for the assisted condition. No help or authorship fields."""
    values = list(derive(case["steps"]).values())
    current = list(case["draft"])
    session = spec["sessions"][i]
    for patch in (case if session.get("base") else session)["replies"]:
        for k, x in patch.items():
            current[int(k)] = x
        status = tuple(classify(x, v) for x, v in zip(current, values, strict=True))
        yield tuple(current), status, frozenset(map(int, patch))


def estimates(data, authored, rule, mode):
    """Fit two local readers. Each exchange is read without its past or future."""
    rows = []
    for j, i, s, c, spec, row in data:
        events = evidence(c, spec, row, i, rule)
        for t, (pair, (_, status, patch)) in enumerate(
            zip(s.turns, sheets(c, spec, i), strict=True)
        ):
            if mode == "hybrid":
                pair = pair[0], " ".join(digits(pair[1]))
            for k, v in enumerate(status):
                x = signals(c, pair, k, mode != "numbers")
                x.update(mark=v, revised=k in patch)
                rows.append(
                    (
                        (j, i, t, k),
                        x,
                        int(k in events[t][0]),
                        int(k in authored[j, i][t]),
                    )
                )
    result = {}
    for held in sorted({r[0][0] for r in rows}):
        train = [r for r in rows if r[0][0] != held]
        test = [r for r in rows if r[0][0] == held]
        predictions = []
        for col in (2, 3):
            model = Reader.fit([(r[1], r[col], 1.0) for r in train])
            predictions.append(model.probability([r[1] for r in test]))
        for r, h, w in zip(test, *predictions, strict=True):
            result[r[0]] = h, w
    return result


@dataclass(frozen=True)
class Sources:
    first_help: int | None = None
    valid: int | None = None
    example: int | None = None


def start(v):
    return {Sources(valid=-1 if v == "clear" else None): 1.0}


def advance(dist, t, status, help_prob, work_prob):
    """Track first admissible sources, summing over possible dated evidence."""
    result = defaultdict(float)
    for old, mass in dist.items():
        for shown, h in ((False, 1 - help_prob), (True, help_prob)):
            help_date = t if shown and old.first_help is None else old.first_help
            valid = old.valid if status == "clear" else None
            example = old.example
            weight = h * mass
            if help_date is None and status == "clear":
                with_source = Sources(
                    None,
                    t if valid is None else valid,
                    t if example is None else example,
                )
                result[with_source] += weight * work_prob
                weight *= 1 - work_prob
            result[Sources(help_date, valid, example)] += weight
    return dict(result)


def select(dist, status):
    choices = defaultdict(lambda: defaultdict(float))
    for s, p in dist.items():
        work = Work(
            status,
            s.first_help is not None,
            {s.valid} if s.valid is not None else set(),
            {s.example} if s.example is not None else set(),
        )
        kind, dates = work.target()
        date = s.first_help if kind == "transfer" else next(iter(dates), -1)
        choices[kind][date] += p
    activity = max(choices, key=lambda x: sum(choices[x].values()))
    votes = choices[activity]
    return activity, max(votes, key=votes.get)


def policies(data, authored, rule):
    readings = {
        mode: estimates(data, authored, rule, mode)
        for mode in ("full", "numbers", "hybrid")
    }
    for j, i, s, c, spec, row in data:
        draft = opening(c)
        modes = ("full", "latest", "numbers", "hybrid", "sheet")
        past = {mode: list(map(start, draft)) for mode in modes}
        paths = defaultdict(list)
        for t, (_, status, _) in enumerate(sheets(c, spec, i)):
            for mode in modes:
                notes = []
                for k, v in enumerate(status):
                    if mode == "sheet":
                        d = start(draft[k])
                        obs = (0.0, 0.0)
                    else:
                        d = start(draft[k]) if mode == "latest" else past[mode][k]
                        obs = readings[
                            "full" if mode in ("latest", "hybrid") else mode
                        ][j, i, t, k]
                    current = advance(d, t, v, *obs)
                    notes.append(select(current, v))
                    # The hybrid can use the complete latest exchange for the
                    # current choice. Only the numeric student view persists.
                    past[mode][k] = (
                        advance(d, t, v, *readings[mode][j, i, t, k])
                        if mode == "hybrid"
                        else current
                    )
                paths["marked_" + mode].append(tuple(notes))
        yield paths


def shared_work(data, records, rule):
    """All pairs of different sessions with the same problem and marked claims."""
    import json

    groups = defaultdict(list)
    for j, i, s, c, spec, row in data:
        for t, (claims, *_) in enumerate(sheets(c, spec, i)):
            groups[j, json.dumps(claims, sort_keys=True)].append((i, t))
    counts = defaultdict(lambda: defaultdict(int))
    for (j, _), g in groups.items():
        for (i, t), (other, u) in combinations(g, 2):
            if i == other:
                continue
            truth, x = records[j, i, t]
            target, y = records[j, other, u]
            for policy, a in x.items():
                row = counts[j, policy]
                row["pairs"] += 1
                row["different"] += int(truth != target)
                row["both_correct"] += int(a == truth and y[policy] == target)
                row["different_correct"] += int(
                    truth != target and a == truth and y[policy] == target
                )
    for (j, policy), row in counts.items():
        yield {"problem": j, "rubric": rule, "policy": policy, **row}
