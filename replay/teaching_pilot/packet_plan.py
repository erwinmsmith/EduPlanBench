"""Stage archived teacher materials around a learner's remaining independent checks."""

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass

from .archive_reader import Reader
from .dispatch import initial, inspect_steps, reference
from .evidence_filter import signals
from .example_plan import examples
from .fading import evidence
from .followup_text import digits, number
from .marked import sheets
from .worksheet import derive


def levels(case, notes):
    """A method already established survives a change of its arguments.
    Every unsupported operation needs its own check after its prerequisites.
    """
    stages = {}
    out = []
    for (name, _, *inputs), (activity, _) in zip(case["steps"], notes, strict=True):
        ready = max((stages[x] for x in inputs if isinstance(x, str)), default=0)
        stages[name] = ready + int(activity != "reuse")
        out.append(stages[name])
    return tuple(out)


def release(stage, supplied):
    return max((stage[k] for k in supplied), default=0)


@dataclass(frozen=True)
class Packet:
    checks: tuple
    releases: tuple

    def page(self, cards, completed):
        """Disclose only notes now due, with no unsubmitted replies or labels."""
        if type(completed) is not int or not 0 <= completed <= max(self.checks):
            raise ValueError("Invalid checkpoint")
        return tuple(
            text for text, d in zip(cards, self.releases, strict=True) if d == completed
        )


def learned(data, rule, view, receipts=None):
    """Predict disclosure from a candidate note alone, holding out the problem."""
    table = []
    if view not in ("text", "numbers", "punct", "text_flash", "numbers_flash"):
        raise ValueError(view)
    for j, i, s, c, spec, row in data:
        answers = evidence(c, spec, row, i, rule)
        for t, (q, _) in enumerate(s.turns):
            for k in range(len(c["steps"])):
                x = signals(c, (q, ""), k, view.startswith("text"))
                if view == "punct":
                    x.update(question="?" in q, formula="=" in q)
                if view.endswith("flash"):
                    result = receipts[
                        j, i, t, "text" if view.startswith("text") else "digits"
                    ]
                    x.update(
                        invalid=result is None,
                        answer=bool(result and k in result[0]),
                        method=bool(result and k in result[1]),
                    )
                table.append(((j, i, t), x, int(k in answers[t][0])))
    scores = defaultdict(list)
    for held in sorted({key[0] for key, _, _ in table}):
        train = [(x, y, 1.0) for key, x, y in table if key[0] != held]
        subset = [(key, x) for key, x, _ in table if key[0] == held]
        pred = Reader.fit(train).probability([x for _, x in subset])
        for (key, _), p in zip(subset, pred, strict=True):
            scores[key].append(p)
    return scores


def predicted_level(stage, probs):
    """Marginalize the maximum release date under a product approximation."""
    cdf = [1.0] * (max(stage) + 1)
    for d, p in zip(stage, probs, strict=True):
        for k in range(d):
            cdf[k] *= 1 - p
    return max(range(len(cdf)), key=lambda d: cdf[d] - (cdf[d - 1] if d else 0))


def propose(case, state, offers, mode, lookup=None, rule="relation"):
    stage = levels(case, state)
    values = [number(v) for v in derive(case["steps"]).values()]
    orders = []
    for key, text in offers:
        if mode == "early":
            date = 0
        elif mode == "late":
            date = max(stage)
        elif mode == "match":
            shown = {k for k, v in enumerate(values) if v in digits(text)}
            date = release(stage, shown)
        elif mode in ("flash_text", "flash_digits"):
            pred = lookup[(*key, mode[6:])]
            if pred is None:
                date = None
            else:
                date = release(stage, pred[0] if rule == "value" else pred[0] | pred[1])
        else:
            date = predicted_level(stage, lookup[key])
        orders.append(date)
    return Packet(stage, tuple(orders))


def earliest_errors(groups):
    return sum(len(group) - max(Counter(group).values()) for group in groups.values())


def audit(data, authored, rule, policies, receipts=None):
    ledgers = {}
    donors = defaultdict(list)
    supplied = {}
    for j, i, s, c, spec, row in data:
        events = evidence(c, spec, row, i, rule)
        ledgers[j, i] = list(reference(c, events, authored[j, i]))
        for t, (q, _) in enumerate(s.turns):
            donors[j].append(((j, i, t), q))
            supplied[j, i, t] = events[t][0]
    readers = {mode: learned(data, rule, mode) for mode in ("numbers", "punct", "text")}
    if receipts:
        for mode in ("text_flash", "numbers_flash"):
            readers[mode] = learned(data, rule, mode, receipts)
    constraints = []
    results = []
    reservations = []
    for (j, i, s, c, spec, row), run in zip(data, policies, strict=True):
        # Process each archive separately. Candidate order and origin are
        # never supplied to the readers or used to break release ties.
        offers = [r for r in donors[j] if r[0][1] != i]
        if not offers:
            constraints.append(
                {
                    "problem": j,
                    "session": i,
                    "rubric": rule,
                    "turns": len(s.turns),
                    "notes": 0,
                    "decisions": 0,
                    "from_draft": 0,
                    "required_changes": 0,
                    "later": 0,
                    "multi": 0,
                    "digits_errors": 0,
                    "text_errors": 0,
                    "static_errors": 0,
                    "sheet_errors": 0,
                    "digits_conflicts": 0,
                }
            )
            continue
        gold = ledgers[j, i]
        start = initial(c)
        versions = [levels(c, g) for g in [start, *gold]]
        target = [
            tuple(release(v, supplied[key]) for key, _ in offers) for v in versions
        ]
        checks = list(sheets(c, spec, i))
        numeric = defaultdict(list)
        words = defaultdict(list)
        fixed = defaultdict(list)
        by_claims = defaultdict(list)
        for t, orders in enumerate(target[1:]):
            for a, ((key, text), d) in enumerate(zip(offers, orders, strict=True)):
                numeric[t, digits(text)].append(d)
                words[t, text].append(d)
                fixed[a].append(d)
                by_claims[repr(checks[t][0]), a].append(d)
        # Separate the opening assignment from revisions to an issued packet.
        changes = sum(
            x != y
            for left, right in itertools.pairwise(target[1:])
            for x, y in zip(left, right, strict=True)
        )
        common = {
            "problem": j,
            "session": i,
            "rubric": rule,
            "turns": len(s.turns),
            "notes": len(offers),
            "decisions": len(s.turns) * len(offers),
            "from_draft": sum(x != y for x, y in zip(*target[:2], strict=True)),
            "required_changes": changes,
        }
        constraints.append(
            {
                **common,
                "later": sum(d > 0 for v in target[1:] for d in v),
                "multi": sum(d > 1 for v in target[1:] for d in v),
                "digits_errors": earliest_errors(numeric),
                "text_errors": earliest_errors(words),
                "static_errors": earliest_errors(fixed),
                "sheet_errors": earliest_errors(by_claims),
                "digits_conflicts": sum(len(set(v)) > 1 for v in numeric.values()),
            }
        )
        variants = {k: v for k, v in readers.items()}
        variants.update(early=None, late=None, match=None)
        if receipts:
            variants.update(flash_text=receipts, flash_digits=receipts)
        experiments = [("provided", gold, name, r) for name, r in variants.items()]
        for who in (
            "marked_full",
            "marked_numbers",
            "marked_latest",
            "marked_sheet",
            "marked_hybrid",
        ):
            for name, reader in readers.items():
                experiments.append((who, run[who], name, reader))
            experiments.append((who, run[who], "early", None))
        for who, path, name, model in experiments:
            total = Counter(
                correct=0,
                unsafe=0,
                delayed=0,
                invalid=0,
                exact=0,
                plan=0,
                revisions=0,
                missed=0,
            )
            reserve = Counter()
            if name in readers:
                predictions = [model[key] for key, _ in offers]
                supplied_by_note = [supplied[key] for key, _ in offers]
            last = None
            for t, notes in enumerate(path):
                packet = propose(c, notes, offers, name, model, rule)
                if name in readers:
                    reserve.update(
                        examples(
                            c,
                            gold[t],
                            notes,
                            versions[t + 1],
                            packet.checks,
                            supplied_by_note,
                            predictions,
                        )
                    )
                seq = packet.releases
                complete = seq == target[t + 1]
                total["exact"] += int(complete)
                total["plan"] += int(
                    complete
                    and packet.checks == versions[t + 1]
                    and inspect_steps(c, notes)[0] == inspect_steps(c, gold[t])[0]
                )
                for a, (d, expected) in enumerate(zip(seq, target[t + 1], strict=True)):
                    if d is None:
                        total["invalid"] += 1
                    else:
                        total["correct"] += int(d == expected)
                        total["unsafe"] += int(d < expected)
                        total["delayed"] += int(d > expected)
                    if last is not None and target[t][a] != expected:
                        total["revisions"] += int(
                            last[a] == target[t][a] and d == expected
                        )
                        total["missed"] += int(d == last[a])
                last = seq
            results.append({**common, "state": who, "reader": name, **total})
            if name in readers:
                reservations.append({**common, "state": who, "reader": name, **reserve})
    return constraints, results, reservations
