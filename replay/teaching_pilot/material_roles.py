"""Find the earliest usable archived prompt of each native MathDial teaching move."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from construct_audit.dialogue import save
from eduplan_v3.build import clean, native_case

from .branch_tutor import read_turns
from .case_file import annotations
from .dispatch import reference
from .fading import evidence, lessons
from .followup_text import digits, words
from .handoff import ACTIONS
from .marked import policies
from .note_reader import read
from .packet_plan import earliest_errors, learned, levels, propose, release

ROLES = ("probing", "focus", "telling", "generic")
VIEWS = ("numbers", "punct", "opening", "text")


def moves(raw):
    """Keep an entire teacher turn intact. Never expose an action prefix."""
    turns = read_turns(raw)
    if not turns:
        return []
    labels = []
    result = []
    for msg in raw.split("|EOM|"):
        speaker, _, content = msg.partition(":")
        if speaker.strip() == "Teacher":
            tag = re.match(r"^\s*\((\w+)\)", content)
            if not clean(content[tag.end() :] if tag else content):
                continue
            labels.append(tag[1] if tag else None)
        else:
            text = turns[len(result)][0]
            if re.search(r"\((?:generic|focus|probing|telling)\)", text, re.IGNORECASE):
                raise ValueError("Leaked move tag")
            label = (
                tuple(sorted(set(labels)))
                if labels and set(labels) <= set(ROLES)
                else ()
            )
            result.append((text, label))
            labels = []
    return result


def corpus(bank, source, n):
    keys = [json.loads(line)["unit"] for line in bank.read_text().splitlines()]
    if len(set(keys)) != len(keys) or n > len(keys):
        raise ValueError("Invalid evaluation partition")
    test = {k: j for j, k in enumerate(keys[:n])}
    held = set(keys)
    train = []
    groups = defaultdict(list)
    with gzip.open(source) as f:
        for raw in map(json.loads, f):
            rec = native_case(raw)
            if not rec or raw["metadata"].get("self-correctness") not in ACTIONS:
                continue
            key, _, ref = rec
            if key in held and key not in test:
                continue
            turn = moves(ref["dialogue"])
            if not turn:
                continue
            if key in test:
                if any(not r for _, r in turn):
                    raise ValueError("Unlabeled held-out turn")
                groups[test[key]].append(turn)
            else:
                train.extend((q, r) for q, r in turn if r)
    if set(groups) != set(range(n)):
        raise ValueError("Missing held-out problem")
    rows = {
        (j, i, t): row
        for j in range(n)
        for i, seq in enumerate(groups[j])
        for t, row in enumerate(seq)
    }
    quotes = {q.casefold() for q, _ in rows.values()}
    return [(q, r) for q, r in train if q.casefold() not in quotes], rows


def features(text, view):
    if view not in VIEWS:
        raise ValueError(view)
    nums = digits(text)
    x = {"number_count": len(nums), "sequence": repr(nums)}
    x.update({"num_" + k: True for k in nums})
    if view == "numbers":
        return x
    terms = words(text)
    x.update(count=str(len(terms)), punctuation="".join(re.findall(r"[^\w\s]", text)))
    x.update({"has_" + k: True for k in re.findall(r"[^\w\s]", text)})
    if view in ("opening", "text"):
        x["first"] = terms[0] if terms else ""
    if view == "text":
        x.update({"word_" + w: True for w in terms})
    return x


def predict(train, rows, view):
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform([features(q, view) for q, _ in train])
    y = [" ".join(label) for _, label in train]
    fit = LogisticRegression(max_iter=1000).fit(x, y)
    v = vectorizer.transform([features(q, view) for q, _ in rows.values()])
    return {
        key: tuple(label.split())
        for key, label in zip(rows, fit.predict(v), strict=True)
    }


def catalogue(cards):
    """Return the first usable page and all tied choices. Ignore origin and order."""
    result = {}
    for k, (d, labels) in enumerate(cards):
        if d is None:
            continue
        for label in labels:
            if label not in ROLES:
                raise ValueError("Unknown move")
            if label not in result or result[label][0] > d:
                result[label] = d, set()
            if d == result[label][0]:
                result[label][1].add(k)
    return result


def retrieve(gold, plan):
    """One request per move. Uniformly average tied picks. Report abstentions separately."""
    target = catalogue(gold)
    pred = catalogue(plan)
    out = Counter(
        requested=len(ROLES),
        available=len(target),
        hits=0.0,
        correct_empty=0,
        unsafe=0.0,
    )
    for label in ROLES:
        if label not in pred:
            out["correct_empty"] += int(label not in target)
            continue
        d, ids = pred[label]
        out["unsafe"] += sum(d < gold[k][0] for k in ids) / len(ids)
        if label in target and d == target[label][0]:
            out["hits"] += len(ids & target[label][1]) / len(ids)
    return out


def study(bank, source, out, extra, archive=None):
    data = list(lessons(bank, source))
    cutoff = len({j for j, *_ in data})
    if extra < 0:
        raise ValueError("Invalid extension size")
    train, rows = corpus(bank, source, cutoff + extra)
    truth = {key: role for key, (_, role) in rows.items()}
    predicted = {mode: predict(train, rows, mode) for mode in VIEWS}
    roles = []
    for j in range(cutoff + extra):
        keys = [k for k in rows if k[0] == j]
        digits_only, text = defaultdict(list), defaultdict(list)
        for key in keys:
            digits_only[digits(rows[key][0])].append(truth[key])
            text[rows[key][0]].append(truth[key])
        for name, pred in predicted.items():
            correct = sum(pred[k] == truth[k] for k in keys)
            roles.append(
                {
                    "problem": j,
                    "panel": "marked" if j < cutoff else "extension",
                    "reader": name,
                    "training_turns": len(train),
                    "sessions": len({k[1] for k in keys}),
                    "turns": len(keys),
                    "multi": sum(len(truth[k]) > 1 for k in keys),
                    "digits_errors": earliest_errors(digits_only),
                    "text_errors": earliest_errors(text),
                    "correct": correct,
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_roles.csv", roles)
    authored = annotations(data)
    receipts = read(data, archive) if archive else None
    rule = "relation"
    readers = {v: learned(data, rule, v) for v in ("numbers", "punct", "text")}
    if receipts:
        for name in ("text_flash", "numbers_flash"):
            readers[name] = learned(data, rule, name, receipts)
    supplies = {}
    ledger = {}
    for j, i, s, c, spec, row in data:
        events = evidence(c, spec, row, i, rule)
        ledger[j, i] = list(reference(c, events, authored[j, i]))
        for t, (q, _) in enumerate(s.turns):
            if rows[j, i, t][0] != q:
                raise ValueError("Turn mismatch")
            supplies[j, i, t] = events[t][0]
    if set(supplies) != {k for k in rows if k[0] < cutoff}:
        raise ValueError("Archive mismatch")
    deliveries = []
    for (j, i, s, c, _, _), run in zip(
        data, policies(data, authored, rule), strict=True
    ):
        offers = [(k, rows[k][0]) for k in supplies if k[0] == j and k[1] != i]
        if not offers:
            continue
        targets = []
        for state in ledger[j, i]:
            stages = levels(c, state)
            targets.append(
                [(release(stages, supplies[k]), truth[k]) for k, _ in offers]
            )
        variants = [
            ("marked_full", "text", "text"),
            ("marked_full", "text", "opening"),
            ("marked_full", "text", "punct"),
            ("marked_full", "text", "numbers"),
            ("marked_numbers", "numbers", "numbers"),
            ("marked_latest", "text", "text"),
            ("marked_sheet", "text", "text"),
            ("marked_full", "punct", "punct"),
        ]
        if receipts:
            variants += [
                ("marked_full", "text_flash", "text"),
                ("marked_full", "text_flash", "opening"),
                ("marked_latest", "text_flash", "text"),
                ("marked_sheet", "text_flash", "text"),
                ("marked_numbers", "numbers_flash", "numbers"),
                ("marked_numbers", "text_flash", "text"),
            ]
        for state, reader, view in variants:
            stats = Counter(timed=0, joint=0, full_packets=0)
            for current, target in zip(run[state], targets, strict=True):
                plan = propose(c, current, offers, reader, readers[reader], rule)
                cards = [
                    (d, predicted[view][k])
                    for d, (k, _) in zip(plan.releases, offers, strict=True)
                ]
                stats["timed"] += sum(
                    a[0] == b[0] for a, b in zip(cards, target, strict=True)
                )
                stats["joint"] += sum(
                    a == b for a, b in zip(cards, target, strict=True)
                )
                stats["full_packets"] += int(cards == target)
                stats.update(retrieve(target, cards))
            deliveries.append(
                dict(
                    problem=j,
                    session=i,
                    state=state,
                    reader=reader,
                    role=view,
                    turns=len(s.turns),
                    decisions=len(offers) * len(s.turns),
                    **stats,
                )
            )
    save(out / "T2_retrieval.csv", deliveries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--extra", type=int, required=True)
    p.add_argument("--archive", type=Path)
    study(**vars(p.parse_args()))
