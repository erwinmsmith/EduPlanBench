"""Controlled handoff of assessed work under different solution release calendars."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import fmean

from construct_audit.dialogue import save

from .access import resource
from .case_file import annotations
from .dispatch import inspect_steps, reference
from .fading import evidence, lessons, opening
from .followup_text import digits
from .marked import advance, estimates, select, sheets, start


def calendar(case, marks, checkpoint):
    """One return per operation. The current exchange always has no extra aid."""
    first = {}
    for t, (_, _, patch) in enumerate(marks[:checkpoint]):
        for k in sorted(patch):
            if case["steps"][k][1] != "given":
                first.setdefault(k, t)
    return first


def render(case, first, bits):
    """The same two review resources surround the student's hand-in."""
    out = {}
    for k, early in zip(first, bits, strict=True):
        cards = resource(case, k, early), resource(case, k, not early)
        if digits(cards[0]) != digits(cards[1]):
            raise ValueError("Numerical content changed")
        out[k] = cards
    return out


def handed(case, events, authored, first, early):
    """A post-submission release cannot revoke an earlier independent proof."""
    combined = []
    for t, (shown, edits) in enumerate(events):
        newly_visible = {
            k for k, date in first.items() if t == date + int(k not in early)
        }
        combined.append((shown | newly_visible, edits))
    return list(reference(case, combined, authored))[-1]


def decode(case, marks, first, materials, readings, *, access="catalog"):
    """Only the public template catalog and the observed documents are needed."""
    if access not in ("ignore", "catalog", "uncertain"):
        raise ValueError("Unknown release policy")
    state = list(map(start, opening(case)))
    for t, (_, status, _) in enumerate(marks):
        for k, v in enumerate(status):
            h, w = readings[t, k]
            if access != "ignore" and first.get(k) == t:
                if access == "uncertain":
                    # Every orientation occurs equally often in the full product.
                    # The controller knows that both cards have been issued.
                    probability = fmean([1.0, h])
                else:
                    before, after = materials[k]
                    method = resource(case, k, True)
                    if (before == method) == (after == method):
                        raise ValueError("Invalid material log")
                    probability = 1.0 if before == method else h
                dist = advance(state[k], t, v, probability, w)
                # Both orders disclose the method by the end of the hand-in.
                # Merge branches that now have the same evidence.
                combined = Counter()
                for item, p in dist.items():
                    if item.first_help is None:
                        item = replace(item, first_help=t)
                    combined[item] += p
                state[k] = dict(combined)
            else:
                state[k] = advance(state[k], t, v, h, w)
    return inspect_steps(
        case, tuple(select(d, v) for d, v in zip(state, marks[-1][1], strict=True))
    )[0]


def forget(versions, first, checkpoint, window):
    """Even knowing the true distribution, a reader must choose one common
    action for patterns identical on all release dates still in memory."""
    groups = defaultdict(Counter)
    for bits, goal in versions.items():
        keep = tuple(
            flag
            for k, flag in zip(first, bits, strict=True)
            if first[k] >= checkpoint - window
        )
        groups[keep][goal] += 1
    return len(versions) - sum(max(g.values()) for g in groups.values())


def recall(case, marks, readings, window):
    """Replay only the current and retained earlier reports, resetting the
    evidence filter. Include the public current marks even at window zero."""
    state = list(map(start, opening(case)))
    for t in range(max(0, len(marks) - 1 - window), len(marks)):
        _, status, _ = marks[t]
        for k, v in enumerate(status):
            state[k] = advance(state[k], t, v, *readings[t, k])
    return inspect_steps(
        case, tuple(select(d, v) for d, v in zip(state, marks[-1][1], strict=True))
    )[0]


def study(bank, source, out):
    data = list(lessons(bank, source))
    authored = annotations(data)
    modes = ("full", "numbers")
    observations = {mode: estimates(data, authored, "relation", mode) for mode in modes}
    rows = []
    history = []
    windows = range(max(len(s.turns) for _, _, s, *_ in data))
    for j, i, s, c, spec, row in data:
        marks = list(sheets(c, spec, i))
        events = evidence(c, spec, row, i, "relation")
        estimates_here = {
            m: {
                (t, k): obs[j, i, t, k]
                for t in range(len(marks))
                for k in range(len(c["steps"]))
            }
            for m, obs in observations.items()
        }
        gold = list(reference(c, events, authored[j, i]))
        for t in range(len(marks)):
            versions = {}
            first = calendar(c, marks, t)
            targets = Counter()
            scores = Counter()
            for bits in product((False, True), repeat=len(first)):
                cards = render(c, first, bits)
                early = {k for k, flag in zip(first, bits, strict=True) if flag}
                truth = handed(
                    c, events[: t + 1], authored[j, i][: t + 1], first, early
                )
                goal = inspect_steps(c, truth)[0]
                targets[goal] += 1
                versions[bits] = goal
                for mode in modes:
                    for access in ("ignore", "uncertain", "catalog"):
                        pred = decode(
                            c,
                            marks[: t + 1],
                            first,
                            cards if access == "catalog" else None,
                            estimates_here[mode],
                            access=access,
                        )
                        scores[mode + "_" + access] += int(pred == goal)
            n = sum(targets.values())
            actual = inspect_steps(c, gold[t])[0]
            for window in windows:
                record = {
                    "problem": j,
                    "session": i,
                    "turn": t,
                    "window": window,
                    "versions": n,
                    "minimum_errors": forget(versions, first, t, window),
                }
                for mode, reader in estimates_here.items():
                    record[mode] = int(
                        recall(c, marks[: t + 1], reader, window) == actual
                    )
                history.append(record)
            rows.append(
                dict(
                    problem=j,
                    session=i,
                    turn=t,
                    operations=len(first),
                    versions=n,
                    distinct=len(targets),
                    minimum_errors=n - max(targets.values()),
                    **scores,
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_release.csv", rows)
    save(out / "T2_memory.csv", history)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
