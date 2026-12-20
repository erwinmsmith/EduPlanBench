"""Maintain a follow-up worksheet as a learner revises a solution in MathDial."""

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

from construct_audit.dialogue import save

from .branch_tutor import state_graph
from .handoff import read
from .revision_tutor import annotations
from .worksheet import derive


def classify(x, value):
    if x is None or str(x).startswith("!"):
        return "model"
    if str(x).startswith("?"):
        return "explain"
    return "clear" if Fraction(x) == value else "check"


def opening(case):
    return tuple(
        classify(x, v)
        for x, v in zip(case["draft"], derive(case["steps"]).values(), strict=True)
    )


def evidence(case, spec, row, i, variant):
    """Teacher may supply a relation or the value for a *specific* quantity."""
    if variant not in ("relation", "value"):
        raise ValueError(variant)
    local = spec["sessions"][i]
    if local.get("base"):
        local = case
    sources = defaultdict(set)
    for kind in ("given", "worked"):
        if kind == "worked" and variant == "value":
            continue
        for session, t, *ids in row[kind]:
            if not 0 <= session < len(spec["sessions"]):
                raise ValueError("Invalid session")
            block = spec["sessions"][session]
            if block.get("base"):
                block = case
            if (
                t < 0
                or t >= len(block["replies"])
                or not ids
                or any(not 0 <= a < len(case["steps"]) for a in ids)
            ):
                raise ValueError("Invalid teacher reference")
            if session == i:
                sources[t].update(ids)
    values = list(derive(case["steps"]).values())
    return tuple(
        (
            frozenset(sources[t]),
            tuple((int(k), classify(x, values[int(k)])) for k, x in patch.items()),
        )
        for t, patch in enumerate(local["replies"])
    )


class Record:
    """An independently established step survives a teacher's later restatement.
    A learner retraction invalidates that step until another actual revision.
    """

    def __init__(self, draft):
        self.status = list(draft)
        self.shown = set()

    def update(self, modelled, changes):
        self.shown.update(modelled)
        for j, v in changes:
            if v == "clear" and self.status[j] != "clear" and j in self.shown:
                v = "transfer"
            self.status[j] = v
        return tuple(self.status)


def frontier(steps, status):
    """Offer one move per open branch. Do not teach totals ahead of their inputs."""
    ready = set()
    options = set()
    for (title, op, *xs), v in zip(steps, status, strict=True):
        if any(isinstance(x, str) and x not in ready for x in xs):
            continue
        if v == "clear":
            ready.add(title)
        else:
            options.add((v, title))
    return frozenset(options or {("advance", "")})


def materials(case, row):
    result = {("advance", ""): "Move on to the next topic."}
    for (name, *_), item in zip(case["steps"], row["probes"], strict=True):
        result["transfer", name] = item
        result["model", name] = (
            f"Identify what {name} represents. Draw the relationship before substituting values."
        )
        result["check", name] = (
            f"Keep the setup for {name}. Recalculate it and check by reversing the operation."
        )
        result["explain", name] = f"Explain how you found {name}, including the units."
    return result


class FollowUp:
    """One replacement plan per incoming reply. Only the latest revision is sent.
    The agent controls its own notebook. Feedback and annotations stay sealed.
    """

    def __init__(self, session, case, row, events):
        self._s = session
        self._events = events
        if not events or len(events) != len(session.turns):
            raise ValueError("Incorrect record")
        self._graph = case["steps"]
        self._initial = opening(case)
        self._rubric = Record(self._initial)
        self.menu = materials(case, row)
        self._turn = 0
        self._scores = []

    def show(self):
        if self._turn == len(self._events):
            return None
        return (
            self._s.question,
            self._s.draft,
            self._s.target,
            self._s.turns[self._turn],
            dict(self.menu),
            deepcopy(self._graph),
            self._initial,
        )

    def _consume(self):
        status = self._rubric.update(*self._events[self._turn])
        self._turn += 1
        return frontier(self._graph, status)

    def submit(self, plan):
        if self.show() is None:
            raise RuntimeError("Already handed over")
        submitted = frozenset(plan)
        if (
            not submitted
            or not submitted <= self.menu.keys()
            or len({name for _, name in submitted}) != len(submitted)
        ):
            raise ValueError("Invalid follow-up")
        if ("advance", "") in submitted and len(submitted) > 1:
            raise ValueError("Contradictory plan")
        target = self._consume()
        self._scores.append(
            (
                submitted == target,
                submitted <= target,
                ("advance", "") in submitted - target,
            )
        )
        return tuple(self.menu[k] for k in sorted(submitted))

    def score(self):
        if self.show() is not None:
            raise RuntimeError("No live score")
        return tuple(self._scores)


def lessons(bank, source):
    _, groups, _ = read(bank, source)
    labels = json.loads(Path(__file__).with_name("fading.json").read_text())
    for j, ((case, spec), row) in enumerate(zip(annotations(), labels, strict=True)):
        group = groups[j]
        if row["unit"] != case["unit"] or not group[0].key.startswith(case["unit"]):
            raise ValueError("Mismatched problem")
        state_graph([s.turns for s in group], case, spec)
        for i, s in enumerate(group):
            yield j, i, s, case, spec, row


def audit_views(data, variant):
    # Conditional ceilings use in-sample lookups. Identical inputs must map to
    # the same action. The latest raw texts may uniquely identify a record.
    from .followup_text import digits

    tables = defaultdict(lambda: defaultdict(list))
    for j, i, s, c, spec, row in data:
        events = evidence(c, spec, row, i, variant)
        r = Record(opening(c))
        current = list(r.status)
        seen = set()
        for t, (event, (q, y)) in enumerate(zip(events, s.turns, strict=True)):
            teacher, updates = event
            seen.update(teacher)
            for k, v in updates:
                current[k] = v
            expected = frontier(c["steps"], r.update(*event))
            for view, key in (
                ("raw_reply", y),
                ("raw_latest", (q, y)),
                (
                    "all_numbers",
                    tuple((digits(a), digits(b)) for a, b in s.turns[: t + 1]),
                ),
                ("latest_event", event),
                ("current_board", tuple(current)),
                ("board_and_help", (tuple(current), frozenset(seen))),
                (
                    "last_student_with_teacher",
                    (updates, tuple(x[0] for x in events[: t + 1])),
                ),
            ):
                tables[view][j, key].append(expected)
    for view, lookup in tables.items():
        shared = [xs for xs in lookup.values() if len(xs) > 1]
        yield {
            "rubric": variant,
            "view": view,
            "turns": sum(map(len, lookup.values())),
            "repeated": len(shared),
            "different": sum(len(set(xs)) > 1 for xs in shared),
            "disjoint": sum(
                any(a.isdisjoint(b) for k, a in enumerate(xs) for b in xs[:k])
                for xs in shared
            ),
            "exact_misses": sum(len(xs) - max(Counter(xs).values()) for xs in shared),
            "single_misses": sum(
                len(xs) - max(Counter(a for opts in xs for a in opts).values())
                for xs in shared
            ),
        }


def study(bank, source, out):
    from .access import collisions, exchange_order, study_access
    from .evidence_filter import decode, detector
    from .followup_text import fit_predict

    data = list(lessons(bank, source))
    rows = []
    controls = []
    for v in ("relation", "value"):
        controls.extend(audit_views(data, v))
        events = [evidence(c, spec, row, i, v) for j, i, s, c, spec, row in data]
        truth = []
        for (_, _, _, c, _, _), updates in zip(data, events, strict=True):
            r = Record(opening(c))
            truth.append([r.update(*u) for u in updates])
        predicted = fit_predict(data, truth)
        streams = {
            "digit": detector(data, events, False),
            "text": detector(data, events, True),
        }
        if v == "relation":
            out.mkdir(parents=True, exist_ok=True)
            save(out / "T2_access.csv", study_access(data, events, streams))
            save(out / "T2_order.csv", exchange_order(data, events, streams))
            conflicts = collisions(data, events)
            if conflicts:
                save(out / "T2_examples.csv", conflicts)
        for n, (j, i, s, c, _, row) in enumerate(data):
            graph = c["steps"]
            plans = {
                name: [frontier(graph, state) for state in xs]
                for name, xs in predicted[n].items()
            }
            for name in (
                "semantic_latest",
                "semantic_teacher",
                "semantic_board",
                "semantic_history",
                "initial",
                "answer_stop",
            ):
                plans[name] = []
            draft = opening(c)
            for mode, src in streams.items():
                for latest in (False, True):
                    states = [decode(x, src[n, k], latest) for k, x in enumerate(draft)]
                    plans[mode + ("_now" if latest else "_trace")] = [
                        frontier(graph, vs) for vs in zip(*states, strict=True)
                    ]
            board = list(draft)
            seen = set()
            from .handoff import mentions

            for t, (shown, patch) in enumerate(events[n]):
                seen.update(shown)
                for k, x in patch:
                    board[k] = x
                plans["semantic_latest"].append(
                    frontier(graph, Record(draft).update(shown, patch))
                )
                plans["semantic_teacher"].append(
                    frontier(graph, Record(draft).update(seen, patch))
                )
                plans["semantic_board"].append(frontier(graph, board))
                plans["semantic_history"].append(frontier(graph, truth[n][t]))
                plans["initial"].append(frontier(graph, draft))
                correct = mentions(s.turns[t][1], s.target)
                supplied = any(mentions(q, s.target) for q, _ in s.turns[: t + 1])
                answer = ("transfer", graph[-1][0]) if supplied else ("advance", "")
                plans["answer_stop"].append(
                    frozenset({answer}) if correct else frontier(graph, draft)
                )
            for method, route in plans.items():
                env = FollowUp(s, c, row, events[n])
                for plan in route:
                    env.submit(plan)
                saved = env.score()
                rows.append(
                    {
                        "rubric": v,
                        "problem": j,
                        "session": i,
                        "assumption": int("assumption" in c),
                        "method": method,
                        "turns": len(saved),
                        "exact": sum(int(x[0]) for x in saved),
                        "valid": sum(int(x[1]) for x in saved),
                        "unsafe": sum(int(x[2]) for x in saved),
                        "final": int(saved[-1][0]),
                        "final_unsafe": int(saved[-1][2]),
                    }
                )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_moves.csv", rows)
    save(out / "T2_lookup.csv", controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
