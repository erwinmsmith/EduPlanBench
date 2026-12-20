"""Diagnose a reply before opening the next recorded tutoring choices."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from construct_audit.dialogue import save

from .branch_tutor import (
    Tutor,
    canonical,
    choices,
    evaluate,
    exact_graph,
    forks,
    groups,
    state_graph,
)
from .worksheet import derive, frontier, original


def annotations():
    def load(file):
        return json.loads(Path(__file__).with_name(file + ".json").read_text())

    return [
        *zip(load("worksheets"), load("branches"), strict=True),
        *((s, s) for s in load("continued_cases")),
    ]


def landmarks(case, spec):
    """What repair is appropriate after *this* reply? The evaluator owns this ledger."""
    for i, row in enumerate(spec["sessions"]):
        source = case if row.get("base") else row
        board = list(case["draft"])
        leaked = False
        for j, changes in enumerate(source["replies"]):
            for col, v in changes.items():
                board[int(col)] = v
            leaked |= j in source.get("disclosures", ())
            yield (i, j), frontier(case["steps"], board, leaked)


class Revision:
    """Only a supplied diagnosis unlocks the next menu, even for an incorrect diagnosis."""

    def __init__(self, graph, draw, targets):
        self.env = Tutor(graph, draw)
        self.pending = False
        self.targets = targets
        self.evaluation = []

    def show(self):
        if self.pending:
            raise RuntimeError("Record the next instructional need first")
        return self.env.observe()

    def ask(self, question):
        if self.pending:
            raise RuntimeError("Missing diagnosis")
        reply = self.env.step(question)
        self.pending = reply is not None
        return reply

    def diagnose(self, move):
        if not self.pending:
            raise RuntimeError("No pending reply")
        path = self.env.path
        self.evaluation.append(
            int(move in self.targets[path[-1].source, len(path) - 1])
        )
        self.pending = False

    def result(self):
        if self.pending:
            raise RuntimeError("Last reply still pending")
        return self.env.grade(), tuple(self.evaluation)


def goals(g, case):
    """A teacher picks an instructional objective, not the logged realization."""
    agendas = json.loads(Path(__file__).with_name("tutorial_goals.json").read_text())
    result = dict(g)
    for node, edges in g.items():
        if not node or node[0] == "local":
            continue
        names = {}
        for t, ids, name in agendas[case["unit"]]:
            if t != node[0]:
                continue
            for i in ids:
                if i in names:
                    raise ValueError("Duplicate session")
                names[i] = name
        if set(names) != {e.source for e in edges}:
            raise ValueError("Unmapped intervention")
        result[node] = [replace(e, question=names[e.source]) for e in edges]
    return result


def transcript_bound(graph, targets):
    # Even an in-sample lookup of the complete sequence of high-level teacher
    # actions must give one answer to all replies under the same action prefix.
    actions = defaultdict(dict)
    for node, edges in graph.items():
        t = (node[-1] if node[0] == "local" else node[0]) if node else 0
        for e in edges:
            actions[e.source][t] = e.question
    groups = defaultdict(list)
    for source, agenda in actions.items():
        for t in range(len(agenda)):
            groups[tuple(agenda[j] for j in range(t + 1))].append(targets[source, t])
    return sum(
        max(Counter(m for moves in rows for m in moves).values())
        for rows in groups.values()
    )


def forced_turns(seq, targets, graph):
    """Compare identical source exposures. Keep the full intent and depth known.
    A level tied by student replies cannot be separated without observing them.
    """
    pools = defaultdict(list)
    teacher = defaultdict(list)
    for i, s in enumerate(seq):
        opening = next(e.question for e in graph[()] if e.source == i)
        for t in range(len(s)):
            pools[opening, t].append(targets[i, t])
            teacher[opening, tuple(q for q, r in s[1 : t + 1])].append(targets[i, t])

    def best(rows):
        return max(Counter(a for s in rows for a in s).values())

    return {
        "replies": sum(map(len, seq)),
        "constant": best(targets.values()),
        "teacher_history": sum(best(rs) for rs in teacher.values()),
        "intent_turn": sum(best(rs) for rs in pools.values()),
        "shared": sum(len(rs) for rs in pools.values() if len(rs) > 1),
        "ambiguous": sum(best(rs) < len(rs) for rs in pools.values()),
        "no_update": sum(
            sum(min(targets[i, 0]) in targets[i, j] for j in range(len(s)))
            for i, s in enumerate(seq)
        ),
    }


def audit_routes(graph, case, targets, rule):
    """Commit on every reply. Use the actual environment for each path and
    integrate alternative replies to identical interventions by multiplicity.
    """

    def paths(node=(), past=(), probability=1.0):
        if node not in graph:
            yield past, probability
            return
        menu = choices(graph[node])
        select = min if rule == "shortest" else max
        a = select(menu, key=lambda s: (len(s), s))
        for edge in menu[a]:
            yield from paths(edge.following, (*past, edge), probability / len(menu[a]))

    initial = min(frontier(case["steps"], case["draft"], False))
    goal = case["steps"][-1][0]
    answer = str(derive(case["steps"])[goal])

    def appears(s):
        return (
            re.search(rf"(?<![\d.]){re.escape(answer)}(?!\d)", s.replace(",", ""))
            is not None
        )

    totals = Counter()
    for edges, weight in paths():
        for mode in ("initial", "number", "number_memory"):
            it = iter(edges)

            def draw(menu, it=it):
                return next(it)

            env = Revision(graph, draw, targets)
            supplied = False
            while (view := env.show()) is not None:
                _, menu = view
                choose = min if rule == "shortest" else max
                a = choose(menu, key=lambda s: (len(s), s))
                reply = env.ask(a)
                supplied |= appears(a)
                move = initial
                if mode != "initial":
                    if appears(reply):
                        move = (
                            "transfer"
                            if (supplied if mode == "number_memory" else appears(a))
                            else "close",
                            "",
                        )
                    elif re.search(r"=\s*\d", reply):
                        move = ("check", goal)
                env.diagnose(move)
            terminal, hits = env.result()
            totals[mode] += weight * sum(hits)
        totals["slots"] += weight * len(edges)
        totals["terminal"] += weight * terminal
    return dict(totals)


def study(bank, source, out):
    specs = annotations()
    raw = original(bank, source)
    detail = []
    played = []
    decisions = []
    for j, ((k, _, sessions), (case, spec)) in enumerate(
        zip(groups(bank, source), specs)
    ):
        r, _, answer = next(raw)
        value = list(derive(case["steps"]).values())[-1]
        if (
            not k.startswith(case["unit"])
            or k != r["unit"]
            or value != Fraction(answer.strip().split()[-1])
        ):
            raise ValueError("Invalid case or reference")
        merged = state_graph(sessions, case, spec)
        g = canonical(merged, spec)
        targets = dict(landmarks(case, spec))
        strict = exact_graph(sessions)
        for node, edges in strict.items():
            strict[node] = [
                replace(
                    e,
                    correct=("close", "") in targets[e.source, len(node)],
                    disclosed=("transfer", "") in targets[e.source, len(node)],
                )
                for e in edges
            ]
        meta = {
            "sample": "first" if j < 10 else "extension",
            "problem": j,
            "assumption": int("assumption" in case),
        }
        agenda = goals(g, case)
        f = forks(g)
        broad = forks(agenda)
        assert transcript_bound(agenda, targets) <= transcript_bound(g, targets)
        detail.append(
            dict(
                **meta,
                sessions=len(sessions),
                opening=f["opening"],
                exact_later=forks(strict)["later"],
                later=f["later"],
                different=f["later_distinct"],
                immediate=f["later_changes_grade"],
                goal_forks=broad["later"],
                goal_history=transcript_bound(agenda, targets),
                **forced_turns(sessions, targets, g),
            )
        )
        for rule in ("shortest", "longest"):
            row = audit_routes(agenda, case, targets, rule)
            assert abs(row["terminal"] - evaluate(agenda, rule, value)[0]) < 1e-9
            decisions.append(dict(**meta, rule=rule, **row))
        for name, graph in [("exact", strict), ("intent", g), ("goal", agenda)]:
            for rule in (
                "shortest",
                "longest",
                "number_stop",
                "uniform",
                "never_stop_upper",
                "hindsight",
            ):
                score, turns, changed = evaluate(graph, rule, value)
                played.append(
                    dict(
                        **meta,
                        graph=name,
                        rule=rule,
                        solved=score,
                        steps=turns,
                        source_switch=changed,
                    )
                )
    assert len(detail) == len(specs)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_coverage.csv", detail)
    save(out / "T2_replay.csv", played)
    save(out / "T2_diagnosis.csv", decisions)
    for sample in ("first", "extension"):
        print(
            sample,
            {
                k: sum(r[k] for r in detail if r["sample"] == sample)
                for k in detail[0]
                if k not in ("problem", "sample")
            },
        )
        print(
            {
                rule: sum(
                    r["solved"]
                    for r in played
                    if r["sample"] == sample
                    and r["rule"] == rule
                    and r["graph"] == "intent"
                )
                for rule in {x["rule"] for x in played}
            }
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("bank", "source", "out"):
        p.add_argument(key, type=Path)
    study(**vars(p.parse_args()))
