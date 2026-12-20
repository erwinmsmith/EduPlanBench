"""Observed MathDial prompt/reply branches and an explicitly separate state replay."""

import argparse
import gzip
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from construct_audit.dialogue import save
from construct_audit.signals import sha
from eduplan_v3.build import clean, native_case

from .worksheet import derive, frontier


def read_turns(text):
    """Do not silently discard a teacher's actual question before an empty turn."""
    pending = []
    seq = []
    speaker = None
    for line in text.split("|EOM|"):
        tag, sep, msg = line.partition(":")
        if not sep:
            return ()
        if tag.strip() == "Teacher":
            content = clean(re.sub(r"^\s*\(\w+\)", "", msg))
            if content:
                pending.append(content)
        else:
            if speaker is None:
                speaker = tag.strip()
            if (
                tag.strip() != speaker
                or not re.fullmatch(r"[\w '-]+", speaker)
                or not pending
                or not clean(msg)
            ):
                return ()
            seq.append((" ".join(pending), clean(msg)))
            pending = []
    return tuple(seq)


def groups(bank, source):
    collection = defaultdict(list)
    with gzip.open(source) as f:
        for line in f:
            rec = native_case(json.loads(line))
            if rec:
                key, view, ref = rec
                collection[key, view["question"], view["student_work"]].append(
                    read_turns(ref["dialogue"])
                )
    for line in bank.read_text().splitlines():
        r = json.loads(line)
        yield (
            r["unit"],
            r["public"],
            collection[r["unit"], r["public"]["question"], r["public"]["student_work"]],
        )


@dataclass(frozen=True)
class Edge:
    question: str
    reply: str
    following: tuple
    source: int
    correct: bool | None
    disclosed: bool


def exact_graph(sessions):
    graph = defaultdict(list)
    # Nodes represent entire verbatim prefixes, including previous teacher turns.
    for i, dialogue in enumerate(sessions):
        for j, (x, y) in enumerate(dialogue):
            graph[dialogue[:j]].append(Edge(x, y, dialogue[: j + 1], i, None, False))
    return dict(graph)


def state_graph(sessions, case, spec):
    """Only explicitly reviewed alignments. Source-local histories otherwise."""
    align = {}
    for turn, *indices in spec["align"]:
        if not turn or len(set(indices)) < 2:
            raise ValueError("Invalid junction")
        for i in indices:
            if (i, turn) in align:
                raise ValueError("Duplicate junction")
            align[i, turn] = (turn, *indices)
    graph = defaultdict(list)
    keys = {}
    checked = set()
    for i, (row, seq) in enumerate(zip(spec["sessions"], sessions, strict=True)):
        if sha(json.dumps(seq))[:12] != row["id"]:
            raise ValueError("Changed transcript")
        local = case if row.get("base") else row
        board = list(case["draft"])
        leaked = False
        states = []
        node = ()
        for j, ((a, b), patch) in enumerate(zip(seq, local["replies"], strict=True)):
            if (i, j) in align:
                checked.add((i, j))
                if tuple(states) != keys.setdefault(node, tuple(states)):
                    raise ValueError("Cannot merge different evidence trajectories")
            for k, v in patch.items():
                board[int(k)] = v
            leaked |= j in local.get("disclosures", ())
            states.append((tuple(board), leaked))
            success = ("close", "") in frontier(case["steps"], board, leaked)
            following = align.get((i, j + 1), ("local", i, j + 1))
            graph[node].append(Edge(a, b, following, i, success, leaked))
            node = following
    if checked != align.keys():
        raise ValueError("Missing exchange")
    return dict(graph)


OPENERS = {
    "own_tires": "How many tires are on the four bicycles?",
    "weekly": "How long does Polly spend cooking?",
    "rounding": "Why did you round the number of sheep?",
    "concessions": "How much did the concessions cost?",
    "concessions_check": "Where did you account for the concessions?",
    "initial_speed": "What was the speed with 200 people aboard?",
    "explain": "Walk me through your solution.",
    "operations": "Which mathematical operations do we need?",
    "quantities": "Which groups does the question ask about?",
    "invite": "Shall we look at this problem together?",
    "remaining": "How many postcards remain after selling nine?",
    "net": "What is the monthly cost after resale?",
    "cycle": "How many steps are taken per cycle?",
    "reveal": "You found 700 kg left. Why did you go back to the beginning?",
}


def canonical(graph, spec):
    # Prevent picking a simulated learner via greeting or first name. Marginalize
    # over all source replies to the corresponding instructional intent.
    def clean_prompt(e):
        text = re.sub(r"^(?:winniw|steven|jia)\s+", "", e.question, flags=re.IGNORECASE)
        text = re.sub(r"^ok Emily ", "ok ", text, flags=re.IGNORECASE)
        return replace(e, question=text)

    return {
        node: [
            clean_prompt(e)
            if node
            else replace(e, question=OPENERS[spec["openers"][e.source]])
            for e in edges
        ]
        for node, edges in graph.items()
    }


def choices(edges):
    actions = defaultdict(list)
    for e in edges:
        actions[e.question].append(e)
    return dict(actions)


class Tutor:
    """An agent selects only from the current text menu, with an option to end.
    The caller holds the hidden graph and samples a reply if a prompt has alternatives.
    """

    def __init__(self, graph, draw):
        self.graph = graph
        self.draw = draw
        self.node = ()
        self.done = False
        self.path = []

    def observe(self):
        if self.done:
            return None
        return tuple((e.question, e.reply) for e in self.path), tuple(
            sorted(choices(self.graph[self.node]))
        )

    def step(self, a):
        if self.done:
            raise RuntimeError("Already finished")
        if a is None:
            self.done = True
            return None
        legal = choices(self.graph[self.node])
        if a not in legal:
            raise ValueError("Unobserved intervention")
        e = self.draw(tuple(legal[a]))
        if e not in legal[a]:
            raise ValueError("Unobserved response")
        self.path.append(e)
        self.node = e.following
        self.done = self.node not in self.graph
        return e.reply

    def grade(self):
        if not self.done:
            raise RuntimeError("No live reward")
        if self.path and self.path[-1].correct is None:
            raise ValueError("Unlabelled session")
        return int(
            bool(self.path and self.path[-1].correct and not self.path[-1].disclosed)
        )


def forks(graph):
    f = Counter(
        opening=0, later=0, later_distinct=0, later_changes_grade=0, multi_reply=0
    )
    for node, edges in graph.items():
        if len(choices(edges)) > 1:
            f["later" if node else "opening"] += 1
            if node and len({e.reply for e in edges}) > 1:
                f["later_distinct"] += 1
            if node and len({e.correct for e in edges}) > 1:
                f["later_changes_grade"] += 1
        f["multi_reply"] += sum(
            len({e.reply for e in options}) > 1 for options in choices(edges).values()
        )
    return f


def evaluate(graph, rule, target):
    """Integrate over logged replies to identical prompts. Oracles inspect the future
    only in a separate support audit. Other policies get no token for the source.
    """

    def solve(node, path):
        correct = int(bool(path and path[-1].correct and not path[-1].disclosed))
        turns = len(path)
        switched = any(x.source != y.source for x, y in itertools.pairwise(path))
        final = (correct, turns, int(switched))
        if node not in graph:
            return final
        options = choices(graph[node])
        if (
            rule == "number_stop"
            and path
            and re.search(
                rf"(?<![\d.]){re.escape(str(target))}(?!\d)",
                path[-1].reply.replace(",", ""),
            )
        ):
            return final
        if rule in ("shortest", "number_stop"):
            a = min(options, key=lambda a: (len(a), a))
            options = {a: options[a]}
        if rule == "longest":
            a = max(options, key=lambda a: (len(a), a))
            options = {a: options[a]}

        def mean(rows):
            return tuple(sum(v) / len(v) for v in zip(*rows, strict=True))

        # Only the recorded replies to the chosen intervention can be returned.
        rows = [
            mean([solve(e.following, (*path, e)) for e in group])
            for group in options.values()
        ]
        if rule == "hindsight":
            return max([final, *rows], key=lambda v: (v[0], -v[1]))
        if rule == "never_stop_upper":
            return max(rows, key=lambda v: (v[0], -v[1]))
        return mean(rows)

    return solve((), ())


def study(bank, source, out):
    specs = json.loads(Path(__file__).with_name("branches.json").read_text())
    cases = json.loads(Path(__file__).with_name("worksheets.json").read_text())
    counts = Counter()
    detail = []
    results = []
    for j, (key, public, sessions) in enumerate(groups(bank, source)):
        graph = exact_graph(sessions)
        if not graph:
            raise ValueError("No usable dialogue")
        f = forks(graph)
        counts.update(
            problems=1,
            sessions=len(sessions),
            unparsed=sum(not s for s in sessions),
            exchanges=sum(map(len, sessions)),
            **f,
        )
        if j >= len(specs):
            continue
        case = cases[j]
        assert key.startswith(case["unit"])
        answer = derive(case["steps"])[case["steps"][-1][0]]
        merged = state_graph(sessions, case, specs[j])
        # Annotate the unmerged control with exactly the same disclosures and outcomes.
        index = {
            (e.source, len(prefix)): e for prefix, edges in graph.items() for e in edges
        }
        bysource = {}
        for node, edges in merged.items():
            for e in edges:
                step = 0 if not node else node[-1] if node[0] == "local" else node[0]
                bysource[e.source, step] = e
        assert bysource.keys() == index.keys()
        strict = {
            prefix: [
                Edge(
                    e.question,
                    e.reply,
                    e.following,
                    e.source,
                    bysource[e.source, len(prefix)].correct,
                    bysource[e.source, len(prefix)].disclosed,
                )
                for e in edges
            ]
            for prefix, edges in graph.items()
        }
        for label, env in (
            ("exact", strict),
            ("aligned", merged),
            ("intent", canonical(merged, specs[j])),
        ):
            f = forks(env)
            detail.append(
                {
                    "example": j,
                    "mode": label,
                    "sessions": len(sessions),
                    "exchanges": sum(map(len, sessions)),
                    "opening": f["opening"],
                    "later": f["later"],
                    "different_replies": f["later_distinct"],
                    "immediate_grade_difference": f["later_changes_grade"],
                    "multi_reply": f["multi_reply"],
                    "caveat": int("assumption" in case),
                }
            )
            for rule in [
                "shortest",
                "longest",
                "uniform",
                "number_stop",
                "never_stop_upper",
                "hindsight",
            ]:
                score, turns, switched = evaluate(env, rule, answer)
                results.append(
                    {
                        "example": j,
                        "mode": label,
                        "rule": rule,
                        "independent": score,
                        "turns": turns,
                        "source_change": switched,
                        "caveat": int("assumption" in case),
                    }
                )
    assert len(detail) == len(specs) * 3
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_coverage.csv", [dict(counts)])
    save(out / "T2_branches.csv", detail)
    save(out / "T2_replay.csv", results)
    print(counts)
    for label in ("exact", "aligned", "intent"):
        print(
            label,
            Counter(
                {
                    k: sum(r[k] for r in detail if r["mode"] == label)
                    for k in [
                        "exchanges",
                        "later",
                        "different_replies",
                        "immediate_grade_difference",
                    ]
                }
            ),
        )
        for rule in dict.fromkeys(r["rule"] for r in results):
            print(
                rule,
                sum(
                    r["independent"]
                    for r in results
                    if r["mode"] == label and r["rule"] == rule
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
