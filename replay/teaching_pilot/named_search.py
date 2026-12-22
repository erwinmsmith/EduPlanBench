"""Language Agent Tree Search. Branches are private copies of PUBLIC state only."""

import hashlib
import random
from dataclasses import dataclass, field
from math import log, sqrt

from .workshop_actor import dump


@dataclass
class Branch:
    world: object
    parent: object = None
    move: tuple = ()
    reward: float = 0.0
    visits: int = 0
    total: float = 0.0
    children: list = field(default_factory=list)
    outcome: object = None
    path: tuple = ()

    def uct(self):
        if not self.visits:
            return float("inf")
        return self.total / self.visits + sqrt(
            2 * log(max(1, self.parent.visits)) / self.visits
        )

    def backup(self, v):
        x = self
        while x:
            x.total += v
            x.visits += 1
            x = x.parent


def expand(a, node, rng):
    from .named_policy import FORMAT

    state = node.world
    if len(state.choices) == 1:
        ids = [(0,)]
    else:
        obj = a.call(
            "propose",
            'Propose distinct plausible next actions for a language agent tree search. Sample up to five alternatives. Give a brief teaching intent for each. Return {"candidates":[{"intent":str,"pick":[ids]}]}.'
            + FORMAT,
            dict(
                observation=state.info,
                path=node.path,
                reflection=a.reflections,
                real_history=a.history,
            ),
        )
        rows = obj.get("candidates")
        ids = list(
            dict.fromkeys(
                k
                for row in (rows if isinstance(rows, list) else [])
                if isinstance(row, dict) and (k := state.bind(row.get("pick")))
            )
        )[:5]
    if not ids:
        return
    public = []
    for k in ids:
        nxt, obs = state.run_forecast(k, rng)
        nextstep = {"action": [state.choices[i] for i in k], "result": obs}
        child = Branch(nxt, node, k, outcome=obs, path=node.path + (nextstep,))
        node.children.append(child)
        public.append(
            dict(
                id=len(public),
                **nextstep,
                remaining=(nxt.info["remaining"] if nxt else 0),
                next_options=len(nxt.choices) if nxt else 0,
            )
        )
    obj = a.call(
        "evaluate",
        'Evaluate each projected branch separately on a 0 to 1 scale for reaching the teaching goal from this state. Forecasts are uncertain. A branch stopping for an unseen reply can still earn credit. Return {"values":[number,...]} in branch order.',
        dict(
            observation=state.info,
            branches=public,
            path=node.path,
            reflections=a.reflections,
        ),
    )
    scores = obj.get("values")
    if (
        not isinstance(scores, list)
        or len(scores) != len(public)
        or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in scores)
    ):
        a.record("invalid_evaluation")
        scores = a.call(
            "branch_values",
            'Re-score just the supplied projected branches in order on a scale of 0 to 1. Return {"values":[number,...]} with exactly '
            + str(len(public))
            + " values.",
            dict(branches=public, path=node.path, observation=state.info),
        ).get("values")
        if (
            not isinstance(scores, list)
            or len(scores) != len(public)
            or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in scores)
        ):
            node.children.clear()
            return
    for k, v in zip(node.children, scores, strict=True):
        k.reward = v
    a.record(
        "expand_search",
        depth=len(node.path),
        actions=ids,
        values=scores,
        transitions=[c.outcome for c in node.children],
    )


def search(a, state):
    if a.history and a.history[-1]["observation"].get("failed"):
        note = a.call(
            "reflect",
            'Review the last failed intervention and its observed result. Give a short strategy correction for future choices as {"reflection":str}.',
            dict(last=a.history[-1], lessons=a.reflections),
        )
        if note.get("reflection"):
            a.reflections.append(str(note["reflection"]))
    seed = int(hashlib.sha256(dump(state.info).encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    root = Branch(state)
    expand(a, root, rng)
    if not root.children:
        return None
    # Root coverage, then UCT revisits. The search horizon follows the
    # reference rollout depth. Search never receives a private target grade.
    depth = min(4, state.info["remaining"])
    limit = len(root.children) + depth
    for _ in range(limit):
        node = root
        while node.children:
            node = max(node.children, key=lambda x: (x.uct(), x.reward))
            if not node.visits:
                break
        while node.world is not None and len(node.path) < depth:
            if not node.children:
                expand(a, node, rng)
            if not node.children:
                break
            node = max(node.children, key=lambda x: x.reward)
        # Include all predecessor edge values on revisits, too.
        rewards = []
        p = node
        while p.parent is not None:
            rewards.append(p.reward)
            p = p.parent
        score = sum(rewards) / len(rewards)
        node.backup(score)
        a.record(
            "backup",
            depth=len(node.path),
            value=score,
            root_visits=root.visits,
            counts=[x.visits for x in root.children],
        )
        if depth == 1 or all(x.world is None for x in root.children):
            if all(x.visits for x in root.children):
                break
    best = max(
        root.children, key=lambda x: (x.visits, x.total / max(x.visits, 1), x.reward)
    )
    a.record("commit_search", choice=best.move, visits=best.visits, total=root.visits)
    return best.move
