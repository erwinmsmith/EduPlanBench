"""Breadth-first thought search and language-guided Monte Carlo tree search.

Each node represents a prefix of discrete educational actions. Hypothetical
feedback uses only public constraints and historical item probabilities.
No free trials of hidden outcomes. A real rejection invalidates the suffix.
"""

from __future__ import annotations
from math import log, sqrt
from dataclasses import dataclass, field
from .engine import C
from .world import Forecast


def propose(agent, world, path):
    allowed = [i for i, _, _ in world.options(path)]
    n = min(len(allowed), C["branch"])
    if n < 2:
        return allowed
    return agent.call(
        "propose",
        f'Assume the hypothetical prefix succeeded. Rank the {n} most promising different NEXT IDs from allowed. JSON {{"plan":[id,...]}}.',
        dict(prefix=path, allowed=allowed),
        allowed=allowed,
        size=n,
    )


def evaluate(agent, paths):
    return agent.call(
        "judge",
        f'Score each proposed continuation 0 to 10 for likely progress and logical order. Provide exactly {len(paths)} scores in the given order. JSON {{"scores":[...]}}.',
        dict(continuations=paths),
        count=len(paths),
    )


def breadth(agent, world, depth, logbook):
    frontier = [()]
    for _ in range(depth):
        paths = []
        for path in frontier:
            choices = propose(agent, world, path)
            if choices is None:
                return []
            paths.extend(path + (i,) for i in choices)
            if not choices and path:
                paths.append(path)
        if not paths:
            break
        values = evaluate(agent, paths)
        if values is None:
            return []
        agent.expanded += len(paths)
        frontier = sorted(paths, key=lambda x: values[paths.index(x)], reverse=True)[
            : C["beam_width"]
        ]
        logbook.append(dict(paths=paths, values=values, kept=frontier))
    return list(frontier[0])


@dataclass
class Node:
    path: tuple
    prior: float = 0.0
    visits: int = 0
    total: float = 0.0
    children: list = field(default_factory=list)

    def select(self):
        def ucb(child):
            if not child.visits:
                return float("inf")
            return child.total / child.visits + sqrt(
                2 * log(max(1, self.visits)) / child.visits
            )

        return max(self.children, key=ucb)


def expand(agent, world, node, logbook):
    ids = propose(agent, world, node.path)
    if ids is None:
        return False
    if not ids:
        return True
    paths = [node.path + (i,) for i in ids]
    values = evaluate(agent, paths)
    if values is None:
        return False
    node.children = [Node(path, v) for path, v in zip(paths, values)]
    agent.expanded += len(paths)
    logbook.append(dict(paths=paths, values=values))
    return True


def rollout(agent, world, leaf, depth):
    # Sample a public-model completion. When only the dialogue order is
    # unknown there is no oracle signal, so use the LM's prefix evaluation.
    path = leaf.path
    gains = []
    for j in range(depth):
        opts = world.options(path[:j])
        if not opts:
            break
        if j == len(path):
            i, g, _ = agent.rng.choices(
                opts, weights=[max(0.01, x[1]) if world.k != 2 else 1 for x in opts]
            )[0]
            path += (i,)
        else:
            g = next(g for i, g, _ in opts if i == path[j])
        if world.k != 2:
            gains.append(min(1.0, g))
    return (leaf.prior + sum(gains)) / (1 + len(gains))


def mcts(agent, world, depth, logbook):
    root = Node(())
    for _ in range(C["tree_visits"]):
        node = root
        chain = [root]
        while node.children:
            node = node.select()
            chain.append(node)
        if len(node.path) < depth and (node is root or node.visits):
            if not expand(agent, world, node, logbook):
                return []
            if node.children:
                node = node.select()
                chain.append(node)
        value = rollout(agent, world, node, depth)
        for ancestor in chain:
            ancestor.total += value
            ancestor.visits += 1
    node = root
    while node.children:
        logbook.append(
            dict(
                parent=node.path,
                visits=[x.visits for x in node.children],
                returns=[x.total for x in node.children],
            )
        )
        node = max(
            node.children, key=lambda c: (c.visits, c.total / max(1, c.visits), c.prior)
        )
    return list(node.path)


def deliberation(agent, s):
    world = Forecast(agent.pub, s, agent.ids, agent.rejected)
    depth = min(C["depth"], agent.window)
    detail = []
    search = breadth if agent.policy == "ToT" else mcts
    plan = search(agent, world, depth, detail)
    agent.debug.append(dict(step=agent.step, tree=detail, chosen=plan[:]))
    return plan
