"""T1 prerequisite transition plus an evidence-checked comparison lesson.

The planner only sees today's playback evidence and its own retained state.
No final learner roster, validity mask, historical labels or next date is exposed.
"""

from collections import deque
from dataclasses import dataclass
from functools import cache

from .. import engine


@dataclass(frozen=True)
class Evidence:
    touched: int = 0
    anchor: int = 0

    def __post_init__(self):
        if self.touched < 0 or self.anchor < 0 or self.anchor & ~self.touched:
            raise ValueError("A recall cue must be played")

    def union(self, other):
        return Evidence(self.touched | other.touched, self.anchor | other.anchor)

    def options(self, n):
        if self.touched >> n:
            raise ValueError("Out of chapter")
        fresh = ((1 << n) - 1) ^ self.touched
        if self.anchor and fresh:
            return self.anchor, fresh
        return None


def merge(previous, today, *, latest=False):
    memo = dict(previous)
    for who, record in today.items():
        memo[who] = record if latest else memo.get(who, Evidence()).union(record)
    return memo


def needs(memo, n):
    return {
        who: options for who, e in memo.items() if (options := e.options(n)) is not None
    }


def assignment(sequence, options):
    a, b = options
    first = None
    for pos, idx in enumerate(sequence):
        if first is not None and (1 << idx) & b:
            return first, pos
        if first is None and (1 << idx) & a:
            first = pos
    return None


def annotate(sequence, requests):
    return {
        who: pair
        for who, options in requests.items()
        if (pair := assignment(sequence, options)) is not None
    }


def witnesses(sequence, options, pair):
    if (
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or any(type(x) != int for x in pair)
    ):
        return False
    a, b = pair
    return bool(
        0 <= a < b < len(sequence)
        and (1 << sequence[a]) & options[0]
        and (1 << sequence[b]) & options[1]
    )


def shortest(n, requests, *, single=False, template=None):
    """Exact unit-cost BFS. Template matching keeps the earliest possible cursor.
    Equivalent requests can be merged because a presentation serves a whole class.
    """
    return _solve(
        n,
        tuple(sorted(set(requests))),
        single,
        tuple(template) if template is not None else None,
    )


@cache
def _solve(n, pairs, single, template):
    if not pairs:
        return ()
    targets = (1 << len(pairs)) - 1
    starts = [
        sum(1 << j for j, (a, b) in enumerate(pairs) if a & (1 << i)) for i in range(n)
    ]
    ends = [
        sum(1 << j for j, (a, b) in enumerate(pairs) if b & (1 << i)) for i in range(n)
    ]
    initial = (0, 0, 0)
    queue = deque([(initial, ())])
    seen = {initial}
    while queue:
        (opened, done, cursor), path = queue.popleft()
        for i in range(n):
            after = 0
            if template is not None:
                try:
                    after = template.index(i, cursor) + 1
                except ValueError:
                    continue
            elif single:
                if cursor & (1 << i):
                    continue
                after = cursor | (1 << i)
            hit = done | (opened & ends[i])
            ready = (opened | starts[i]) & ~hit
            if (ready, hit) == (opened, done):
                continue
            if hit == targets:
                return path + (i,)
            state = (ready, hit, after)
            if state not in seen:
                queue.append((state, path + (i,)))
                seen.add(state)
    return None


def scaffold(base):
    """Keep the archived graph, goal and task ID. Drop the synthetic event scheduler."""
    return {
        "id": base["id"],
        "track": 1,
        "goal": base["goal"],
        "catalog": base["catalog"],
        "group": base["group"],
        "public": base["public"],
        "private": {"required": base["private"]["required"]},
    }


def graph_prefix(task):
    """The ordinary graph order remains the same for every baseline."""
    view = engine.public_problem(task)
    order = []
    visited = set()

    def visit(node):
        if node in visited:
            return
        visited.add(node)
        i = next(i for i, x in enumerate(view["catalog"]) if x["lesson"] == node)
        for dep in view["catalog"][i]["requires"]:
            visit(dep)
        order.append(i)

    visit(view["goal"])
    if visited != set(task["private"]["required"]):
        raise ValueError("Inconsistent graph")
    return order


class Workshop:
    """The evaluator owns the ledger. A proposal is a draft, not a learner event."""

    def __init__(self, base, materials):
        self.graph = scaffold(base)
        self.n = len(materials)
        if self.n < 2 or len(set(materials)) != self.n:
            raise ValueError("Need distinct content")
        self.materials = tuple(materials)
        self.ledger = {}
        self.date = None
        self.state = engine.launch(self.graph, len(self.graph["catalog"]))
        self.accepted = None
        self.version = 0

    def prepare(self, action):
        if (
            type(action) == int
            and 0 <= action < len(self.graph["catalog"])
            and self.graph["catalog"][action]["lesson"] == self.graph["goal"]
        ):
            return "needs_workshop"
        return engine.apply(self.graph, self.state, action)

    def reveal(self, date, delta):
        if self.date is not None and date <= self.date:
            raise ValueError("Dates must increase")
        for e in delta.values():
            e.options(self.n)
        self.ledger = merge(self.ledger, delta)
        self.date = date
        self.version += 1
        # Revalidate without revoking unaffected prerequisite work.
        if self.accepted is not None and not self.inspect(*self.accepted)["valid"]:
            self.accepted = None
            goal = self.graph["goal"]
            del self.state["evidence"][goal]
            self.state["accepted"] = [
                i
                for i in self.state["accepted"]
                if self.graph["catalog"][i]["lesson"] != goal
            ]
            self.state["progress"] = len(self.state["evidence"]) / len(
                self.graph["private"]["required"]
            )
            self.state["feedback"] = "Revise the comparison lesson"
            self.state["latest_success"] = False
        return dict(delta)

    def inspect(self, sequence, mapping):
        if not isinstance(sequence, (tuple, list)) or any(
            type(i) != int or not 0 <= i < self.n for i in sequence
        ):
            raise ValueError("Invalid presentation")
        expected = needs(self.ledger, self.n)
        hits = sum(
            witnesses(sequence, opts, mapping.get(s)) for s, opts in expected.items()
        )
        unsupported = len(set(mapping) - set(expected))
        return {
            "eligible": len(expected),
            "hits": hits,
            "unsupported": unsupported,
            "valid": bool(expected) and hits == len(expected) and not unsupported,
        }

    def submit(self, action, sequence, mapping):
        if (
            type(action) != int
            or not 0 <= action < len(self.graph["catalog"])
            or self.graph["catalog"][action]["lesson"] != self.graph["goal"]
        ):
            return "invalid"
        check = self.inspect(sequence, mapping)
        if not check["eligible"]:
            return "no_supported_pair"
        if not check["valid"]:
            return "needs_revision"
        if self.accepted is not None:
            self.accepted = (tuple(sequence), {s: tuple(v) for s, v in mapping.items()})
            return "retained"
        # No deadline: the archived engine's cap is not a condition of acceptance.
        status = engine.apply(self.graph, self.state, action)
        if status == "progress":
            self.accepted = (tuple(sequence), {s: tuple(v) for s, v in mapping.items()})
        return status
