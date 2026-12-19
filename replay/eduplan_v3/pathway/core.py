"""Online teacher and evaluator. Each lesson, including prerequisites, needs evidence."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .. import engine
from ..bridge.core import graph_prefix, scaffold


class Record:
    def __init__(self):
        self.seen = defaultdict(set)
        self.answers = defaultdict(dict)

    def observe(self, delta):
        for x, (cues, grades) in delta.items():
            self.seen[x].update(cues)
            for q, y, refs in grades:
                # Neither a new question nor a new day erases an earlier error.
                self.answers[x][q] = (y, frozenset(r[0] for r in refs))


@dataclass(frozen=True)
class Need:
    node: str
    mode: str
    key: str


def needs(materials, memory):
    """All pending exercises, otherwise one retrieval or a grounded introduction."""
    out = {}
    for x, lectures in materials.items():
        answers = memory.answers.get(x, {})
        errors = {q: vs for q, (y, vs) in answers.items() if not y}
        if errors:
            for q, options in errors.items():
                out[Need(x, "correct", q)] = options
        elif answers:
            # The teacher can choose any one successful comparison for this node.
            out[Need(x, "retrieve", "")] = frozenset(
                v for y, vs in answers.values() for v in vs
            )
        elif memory.seen.get(x):
            out[Need(x, "recall", "")] = frozenset(memory.seen[x])
        else:
            out[Need(x, "introduce", "")] = frozenset(lectures)
    return out


def action(need, v, memory):
    ref = need.key
    if need.mode == "retrieve":
        ref = min(
            q for q, (y, vs) in memory.answers[need.node].items() if y and v in vs
        )
    return (need.mode, ref, v)


def render(choices, memory):
    proposals = defaultdict(list)
    for req, v in choices.items():
        proposals[req.node].append(action(req, v, memory))
    return {x: tuple(sorted(items)) for x, items in proposals.items()}


def valid(x, plan, requirements, memory):
    if not isinstance(plan, (tuple, list)) or not plan:
        return False
    expected = {r for r in requirements if r.node == x}
    for item in plan:
        if (
            not isinstance(item, (tuple, list))
            or len(item) != 3
            or not all(type(a) is str for a in item)
        ):
            return False
        mode, q, v = item
        req = Need(x, mode, q if mode != "retrieve" else "")
        if req not in expected or v not in requirements[req]:
            return False
        if mode == "retrieve":
            y, ref = memory.answers[x].get(q, (False, ()))
            if not y or v not in ref:
                return False
        expected.remove(req)
    return not expected


class Pathway:
    """Evaluator-only state. A revision never fabricates a new answer."""

    def __init__(self, task, materials):
        self.task = scaffold(task)
        if set(materials) != set(self.task["private"]["required"]) or not all(
            materials.values()
        ):
            raise ValueError("Unbacked prerequisite path")
        self.materials = materials
        self.memory = Record()
        self.day = None
        self.plan = {}
        self.delivery = ()
        self.order = graph_prefix(self.task)
        self._reset()

    def _reset(self):
        self.state = engine.launch(self.task, len(self.task["catalog"]))
        self.requirements = needs(self.materials, self.memory)

    def reveal(self, day, delta):
        if not delta or self.day is not None and day <= self.day:
            raise ValueError("Non-increasing date")
        for x, (played, items) in delta.items():
            if x not in self.materials or not set(played) <= set(self.materials[x]):
                raise ValueError("Unknown playback")
            keys = set()
            for q, y, refs in items:
                if (
                    not q
                    or q in keys
                    or y not in (0, 1)
                    or not refs
                    or any(r[0] not in self.materials[x] for r in refs)
                ):
                    raise ValueError("Unverified exercise")
                keys.add(q)
        self.day = day
        self.delivery = ()
        self.memory.observe(delta)
        self._reset()
        # Keep valid drafts downstream, but block their execution until upstream repairs pass.
        self.plan = {
            x: p
            for x, p in self.plan.items()
            if valid(x, p, self.requirements, self.memory)
        }
        self._resume()
        return self.observe_copy(delta)

    @staticmethod
    def observe_copy(delta):
        return {
            x: (
                tuple(vs),
                tuple((q, y, tuple(tuple(r) for r in refs)) for q, y, refs in qs),
            )
            for x, (vs, qs) in delta.items()
        }

    def _resume(self):
        for i in self.order:
            row = self.task["catalog"][i]
            x = row["lesson"]
            if x not in self.plan or x in self.state["evidence"]:
                continue
            if not set(row["requires"]) <= self.state["evidence"].keys():
                continue
            if engine.apply(self.task, self.state, i) != "progress":
                raise RuntimeError(x)

    def teach(self, i, proposals):
        if (
            self.day is None
            or type(i) is not int
            or not 0 <= i < len(self.task["catalog"])
        ):
            return "invalid"
        x = self.task["catalog"][i]["lesson"]
        if x not in self.materials or not valid(
            x, proposals, self.requirements, self.memory
        ):
            return "unverified"
        if x in self.state["evidence"]:
            self.plan[x] = tuple(tuple(a) for a in proposals)
            return "revised"
        status = engine.apply(self.task, self.state, i)
        if status == "progress":
            self.plan[x] = tuple(tuple(a) for a in proposals)
            self._resume()
        return status

    def execute(self, plan, sequence=None):
        """Validate a replacement delivery schedule atomically, retaining the ledger."""
        if self.day is None or set(plan) != set(self.materials):
            return False
        index = {self.task["catalog"][i]["lesson"]: i for i in self.order}
        sequence = tuple(index) if sequence is None else tuple(sequence)
        if len(sequence) != len(index) or set(sequence) != set(index):
            return False
        state = engine.launch(self.task, len(self.task["catalog"]))
        for x in sequence:
            if not valid(x, plan[x], self.requirements, self.memory):
                return False
            if engine.apply(self.task, state, index[x]) != "progress":
                return False
        if state["progress"] != 1:
            return False
        self.delivery = sequence
        self.state = state
        self.plan = {x: tuple(tuple(a) for a in plan[x]) for x in sequence}
        return True


def cost(plan, prices):
    return sum(prices[v] for v in set(plan.values()))


@lru_cache(maxsize=32768)
def _solve(rows):
    # One preparation cost per distinct lecture, independent of how often it is cited.
    columns = defaultdict(int)
    prices = {}
    for i, row in enumerate(rows):
        for v, price in row:
            if price <= 0:
                raise ValueError("Invalid material cost")
            columns[v] |= 1 << i
            prices[v] = price

    @lru_cache(None)
    def visit(mask):
        if not mask:
            return 0, (), frozenset()
        pivot = min(
            (i for i in range(len(rows)) if mask >> i & 1), key=lambda i: len(rows[i])
        )
        best = None
        ties = set()
        for v, c in rows[pivot]:
            remaining = mask & ~columns[v]
            bound = prices[v]
            if best is not None and bound > best:
                continue
            rest, used, all_used = visit(remaining)
            if best is None or c + rest < best:
                best = c + rest
                picks = (v,) + used
                ties = set()
            if c + rest == best:
                ties.add(v)
                ties.update(all_used)
        return best, picks, frozenset(ties)

    return visit((1 << len(rows)) - 1)


def exact(reqs, prices, keep=None):
    """Return a witness and, for each request, every case possible at minimum cost."""
    allowed = {
        r: (frozenset([keep[r]]) if keep and keep.get(r) in vs else vs)
        for r, vs in reqs.items()
    }
    rows = tuple(
        sorted({tuple(sorted((v, prices[v]) for v in vs)) for vs in allowed.values()})
    )
    if rows and not rows[0]:
        raise ValueError("No supported case")
    optimum, picks, ties = _solve(rows)
    witness = {r: next(v for v in picks if v in vs) for r, vs in allowed.items()}
    if cost(witness, prices) != optimum:
        raise RuntimeError("Inconsistent witness")
    return witness, {r: ties & vs for r, vs in allowed.items()}


def local(reqs, prices):
    blocks = defaultdict(dict)
    for r, vs in reqs.items():
        blocks[r.node][r] = vs
    return {
        r: v for group in blocks.values() for r, v in exact(group, prices)[0].items()
    }


def greedy(reqs, prices):
    # Every round chooses by cost per newly covered request, using current evidence.
    by_video = defaultdict(set)
    for r, vs in reqs.items():
        for v in vs:
            by_video[v].add(r)
    remaining = set(reqs)
    plan = {}
    while remaining:
        active = {
            v: remaining & needs
            for v, needs in by_video.items()
            if not remaining.isdisjoint(needs)
        }
        v = min(active, key=lambda v: (Fraction(prices[v], len(active[v])), v))
        for r in active[v]:
            plan[r] = v
        remaining -= active[v]
    return plan
