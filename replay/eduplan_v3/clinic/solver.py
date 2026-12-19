"""Exact terminal planning and independent checks of the emitted policies."""

from dataclasses import dataclass
from hashlib import sha256
from math import prod
from pathlib import Path
from subprocess import run

from ..derivation.priority import project
from ..goals.solver import METHODS, Node, Policy
from .core import REPAIR, syllabus


@dataclass(frozen=True)
class Problem:
    counts: tuple
    batches: tuple
    parents: tuple
    risk: tuple
    joint: bool
    repair: bool = False

    def encode(self):
        rows = [f"{len(self.counts)} {int(self.joint)}"]
        rows.extend(
            f"{n} {y} {b} {m} {int(h)}"
            for (n, y), b, m, h in zip(
                self.counts, self.batches, self.parents, self.risk, strict=True
            )
        )
        return "\n".join(rows) + "\n"

    def option(self, mode):
        if mode not in ("base", "stack", "adaptive", "once") or (
            mode == "once" and not (self.repair and self.joint)
        ):
            raise ValueError(mode)
        return (
            ("bridge" if mode == "base" else "bridge-" + mode)
            if self.repair
            else ("" if mode == "base" else mode)
        )

    def digest(self, mode="base"):
        name = self.option(mode)
        return sha256(
            ((name + "\n" if name else "") + self.encode()).encode()
        ).hexdigest()

    def valid(self, j, used, failed):
        m = self.parents[j]
        gap = m & failed if self.repair else 0
        need = 0 if failed & 1 << j else gap if gap or self.risk[j] else m
        return m & used == need


def problem(req, past, counts, condition, joint, *, waves=()):
    cases = syllabus(req, condition, waves=waves if condition == "return" else ())
    if len(counts) != len(cases):
        raise ValueError("Missing counts")
    old = dict(past)

    def mask(xs):
        return sum(1 << req.cases.index(i) for i in xs)

    return Problem(
        counts,
        tuple(mask(c.packet) for c in cases),
        tuple(mask(c.sources) for c in cases),
        tuple(any(old.get(i) == 0 for i in c.earlier) for c in cases),
        joint,
        condition in REPAIR,
    )


def compile_solver(folder):
    exe = Path(folder) / "clinic"
    run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-O3",
            str(Path(__file__).with_name("search.cpp")),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def search(p, exe, cache=None, mode="base"):
    file = cache / p.digest(mode) if cache else None
    if file and file.exists():
        return file.read_text()
    opt = p.option(mode)
    args = [str(exe)] + (["--" + opt] if opt else [])
    answer = run(
        args, input=p.encode(), text=True, capture_output=True, check=True
    ).stdout
    if file:
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(answer)
    return answer


def stack_move(left, stack, j):
    if j in left:
        k = left.index(j)
        return left[k + 1 :], left[:k][::-1] + stack
    if not left and stack and j == stack[0]:
        return (), stack[1:]
    return None


def verify(p, answer, mode="base"):
    """Recompute each terminal utility on every path, even after an irreversible miss."""
    partial = mode == "adaptive"
    fields = answer.split()
    methods = METHODS[:1] if partial else METHODS
    if len(fields) != (3 if partial else 10):
        raise ValueError("Malformed policy")
    n = len(p.counts)
    mass = prod(a + b for a, b in p.counts)
    if int(fields[0]) != mass or mass <= 0:
        raise ValueError("Invalid normalization")
    values = dict(zip(methods, map(int, fields[1 : 1 + len(methods)]), strict=True))

    def order(s):
        a = tuple(ord(x) - 97 for x in s)
        if sorted(a) != list(range(n)):
            raise ValueError("Invalid permutation")
        return a

    priority = ()
    if not partial:
        priority = order(fields[6])
        order(fields[5])
        if (
            not values["adaptive"] >= values["defer"] >= values["fixed"]
            or values["adaptive"] < values["myopic"]
        ):
            raise ValueError("Dominance violation")

    def check(name, code):
        index = 0

        def walk(used, seen, gaps, left, queue, hits):
            nonlocal index
            if used.bit_count() == n:
                return None, 1, int(hits == n) if p.joint else hits
            at = used.bit_count() if name == "fixed" else index
            if at >= len(code):
                raise ValueError("Truncated tree")
            j = ord(code[at]) - 97
            if not 0 <= j < n or used & (1 << j):
                raise ValueError("Illegal case")
            index += 1
            if name == "defer":
                pair = (stack_move if mode == "stack" else project)(left, queue, j)
                if pair is None:
                    raise ValueError("Deferral violation")
                left, queue = pair
            node = Node(j, {})
            z = v = 0
            fresh = p.batches[j] & ~seen
            good = fresh
            while True:
                errors = fresh ^ good
                w = prod(
                    p.counts[i][int(bool(good & (1 << i)))]
                    for i in range(n)
                    if fresh & (1 << i)
                )
                ok = p.valid(j, used, gaps | errors)
                child, b, a = walk(
                    used | 1 << j, seen | fresh, gaps | errors, left, queue, hits + ok
                )
                node.children[errors] = child
                z += w * b
                v += w * a
                if good == 0:
                    break
                good = (good - 1) & fresh
            return node, z, v

        root, z, v = walk(0, 0, 0, priority, (), 0)
        if z != mass or v != values[name] or (name != "fixed" and index != len(code)):
            raise ValueError("Inconsistent policy")
        return root

    codes = [fields[2]] if partial else [*fields[7:], fields[5]]
    roots = {k: check(k, v) for k, v in zip(methods, codes, strict=True)}
    return Policy(roots, values, mass, priority)


def schedule(p, cold, first=None, supported=()):
    """Any requested before/after labels can be realized on a DAG."""
    left = set(range(len(p.counts)))
    topo = []
    while left:
        nxt = [
            j for j in sorted(left) if not any(p.parents[j] & (1 << i) for i in left)
        ]
        if not nxt:
            raise ValueError("Prerequisite cycle")
        topo.extend(nxt)
        left.difference_update(nxt)
    prefix = () if first is None else (first,)
    return (
        prefix
        + tuple(j for j in reversed(topo) if j != first and j in cold)
        + tuple(j for j in reversed(topo) if j != first and j in supported)
        + tuple(j for j in topo if j != first and j not in cold and j not in supported)
    )


def once_value(p, first):
    """Best expected utility if all remaining choices freeze after packet one.

    A target citing the first worked case can now succeed only by transfer.
    Every other orientation can be chosen independently. Revealed cases can
    be classified exactly. Unrevealed ones use their more likely role.
    """
    wins = []
    for j, (no, yes) in enumerate(p.counts):
        if not p.parents[j]:
            z = no + yes
        elif j == first:
            z = no + yes if p.risk[j] else no
        elif p.parents[j] & (1 << first):
            z = 0 if p.risk[j] else yes
        elif p.risk[j] or p.batches[first] & (1 << j):
            z = no + yes
        else:
            z = max(no, yes)
        wins.append(z)
    if p.joint:
        return prod(wins)
    mass = prod(sum(w) for w in p.counts)
    return sum(z * (mass // sum(w)) for z, w in zip(wins, p.counts, strict=True))


class Once:
    """At the first observation freeze a new order, ignoring subsequent grades."""

    def __init__(self, p, order=()):
        self.p = p
        self.order = order
        self.item = (
            order[0]
            if order
            else max(range(len(p.counts)), key=lambda i: once_value(p, i))
        )
        self.children = self

    def __getitem__(self, errors):
        if self.order:
            return Once(self.p, self.order[1:]) if len(self.order) > 1 else None
        p = self.p
        cold = {
            j
            for j, (no, yes) in enumerate(p.counts)
            if not p.parents[j] & (1 << self.item)
            and (
                p.risk[j]
                or (errors & (1 << j) if p.batches[self.item] & (1 << j) else no > yes)
            )
        }
        return Once(p, schedule(p, cold, self.item)[1:]) if len(p.counts) > 1 else None


def informed(p, failed, first=None):
    cold = {
        j
        for j in range(len(p.counts))
        if failed & (1 << j) or (not p.repair and p.risk[j])
    }
    supported = {
        j
        for j, m in enumerate(p.parents)
        if p.repair and j not in cold and (p.risk[j] or m & failed)
    }
    return schedule(p, cold, first, supported)


def verify_once(p, answer):
    """Reconstruct and score every paper independently of the prefix search."""
    z, v, i, *codes = answer.split()
    first = int(i)
    n = len(p.counts)
    if not (0 <= first < n) or int(z) != prod(sum(x) for x in p.counts):
        raise ValueError("Invalid one-revision plan")
    batch = p.batches[first]
    obs = [m for m in range(1 << n) if not m & ~batch]
    orders = {}
    root = Node(first, {})
    for mask, code in zip(obs, codes, strict=True):
        order = tuple(ord(c) - 97 for c in code)
        if sorted(order) != list(range(n)) or order[0] != first:
            raise ValueError("Invalid tail")
        orders[mask] = order
        root.children[mask] = Once(p, order[1:]) if n > 1 else None
    wins = 0
    for e in range(1 << n):
        u = 0
        for j in orders[batch & e]:
            if not p.valid(j, u, e):
                break
            u |= 1 << j
        else:
            wins += prod(pair[int(not (e & 1 << k))] for k, pair in enumerate(p.counts))
    if int(v) != wins:
        raise ValueError("One-revision value mismatch")
    return wins, root
