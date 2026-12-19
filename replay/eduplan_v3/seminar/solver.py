"""Compile sealed response trees from course structure and old frequencies only."""

import subprocess
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from pathlib import Path

from ..derivation.core import Graph
from ..derivation.plan import Planner, members
from ..derivation.priority import project


def compile_solver(folder):
    exe = Path(folder) / "planner"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def encode(graph, counts):
    if (
        graph.mode not in ("thread", "all")
        or not 1 <= graph.n <= 11
        or len(counts) != graph.n
    ):
        raise ValueError("Unsupported seminar")
    rows = [f"{graph.n} {int(graph.mode == 'all')}"]
    for i, (no, yes) in enumerate(counts):
        if no < 0 or yes < 0 or not no + yes:
            raise ValueError("Missing historical evidence")
        back = sum(1 << j for j in set(graph.backward[i]) | set(graph.contrasts[i]))
        masks = [x for x, r in graph.forward[i]]
        rows.append(" ".join(map(str, [no, yes, back, len(masks), *masks])))
    return "\n".join(rows) + "\n"


def verify(graph, counts, codes, *, fifo=None, fixed=False):
    """Recompute every prediction and visit zero-frequency branches as well."""
    full = graph.full
    if fixed and sorted(codes) != list(range(graph.n)):
        raise ValueError("Bad fixed order")
    if fifo is not None and sorted(fifo) != list(range(graph.n)):
        raise ValueError("Bad priority")
    if not fixed and len(codes) != full:
        raise ValueError("Bad tree size")

    def walk(s, idx, weight, left, queue):
        remaining = full ^ (s[0] | s[1])
        if not remaining:
            return 0, weight
        j = codes[idx]
        if not remaining & (1 << j):
            raise ValueError("Invalid action")
        if fifo is not None:
            step = project(left, queue, j)
            if step is None:
                raise ValueError("Broken FIFO")
            left, queue = step
        mass = 0
        total = 0
        for y in (0, 1):
            offset = 0 if fixed or not y else (1 << (remaining.bit_count() - 1)) - 1
            v, c = walk(
                Planner.advance(s, j, y),
                idx + 1 + offset,
                weight * counts[j][y],
                left,
                queue,
            )
            mass += c
            total += v + c * int(y and graph.bridge(*s, j)[1] is not None)
        return total, mass

    return walk(Planner.start, 0, 1, fifo, ())


@dataclass(frozen=True)
class Solution:
    codes: dict
    order: tuple
    values: dict
    mass: int
    opening: tuple


def solve(exe, graph, counts):
    output = subprocess.run(
        [str(exe)],
        input=encode(graph, counts),
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    fixed, priority, mass, static, wait, local, live, a, m, d, *first = output.split()

    def decode(row):
        return tuple(ord(x) - 97 for x in row)

    order = decode(priority)
    codes = {
        "fixed": decode(fixed),
        "defer": decode(d),
        "myopic": decode(m),
        "adaptive": decode(a),
    }
    values = dict(zip(codes, map(int, (static, wait, local, live)), strict=True))
    if not (
        int(static) <= int(wait) <= int(live)
        and int(local) <= int(live)
        and int(mass) == prod(sum(c) for c in counts)
    ):
        raise RuntimeError("Inconsistent controller values")
    for name, actions in codes.items():
        if verify(
            graph,
            counts,
            actions,
            fifo=order if name == "defer" else None,
            fixed=name == "fixed",
        ) != (values[name], int(mass)):
            raise RuntimeError("Unverified policy tree")
    opening = tuple(map(int, first))
    if (
        len(opening) != graph.n
        or max(opening) != int(live)
        or opening[codes["adaptive"][0]] != int(live)
    ):
        raise RuntimeError("Inconsistent opening options")
    return Solution(codes, order, values, int(mass), opening)


class Policy:
    def __init__(self, graph, counts, solution, fallback=False):
        self.fallback = fallback
        self.graph = graph
        self.counts = counts
        self.solution = solution

    def decision(self, method):
        index = 0

        def choose(s):
            nonlocal index
            left = self.graph.full ^ (s[0] | s[1])
            if method == "catalog":
                return next(members(left))
            if method == "greedy":
                eligible = self.graph.eligible(*s)

                def now(j):
                    no, yes = self.counts[j]
                    return yes / (yes + no) if eligible & (1 << j) else 0

                return max(members(left), key=now)
            if method == "fixed":
                return self.solution.codes[method][self.graph.n - left.bit_count()]
            if s[2]:
                index += 1 + int(bool(s[0] & s[2])) * ((1 << left.bit_count()) - 1)
            return self.solution.codes[method][index]

        return choose


def estimate(course, ids, frequencies, library=None):
    """Complete-menu donors need matching submissions, never matching grades."""
    if library is not None:
        donors = [
            row for row in library.get(course, ()) if all(i - 1 in row for i in ids)
        ]
        if donors:
            successes = (sum(m[i - 1] for m in donors) for i in ids)
            return tuple((len(donors) - n, n) for n in successes), False
    return tuple(frequencies[course, i] for i in ids), library is not None


def factory(exe, frequencies, library=None, mode="thread"):
    @lru_cache(None)
    def fit(course, ids):
        return estimate(course, ids, frequencies, library)

    @lru_cache(None)
    def make(req, old):
        graph = Graph(req, old, mode)
        counts, fallback = fit(req.module.course, req.cases)
        return Policy(graph, counts, solve(exe, graph, counts), fallback)

    def choose(req, old):
        return make(req, tuple((i, y) for i, y in old if y))

    return choose
