"""Exact policy search, untrusted tree verification and a separate hindsight bound."""

import hashlib
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from pathlib import Path

from ..derivation.core import Graph
from ..derivation.priority import project
from ..seminar.solver import encode, estimate
from .core import Ledger, Synthesis, first_link, options


def compile_tools(folder):
    result = []
    for name in ("search", "limit"):
        path = Path(folder) / name
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                str(Path(__file__).with_name(name + ".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        result.append(path)
    return tuple(result)


@dataclass(frozen=True)
class Plans:
    mass: int
    values: dict
    codes: dict
    priority: tuple
    fallback: bool


def verify(graph, counts, tree, priority=None, *, loose=False, scripted=False):
    """Replay even branches that had no fitted probability. Verify FIFO independently."""
    if priority is not None and sorted(priority) != list(range(graph.n)):
        raise ValueError("Invalid priority")
    if len(tree) != graph.full:
        raise ValueError("Incomplete tree")

    def walk(state, remaining, index, left, queue):
        if not remaining:
            return 0, 1
        j, src = tree[index]
        available = list(options(graph, state, j))
        which = next((kind for code, kind, _ in available if code == src), None)
        if not which:
            raise ValueError("Unavailable path")
        if scripted and first_link(available)[0] != src:
            raise ValueError("Changed teaching script")
        if priority is not None:
            pair = project(left, queue, j)
            if pair is None:
                raise ValueError("Invalid deferral")
            left, queue = pair
        expected = mass = 0
        for y in (0, 1):
            next_index = index + 1 + y * ((1 << (remaining - 1)) - 1)
            value, units = walk(
                state.advance(j, src, y, loose, which == "compare"),
                remaining - 1,
                next_index,
                left,
                queue,
            )
            expected += counts[j][y] * (value + (units if src and y else 0))
            mass += counts[j][y] * units
        return expected, mass

    return walk(Ledger(), graph.n, 0, priority, ())


def solve(
    exe, graph, counts, *, loose=False, fallback=False, cache=None, scripted=False
):
    if loose and scripted:
        raise ValueError("Incompatible diagnostic modes")
    _, body = encode(graph, counts).split("\n", 1)
    mode = 2 if scripted else int(loose)
    if isinstance(graph.request.module, Synthesis):
        if loose:
            raise ValueError("Incompatible comparison mode")
        mode = 3 + int(scripted)
    raw = f"{graph.n} {mode}\n" + body
    path = cache / hashlib.sha256(raw.encode()).hexdigest() if cache else None
    if path and path.exists():
        out = path.read_text()
    else:
        out = subprocess.run(
            [str(exe)], input=raw, text=True, check=True, capture_output=True
        ).stdout
    mass, a, m, d, priority, *trees = out.split()
    values = {"adaptive": int(a), "myopic": int(m), "defer": int(d)}
    if int(mass) != prod(sum(c) for c in counts) or int(a) < max(int(m), int(d)):
        raise ValueError("Inconsistent exact values")

    def decode(s):
        return tuple(ord(ch) - 97 for ch in s)

    order = decode(priority)
    codes = {}
    for (name, v), row in zip(values.items(), trees, strict=True):
        seq = decode(row)
        codes[name] = tuple(zip(seq[::2], seq[1::2], strict=True))
        if verify(
            graph,
            counts,
            codes[name],
            order if name == "defer" else None,
            loose=loose,
            scripted=scripted,
        ) != (v, int(mass)):
            raise RuntimeError("Unverified teaching policy")
    return Plans(int(mass), values, codes, order, fallback)


def factory(exe, prior, reference, cache=None, *, scripted=False):
    @lru_cache(None)
    def make(req, successes, loose):
        graph = Graph(req, successes, "all" if loose else "thread")
        counts, fallback = estimate(req.module.course, req.cases, prior, reference)
        return solve(
            exe,
            graph,
            counts,
            loose=loose,
            fallback=fallback,
            cache=cache,
            scripted=scripted,
        )

    def model(req, past, loose=False):
        return make(req, tuple(sorted((i, y) for i, y in past if y)), loose)

    return model


def ceiling(exe, graph, papers):
    """For post hoc checking only. The training or policy factory never calls this."""
    lines = [f"{graph.n} {len(papers)}"]
    for j in range(graph.n):
        back = sum(1 << i for i in set(graph.backward[j]) | set(graph.contrasts[j]))
        masks = [m for m, _ in graph.forward[j]]
        lines.append(" ".join(map(str, (back, len(masks), *masks))))
    for row in papers:
        if len(row) != graph.n or not set(row) <= {0, 1}:
            raise ValueError("Invalid paper")
        lines.append(str(sum(y << i for i, y in enumerate(row))))
    return int(
        subprocess.check_output([str(exe)], input="\n".join(lines) + "\n", text=True)
    )
