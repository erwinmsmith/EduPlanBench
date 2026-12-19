"""An independent combinatorial solver for arbitrary-skip fixed plans."""

import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from study import ORDER


@cache
def build():
    folder = TemporaryDirectory()
    binary = Path(folder.name) / "optimize"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            str(Path(__file__).with_name("order.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return folder, binary


def search(t):
    best = t.solve(t.root)
    nodes = list(t.options)
    pos = {s: i for i, s in enumerate(nodes)}
    values = [len(ORDER), len(nodes), pos[t.root]]
    for s in nodes:
        ways = t.options[s]
        values.append(t.weight(s[0]) if ways else 0)
        for j in ORDER:
            nxt = list(ways.get(j, {}).values())
            values.append(len(nxt))
            values.extend(pos[x] for x in nxt)
    raw = subprocess.check_output(
        [str(build()[1])], input=" ".join(map(str, values)), text=True
    )
    cost, *order = map(int, raw.split())
    assert sorted(order) == list(ORDER)
    replay, pick = t.fixed(order)
    assert replay == cost and best <= cost
    assert sum(len(t.trace(p, order, pick)) * t.counts[p] for p in t.bank) == cost
    return best, cost, order, pick
