"""Integer-policy search, independent trajectory verification, and a hindsight bound."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import prod
from pathlib import Path
from subprocess import run

from ..derivation.priority import project
from .core import curriculum, neighborhood

METHODS = ("adaptive", "myopic", "defer", "fixed")


@dataclass(frozen=True)
class Problem:
    counts: tuple
    batches: tuple
    goals: tuple

    def encode(self):
        rows = [str(len(self.counts))]
        rows += [
            f"{a} {b} {v}" for (a, b), v in zip(self.counts, self.batches, strict=True)
        ]
        rows += [str(len(self.goals)), *(f"{m} {h}" for m, h in self.goals)]
        return "\n".join(rows) + "\n"

    def digest(self, partial=False):
        return sha256(
            (("adaptive\n" if partial else "") + self.encode()).encode()
        ).hexdigest()

    def ready(self, used, failed):
        return sum(1 for m, h in self.goals if m & used == m and (h or m & failed))


def problem(req, past, counts, mode):
    ids = {j: 1 << i for i, j in enumerate(req.cases)}
    known = dict(past)

    def mask(js):
        return sum(ids[j] for j in js)

    goals = curriculum(req)
    # A missing note in the memory control does not trigger a proactive revisit.
    rules = tuple(
        sorted(
            (mask(g.current), int(any(known.get(i) == 0 for i in g.prior)))
            for g in goals
        )
    )
    batches = tuple(mask(neighborhood(goals, j, mode)) for j in ids)
    if len(counts) != len(ids):
        raise ValueError("Invalid item counts")
    return Problem(counts, batches, rules)


@dataclass(slots=True)
class Node:
    item: int
    children: dict


@dataclass
class Policy:
    roots: dict
    values: dict
    mass: int
    priority: tuple


def verify(p, answer, partial=False, *, papers=()):
    """Visit every branch (even zero-mass ones). Recompute area from delivered sets."""
    fields = answer.split()
    methods = METHODS[:1] if partial else METHODS
    if len(fields) != (3 if partial else 10):
        raise ValueError("Malformed policy")
    n = len(p.counts)
    mass = len(papers) if papers else prod(a + b for a, b in p.counts)
    if int(fields[0]) != mass or mass <= 0:
        raise ValueError("Invalid normalization")
    values = dict(zip(methods, map(int, fields[1 : 1 + len(methods)]), strict=True))

    def permutation(s):
        order = tuple(ord(x) - 97 for x in s)
        if sorted(order) != list(range(n)):
            raise ValueError("Invalid priority")
        return order

    priority = ()
    if not partial:
        priority = permutation(fields[6])
        permutation(fields[5])
        if not (
            values["adaptive"] >= values["defer"] >= values["fixed"]
            and values["adaptive"] >= values["myopic"]
        ):
            raise ValueError("Policy dominance violated")
    roots = {}

    def check(kind, code):
        pos = 0

        def walk(used, seen, errors, left, queue, rows):
            nonlocal pos
            if used.bit_count() == n:
                return None, len(rows) if rows else 1, 0
            if pos >= len(code):
                raise ValueError("Short policy")
            j = ord(code[pos]) - 97
            if kind != "fixed":
                pos += 1
            else:
                j = ord(code[used.bit_count()]) - 97
            if not 0 <= j < n or used & (1 << j):
                raise ValueError("Illegal case")
            if kind == "defer":
                nxt = project(left, queue, j)
                if nxt is None:
                    raise ValueError("Non-FIFO move")
                left, queue = nxt
            fresh = p.batches[j] & ~seen
            done = used | 1 << j
            node = Node(j, {})
            total = area = 0
            good = fresh
            while True:
                failed = fresh ^ good
                branch = tuple(e for e in rows if e & fresh == failed)
                if not rows or branch:
                    w = (
                        1
                        if rows
                        else prod(
                            p.counts[i][int(bool(good & (1 << i)))]
                            for i in range(n)
                            if fresh & (1 << i)
                        )
                    )
                    child, m, v = walk(
                        done, seen | fresh, errors | failed, left, queue, branch
                    )
                    node.children[failed] = child
                    total += w * m
                    area += w * (v + m * p.ready(done, errors | failed))
                if good == 0:
                    break
                good = (good - 1) & fresh
            return node, total, area

        root, z, v = walk(0, 0, 0, priority, (), papers)
        if z != mass or v != values[kind] or (kind != "fixed" and pos != len(code)):
            raise ValueError("Tree value mismatch")
        return root

    codes = [fields[2]] if partial else [*fields[7:], fields[5]]
    for kind, code in zip(methods, codes, strict=True):
        roots[kind] = check(kind, code)
    return Policy(roots, values, mass, priority)


def compile_solver(folder):
    exe = Path(folder) / "goals"
    run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            str(Path(__file__).with_name("search.cpp")),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def search(p, exe, cache=None, partial=False):
    file = cache / p.digest(partial) if cache else None
    if file and file.exists():
        return file.read_text()
    args = [str(exe)] + (["--adaptive"] if partial else [])
    result = run(args, input=p.encode(), text=True, capture_output=True, check=True)
    if file:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(result.stdout)
    return result.stdout


@lru_cache(maxsize=4096)
def hindsight(n, active):
    """Separately, after execution, minimize delay given the entire marked paper."""
    best = [0] * (1 << n)
    for done in range(1, 1 << n):
        best[done] = sum(m & done == m for m in active) + max(
            best[done ^ (1 << i)] for i in range(n) if done & (1 << i)
        )
    return (n + 1) * len(active) - best[-1]


def retrospective(p, papers, exe):
    """Fit the joint distribution to observed papers for a structural audit only."""
    payload = p.encode() + str(len(papers)) + "\n" + " ".join(map(str, papers)) + "\n"
    answer = run(
        [str(exe), "--observed"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    return verify(p, answer.stdout, papers=papers)
