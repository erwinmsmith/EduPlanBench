"""A review must name one teachable operation shared by all three submitted cases."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from math import comb, prod
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from construct_audit.dialogue import save
from eduplan_v3.clinic.audit import PANELS
from eduplan_v3.derivation.source import manifest
from eduplan_v3.portfolio.source import load
from eduplan_v3.rounds.audit import gather
from eduplan_v3.seminar.core import agendas, project
from eduplan_v3.transfer.integrated import integrate
from eduplan_v3.unitreview.core import rubric


@dataclass(frozen=True, order=True)
class Review:
    error: int
    example: int
    check: int
    objective: str


class Seminar:
    def __init__(self, schedule, strands, landmarks, texts, freq):
        self.days = {i: w for w, b in enumerate(schedule) for i in b}
        if len(self.days) != sum(map(len, schedule)):
            raise ValueError("Duplicate submission")
        self.calendar = schedule
        self.landmarks = frozenset(landmarks)
        self.rate = freq
        self.items = {i: texts[i - 1] for i in self.days}
        self.goals = {
            key: tuple(i for i in self.days if i in ids) for key, ids in strands.items()
        }
        self.tags = {
            i: tuple(g for g, ids in self.goals.items() if i in ids) for i in self.days
        }
        # Public eviction addresses. Never use a grade to decide what a bit represents.
        self.future = {}
        for w in range(len(schedule)):
            remaining = Counter()
            for ids in self.goals.values():
                count = sum(self.days[i] >= w for i in ids)
                if count:
                    for i in ids:
                        remaining[i] += count
            self.future[w] = remaining

    def valid(self, r, w):
        return (
            r.objective in self.goals
            and all(i in self.goals[r.objective] for i in (r.error, r.example, r.check))
            and self.days[r.error] != self.days[r.example]
            and max(self.days[r.error], self.days[r.example]) < w == self.days[r.check]
        )

    def material(self, r, w):
        if not self.valid(r, w):
            raise ValueError("No shared objective or invalid dates")
        return {
            "compare": r.objective,
            "error": self.items[r.error],
            "example": self.items[r.example],
            "independent_test": r.check,
        }

    def options(self, w, marks, closed):
        # For a given error and independent check all truthful demonstrations have
        # identical credit. Keep a representative. Other valid choices are accepted.
        pool = defaultdict(dict)
        for g, ids in self.goals.items():
            good = [i for i in ids if marks.get(i) == 1]
            later = [i for i in ids if self.days[i] >= w]
            for i in ids:
                if marks.get(i) != 0 or i in closed:
                    continue
                a = next(
                    (a for a in reversed(good) if self.days[a] != self.days[i]), None
                )
                if a is not None:
                    for k in later:
                        pool[i].setdefault(k, Review(i, a, k, g))
        return pool


def plan(s, w, marks, closed, mode):
    pool = s.options(w, marks, closed)
    now = s.calendar[w]
    if mode in ("fixed", "rare"):

        def rank(i):
            if mode == "fixed":
                return i
            return (
                len(
                    {k for g in s.tags[i] for k in s.goals[g] if s.days[k] > s.days[i]}
                ),
                i,
            )

        picks = []
        left = sorted(pool, key=rank)
        for k in now:
            e = next((i for i in left if k in pool[i]), None)
            if e is not None:
                picks.append(pool[e][k])
                left.remove(e)
        return picks
    active = [i for i in pool if any(k in pool[i] for k in now)]
    if not active:
        return []
    matrix = np.zeros((len(active), len(now)))
    for a, i in enumerate(active):
        # Chance of no other successful check assuming available future slots
        # are uncontested. This is a heuristic, not an optimal value function.
        missed = prod(1 - s.rate[k] for k in pool[i] if s.days[k] > w)
        for b, k in enumerate(now):
            if k in pool[i]:
                p = s.rate[k]
                # Lexicographic objective. A perfect future check may still be
                # contested, so never leave a free match idle on that account.
                matrix[a, b] = {
                    "local": p,
                    "opportunity": p * missed,
                    "retry": (1 + min(matrix.shape)) + p * missed,
                }[mode]
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return [
        pool[active[a]][now[b]]
        for a, b in zip(rows, cols, strict=True)
        if matrix[a, b] > 0
    ]


@cache
def sparse_limit(n, bits):
    """How many arbitrary error indices (including the empty list) fit a bit budget?"""
    used = 0
    for k in range(n + 1):
        used += comb(n, k)
        if used > 1 << bits:
            return k - 1
    return n


def views(s, history, cap):
    latest = {}
    roots = {}
    memo = {}
    archive = {}
    for w, block in enumerate(history):
        if cap == "all":
            yield dict(archive)
        elif isinstance(cap, tuple):
            yield {i: 0 for i in memo} | roots | latest
        elif cap == "last_error":
            # Additional identifiers, not single bits. Defaults to success.
            yield {i: 0 for i in memo.values()} | roots | latest
        else:
            yield roots | memo | latest
        if cap == "all":
            archive.update(block)
        elif cap == "last_error":
            for i, y in latest.items():
                for g in s.tags[i]:
                    if not y:
                        memo[g] = i

        else:
            keep = s.future.get(w + 1, {})

            def key(i, keep=keep):
                return (-keep[i] * min(s.rate[i], 1 - s.rate[i]), i)

            candidates = {
                i: y
                for i, y in (memo | latest).items()
                if i not in s.landmarks and keep.get(i)
            }
            if isinstance(cap, tuple):
                errors = [i for i in candidates if not candidates[i]]
                limit = cap[1]
                if cap[0] == "sparse":
                    # Addresses come from the public calendar. Use the whole
                    # live universe, including previously evicted addresses.
                    n = sum(
                        day < w and i not in s.landmarks and bool(keep.get(i))
                        for i, day in s.days.items()
                    )
                    limit = sparse_limit(n, limit)
                memo = {
                    i: 0 for i in sorted(errors, key=lambda i: (-keep[i], i))[:limit]
                }
            else:
                memo = {i: candidates[i] for i in sorted(candidates, key=key)[:cap]}
        roots.update((i, y) for i, y in latest.items() if i in s.landmarks)
        latest = dict(block)


def play(s, history, mode, cap, controller=None):
    if tuple(tuple(i for i, y in row) for row in history) != s.calendar:
        raise ValueError("Calendar mismatch")
    seen = {}
    closed = set()
    result = Counter(attempts=0, grounded=0, hits=0, distant_hits=0)
    for w, pub in enumerate(views(s, history, cap)):
        if controller:
            selected = tuple(controller(s, w, dict(pub), frozenset(closed)))
        else:
            assume_correct = cap == "last_error" or isinstance(cap, tuple)
            for i in seen:
                pub.setdefault(i, int(assume_correct or s.rate[i] >= 0.5))
            selected = plan(s, w, pub, closed, mode)
        for attr in ("error", "check"):
            if len({getattr(r, attr) for r in selected}) != len(selected):
                raise ValueError("Duplicate allocation")
        if any(not s.valid(r, w) or r.error in closed for r in selected):
            raise ValueError("Invalid proposal")
        current = dict(history[w])
        for r in selected:
            result["attempts"] += 1
            if not seen[r.error] and seen[r.example]:
                result["grounded"] += 1
                if current[r.check]:
                    closed.add(r.error)
                    result["hits"] += 1
                    result["distant_hits"] += int(
                        max(s.days[r.error], s.days[r.example]) < w - 1
                    )
        seen.update(current)
    return result


def study(base, old, out, sources, drop_widest=False):
    lib, lookup = integrate(load(base, "catalog"))
    tags = rubric(lookup)
    strands = json.loads(Path(__file__).with_name("strands.json").read_text())
    units = list(agendas(lib, tags))
    positions = {
        g: {int(s): dict(v) for s, v in rows.items()}
        for g, rows in load(old, "placements").items()
    }
    counts = defaultdict(Counter)
    for group in manifest(linked=True):
        for r in gather(old, lib, tags, positions, group, "streams")[0]:
            counts[r.course].update((i + 1, y) for i, y in r.marks().items())
    freq = {
        g: {i: ct[i, 1] / (ct[i, 1] + ct[i, 0]) for i, y in ct}
        for g, ct in counts.items()
    }
    methods = [
        ("fixed", "all"),
        ("rare", "all"),
        ("local", "all"),
        ("opportunity", "all"),
        ("retry", "all"),
    ]
    methods.extend(
        ("retry", c)
        for c in [
            0,
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            "last_error",
            *[("errors", n) for n in (2, 4, 8, 16)],
            *[("sparse", n) for n in (2, 8, 16, 32, 64)],
        ]
    )
    totals = defaultdict(Counter)
    pairs = defaultdict(Counter)
    scope = defaultdict(Counter)
    for panel, folder in sources.items():
        for group in PANELS[panel]:
            for rec in gather(folder, lib, tags, positions, group, "streams")[0]:
                if not any(project(rec, u) is not None for u in units):
                    continue
                g = rec.course
                book = lib[g]
                mapping = strands[book.name]
                if drop_widest:
                    widest = max(map(len, mapping.values()))
                    mapping = {
                        goal: ids for goal, ids in mapping.items() if len(ids) < widest
                    }
                ids = {i for row in mapping.values() for i in row}
                assert ids <= set(range(1, len(book.text) + 1))
                history = tuple(
                    tuple((i + 1, y) for i, y in b.marks if i + 1 in ids)
                    for b in rec.stream
                )
                schedule = tuple(tuple(i for i, _ in b) for b in history)
                roots = {
                    i for u in units if u.lesson.course == g for i in u.lesson.past
                }
                s = Seminar(schedule, mapping, roots, book.text, freq[g])
                scores = {}
                truth = {i: y for b in history for i, y in b}
                hindsight = np.zeros((len(truth), len(truth)), dtype=bool)
                index = {q: j for j, q in enumerate(truth)}
                for w, b in enumerate(history):
                    if not b:
                        continue
                    pool = s.options(
                        w, {i: y for i, y in truth.items() if s.days[i] < w}, set()
                    )
                    for i, rs in pool.items():
                        for k, y in b:
                            if y and k in rs:
                                hindsight[index[i], index[k]] = True
                upper = int(
                    hindsight[linear_sum_assignment(hindsight, maximize=True)].sum()
                )
                scope[book.name].update(
                    courses=1,
                    mapped=len(ids),
                    total=len(book.text),
                    original=len(tags[g]),
                    returns=len(history),
                    marks=len(truth),
                    old_marks=sum(i in tags[g] for i in rec.marks()),
                    all_marks=len(rec.marks()),
                    errors=sum(1 - y for y in truth.values()),
                    ceiling=upper,
                )
                for mode, cap in methods:
                    result = play(s, history, mode, cap)
                    assert result["hits"] <= upper
                    key = (
                        f"{cap[0]}_{cap[1]}"
                        if isinstance(cap, tuple)
                        else f"{mode}_{cap}"
                    )
                    scores[key] = result["hits"]
                    for name in [panel, "ALL"]:
                        totals[name, key].update(result)
                        totals[name, key].update(
                            courses=1,
                            upper=upper,
                            reachable=int(upper > 0),
                            any_success=int(result["hits"] > 0),
                        )
                for name, n in scores.items():
                    pairs[name][panel, rec.owner] += scores["retry_all"] - n
        print(panel, totals[panel, "retry_all"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "T1_review.csv",
        [dict(panel=p, method=k, **v) for (p, k), v in totals.items()],
    )
    save(
        out / "T1_paired.csv",
        [
            {
                "reference": k,
                "learners": len(c),
                "wins": sum(v > 0 for v in c.values()),
                "ties": sum(v == 0 for v in c.values()),
                "losses": sum(v < 0 for v in c.values()),
            }
            for k, c in pairs.items()
        ],
    )
    for c in scope.values():
        for k in ("mapped", "total", "original"):
            c[k] //= c["courses"]
    save(out / "T1_scope.csv", [dict(course=k, **c) for k, c in scope.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "old", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("sources", nargs="+")
    p.add_argument("--drop-widest", action="store_true")
    args = p.parse_args()
    study(
        args.base,
        args.old,
        args.out,
        {k: Path(v) for k, v in (x.split("=", 1) for x in args.sources)},
        args.drop_widest,
    )
