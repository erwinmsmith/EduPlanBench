"""When can a critic still affect all-or-nothing success? Reuse only unchanged prefixes."""

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

from eduplan_v3.clinic.agents import Forecast
from eduplan_v3.clinic.bank import read
from eduplan_v3.clinic.core import REPAIR, replay
from eduplan_v3.unitreview.materials import guide

from .dialogue import save
from .review import Writer


class Switch(Writer):
    """Use the logged actor only up to the first veto. Recompute every later action."""

    def __init__(self, actor, view, waves, counts, kit):
        super().__init__("update", view, waves, counts, kit)
        self.actor = iter(actor)
        self.changed_at = None
        self.failure = False
        self.seen = {}

    def choose(self):
        p = self.agent.p
        used = self.agent.used
        if self.changed_at is None:
            i = next(self.actor)
            sources = [
                {j for j in range(len(p.counts)) if mask & (1 << j)}
                for mask in p.parents
            ]
            world = Forecast(sources, p.risk, p.counts, used, self.seen)
            if not self.failure and world.conflicts(i, used):
                options = [
                    j
                    for j in self.agent.order
                    if j not in used and not world.conflicts(j, used)
                ]
                if options:
                    self.changed_at = len(used)
                    i = options[0]
            used.add(i)
            return self.req.cases[i]
        return super().choose()

    def question(self, i, packet):
        q = super().question(i, packet)
        self.seen.update({self.req.cases.index(j): y for j, y in packet})
        self.failure |= q.kind in ("guided", "standalone")
        return q


def first_failure_prefix(r):
    seq = r["order"].split()
    end = r["met"].find("0")
    return seq if end < 0 else seq[: end + 1]


def audit(bank, scope, out):
    with gzip.open(scope, "rt") as f:
        rows = {(r["view"], r["method"], int(r["task"])): r for r in csv.DictReader(f)}
    _, tasks, labels, books, weights = read(bank / "F.gz", "F")
    spec = guide()
    result = []
    for view in REPAIR:
        stats = Counter()
        for i, t in enumerate(tasks):
            a, b = (rows[view, m, i] for m in ("ReAct", "Reflexion"))
            assert not int(a["malformed"]) and len(a["met"]) == len(t.marks)
            g = t.request.module.course
            kit = books[g], labels[g], spec
            teacher = Switch(
                map(int, a["order"].split()), view, t.waves, weights(t.request)[0], kit
            )
            steps = replay(t, teacher, view, *kit)
            hit = int(all(s.met for s in steps))
            changed = teacher.changed_at
            k = len(steps) if changed is None else changed
            assert "".join(str(int(s.met)) for s in steps[:k]) == a["met"][:k]
            if changed is not None:
                assert all(s.met for s in steps[:k]) and a["GSR"] == "0"
            stats.update(
                tasks=1,
                same_prefix=int(first_failure_prefix(a) == first_failure_prefix(b)),
                identical_order=int(a["order"] == b["order"]),
                same_success=int(a["GSR"] == b["GSR"]),
                actor=int(a["GSR"]),
                reflect=int(b["GSR"]),
                early_veto=int(changed is not None),
                switched=hit,
                gained=int(hit > int(a["GSR"])),
                lost=int(hit < int(a["GSR"])),
            )
        result.append(dict(view=view, **stats))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T1_opportunity.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "scope", "out"):
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
