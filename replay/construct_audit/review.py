"""New baselines use only prior error flags and the public course graph."""

import argparse
import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

from eduplan_v3.clinic.audit import PANELS
from eduplan_v3.clinic.bank import read
from eduplan_v3.clinic.core import REPAIR, Teacher, ask, replay
from eduplan_v3.clinic.solver import informed, problem
from eduplan_v3.unitreview.materials import guide


class Modal:
    """The ordering policy receives no lesson text, timestamps, student identity or grade history."""

    def __init__(self, graph, mode):
        self.p = graph
        self.errors = sum(
            1 << j for j, (wrong, right) in enumerate(graph.counts) if wrong > right
        )
        self.used = set()
        self.mode = mode
        self.order = informed(graph, self.errors)

    def choose(self):
        j = next(j for j in self.order if j not in self.used)
        self.used.add(j)
        return j

    def observe(self, packet):
        if self.mode == "fixed" or (self.mode == "once" and len(self.used) != 1):
            return
        for j, y in packet:
            if not y:
                self.errors |= 1 << j
            else:
                self.errors &= ~(1 << j)
        self.order = informed(self.p, self.errors)


class Writer(Teacher):
    def __init__(self, mode, view, waves, counts, kit):
        super().__init__(None, *kit)
        self.mode, self.view, self.waves, self.counts = mode, view, waves, counts

    def open(self, req, menu, repair=False):
        self.req = req
        self.menu = {c.item: c for c in menu}
        prior = () if self.mode == "without_prior" else tuple(self.notes.items())
        p = problem(req, prior, self.counts, self.view, True, waves=self.waves)
        self.agent = Modal(p, self.mode)

    def choose(self):
        return self.req.cases[self.agent.choose()]

    def question(self, i, packet):
        self.notes.update(packet)
        self.agent.observe([(self.req.cases.index(j), y) for j, y in packet])
        return ask(self.menu[i], self.notes, self.worked, self.tags, True)


def study(bank, root, out):
    rows = []
    for panel in PANELS:
        _, tasks, labels, books, weights = read(bank / (panel + ".gz"), panel)
        with (root / panel / "tasks.csv").open() as f:
            ref = {
                (r["condition"], r["student"], r["agenda"]): r
                for r in csv.DictReader(f)
            }
        spec = guide()
        for view in REPAIR:
            counts = Counter()
            for t in tasks:
                q = t.request
                student = f"{t.owner[0]}-{t.owner[1]}"
                r = ref[view, student, q.module.name]
                prior = weights(q)[0]
                p = problem(q, t.old, prior, view, True, waves=t.waves)
                assert p.digest() == r["plan"]
                # Recover the exact solver key with no chronology or individual
                # marks beyond an OR over each distinct prior citation set.
                from eduplan_v3.clinic.core import syllabus

                menu = syllabus(q, view, waves=t.waves)
                past = dict(t.old)
                flags = {
                    c.earlier: any(not past[j] for j in c.earlier)
                    for c in menu
                    if c.earlier
                }
                compressed = replace(
                    problem(q, (), prior, view, True, waves=t.waves),
                    risk=tuple(flags.get(c.earlier, False) for c in menu),
                )
                assert compressed.digest() == r["plan"]
                g = q.module.course
                kit = books[g], labels[g], spec
                result = {}
                for mode in ("fixed", "once", "update", "without_prior"):
                    writer = Writer(mode, view, t.waves, prior, kit)
                    history = replay(t, writer, view, *kit)
                    result[mode] = int(all(s.met for s in history))
                a = int(r["adaptive_gsr"])
                counts.update(
                    tasks=1,
                    identical_compressed_plan=int(compressed == p),
                    adaptive=a,
                    selector=int(r["selector_gsr"]),
                    once_optimized=int(r["once_gsr"]),
                    **result,
                    learned_beats_update=int(a > result["update"]),
                    update_beats_learned=int(a < result["update"]),
                    adaptive_beats_both=int(
                        a and not int(r["recent_gsr"]) and not int(r["once_gsr"])
                    ),
                    distinct_risk_flags=len(
                        {c.earlier for c in writer.menu.values() if c.earlier}
                    ),
                )
            rows.append(dict(panel=panel, view=view, **counts))
    for v in REPAIR:
        part = [r for r in rows if r["view"] == v]
        rows.append(
            dict(
                panel="ALL",
                view=v,
                **{
                    k: sum(r[k] for r in part)
                    for k in part[0]
                    if k not in ("panel", "view")
                },
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "T1_modal.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("bank", "root", "out"):
        parser.add_argument(k, type=Path)
    study(**vars(parser.parse_args()))
