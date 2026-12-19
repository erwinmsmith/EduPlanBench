"""Replace only the original Repair controller's initial Flash ordering call."""

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

from scipy.stats import binomtest

from eduplan_v3.clinic.agents import ReviewTeacher
from eduplan_v3.clinic.audit import PANELS
from eduplan_v3.clinic.bank import read
from eduplan_v3.clinic.core import REPAIR, replay
from eduplan_v3.unitreview.materials import guide

from .dialogue import save
from .discrimination import contrast, holm
from .review import Writer


class Ranked(ReviewTeacher):
    def __init__(self, rank, counts, kit):
        super().__init__("Repair", None, 0, counts, kit)
        self.rank = rank

    def open(self, req, menu, repair=False):
        super().open(req, menu, repair)

        def initial(kind, *args, **kwargs):
            assert kind == "order" and not self.controller.used
            assert sorted(self.rank) == list(range(len(menu)))
            return list(self.rank)

        self.controller.call = initial


def controls_for(t, view, kit, counts, flash, source, ref):
    def run(teacher):
        steps = replay(t, teacher, view, *kit)
        order = [t.request.cases.index(s.case) for s in steps]
        return int(all(s.met for s in steps)), order

    result, sequence = run(Ranked(flash, counts, kit))
    assert result == int(ref["GSR"]) and sequence == list(
        map(int, ref["order"].split())
    )

    def mode(name):
        return run(Writer(name, view, t.waves, counts, kit))

    fixed, rank = mode("fixed")
    controls = {
        "Open": int(source["GSR"]),
        "catalog_repair": run(Ranked(list(range(len(flash))), counts, kit))[0],
        "modal_fixed": fixed,
        "modal_repair": run(Ranked(rank, counts, kit))[0],
        "modal_update": mode("update")[0],
    }
    return result, controls


def census(bank, root, out):
    """Does an online reorder beat fixed priorities plus the same conflict check?"""
    spec = guide()
    records = []
    for panel in PANELS:
        _, tasks, labels, books, weights = read(bank / (panel + ".gz"), panel)
        with (root / panel / "tasks.csv").open() as f:
            refs = {
                (r["student"], r["agenda"], r["condition"]): r
                for r in csv.DictReader(f)
            }
        for t in tasks:
            g = t.request.module.course
            kit = books[g], labels[g], spec
            counts = weights(t.request)[0]
            student = f"{t.owner[0]}-{t.owner[1]}"
            for v in REPAIR:
                ref = refs[student, t.request.module.name, v]
                # This priority uses only evidence present before the lesson.
                teacher = Writer("fixed", v, t.waves, counts, kit)
                base = replay(t, teacher, v, *kit)
                ordered = [t.request.cases.index(s.case) for s in base]
                skip = replay(t, Ranked(ordered, counts, kit), v, *kit)
                dynamic = replay(t, Writer("update", v, t.waves, counts, kit), v, *kit)
                records.append(
                    {
                        "panel": panel,
                        "view": v,
                        "uid": (panel, t.owner),
                        "skip": int(all(s.met for s in skip)),
                        "dynamic": int(all(s.met for s in dynamic)),
                        "fitted": int(ref["adaptive_gsr"]),
                        "recent": int(ref["recent_gsr"]),
                        "once": int(ref["once_gsr"]),
                    }
                )
    rows = []
    for panel in (*PANELS, "ALL"):
        for v in REPAIR:
            part = [
                r
                for r in records
                if (panel == "ALL" or r["panel"] == panel) and r["view"] == v
            ]
            students = Counter()
            for r in part:
                students[r["uid"]] += r["dynamic"] - r["skip"]
            rows.append(
                dict(
                    panel=panel,
                    view=v,
                    lessons=len(part),
                    students=len(students),
                    **{
                        k: sum(r[k] for r in part)
                        for k in ("skip", "dynamic", "fitted", "recent", "once")
                    },
                    dynamic_only=sum(r["dynamic"] > r["skip"] for r in part),
                    skip_only=sum(r["dynamic"] < r["skip"] for r in part),
                    student_wins=sum(d > 0 for d in students.values()),
                    student_losses=sum(d < 0 for d in students.values()),
                    fitted_beats_all_three=sum(
                        r["fitted"] and not (r["skip"] or r["recent"] or r["once"])
                        for r in part
                    ),
                )
            )
    save(out / "T1_priority_panels.csv", rows)


def audit(bank, scope, out):
    with gzip.open(scope, "rt") as f:
        logged = {
            (r["view"], r["method"], int(r["task"])): r for r in csv.DictReader(f)
        }
    _, tasks, labels, books, weights = read(bank / "F.gz", "F")
    spec = guide()
    rows, extra = [], []
    for view in REPAIR:
        checks = []
        clusters = []
        repair = []
        cases = []
        for i, t in enumerate(tasks):
            ref = logged[view, "Repair", i]
            source = logged[view, "Open", i]
            assert ref["malformed"] == source["malformed"] == "0"
            flash = list(map(int, source["order"].split()))
            g = t.request.module.course
            kit = books[g], labels[g], spec
            counts = weights(t.request)[0]

            result, controls = controls_for(t, view, kit, counts, flash, source, ref)
            cases.append(controls)
            clusters.append(t.owner)
            repair.append(result)
        for k in cases[0]:
            x = [r[k] for r in cases]
            checks.append(
                dict(
                    view=view,
                    control=k,
                    tasks=len(cases),
                    students=len(set(clusters)),
                    successes=sum(x),
                    flash_repair=sum(repair),
                    **contrast(range(len(x)), clusters, x, repair),
                )
            )
        holm(checks)
        rows.extend(checks)
        delta = Counter()
        for uid, case in zip(clusters, cases, strict=True):
            delta[uid] += case["modal_update"] - case["modal_repair"]
        wins = sum(x > 0 for x in delta.values())
        losses = sum(x < 0 for x in delta.values())
        extra.append(
            dict(
                view=view,
                student_wins=wins,
                student_losses=losses,
                sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
                **contrast(
                    range(len(cases)),
                    clusters,
                    [r["modal_update"] for r in cases],
                    [r["modal_repair"] for r in cases],
                ),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    save(out / "T1_priority.csv", rows)
    holm(extra)
    signs = [{"p": r["sign_p"]} for r in extra]
    holm(signs)
    for row, check in zip(extra, signs, strict=True):
        row["sign_p_holm"] = check["p_holm"]
    save(out / "T1_replan_vs_filter.csv", extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "scope", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--panels", type=Path)
    args = p.parse_args()
    audit(args.bank, args.scope, args.out)
    if args.panels:
        census(args.bank, args.panels, args.out)
