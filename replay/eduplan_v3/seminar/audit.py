"""Offline matched comparisons on four previously unused submission panels."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from ..curriculum.audit import csv_file
from ..derivation.audit import frequencies
from ..derivation.core import modules, task
from ..derivation.linked import joined
from ..derivation.session import Teacher, replay, stats
from ..derivation.source import manifest
from ..portfolio.source import load
from ..rounds.audit import compare, gather
from ..rounds.audit import fit as training
from ..transfer.integrated import integrate
from ..unitreview.core import rubric
from ..unitreview.materials import guide, teaching_library
from .core import agendas, project
from .solver import Policy, compile_solver, factory
from .source import PANELS, REPLICA


def candidates(r, units, original):
    for m in original:
        episode = task(r, m)
        if episode and episode.request.cases == m.cases:
            yield "previous", m.name, episode, True
    for unit in units:
        episode = project(r, unit)
        if not episode:
            continue
        complete = episode.request.cases == unit.lesson.cases
        yield "expanded", unit.lesson.name, episode, complete
        yield "free_links", unit.lesson.name, episode, complete
        req = episode.request
        control = replace(req, module=replace(req.module, contrasts=()))
        yield (
            "no_contrast",
            unit.lesson.name,
            replace(episode, request=control),
            complete,
        )


ACTORS = (
    "catalog",
    "fixed",
    "defer",
    "greedy",
    "myopic",
    "adaptive",
    "recent",
    "recent_order",
)


def opening_pairs(groups, panel):
    """Match exact last returned work, number of earlier returns and public request.
    Compare sets of optimal openings, independently of tie breaking or held-out grades.
    """
    by_name = defaultdict(Counter)
    for (req, _, _), members in groups.items():
        for (a, x), (b, y) in combinations(members, 2):
            if a == b:
                continue
            disjoint = not any(
                i == max(x.opening) and j == max(y.opening)
                for i, j in zip(x.opening, y.opening, strict=True)
            )

            def joint(z):
                return z.values["adaptive"] > max(z.values["defer"], z.values["myopic"])

            for key in (req.module.name, "all"):
                by_name[key].update(
                    pairs=1,
                    disjoint=int(disjoint),
                    joint=int(disjoint and (joint(x) or joint(y))),
                )
    for name, v in sorted(by_name.items()):
        yield {"panel": panel, "module": name, **v}


def evaluate(episode, model, materials, tags, spec):
    req = episode.request
    p = model(req, tuple(sorted(episode.old)))
    values = p.solution.values
    fitted = {
        "fallback": int(p.fallback),
        "different": int(values["adaptive"] > values["defer"]),
        "joint_gap": int(values["adaptive"] > max(values["defer"], values["myopic"])),
        "expected_gain": (values["adaptive"] - values["defer"]) / p.solution.mass,
    }
    output = {}

    def recent_order(request, old):
        # Plan from the latest return only, then retrieve full notes for wording.
        # This control can cite every valid link available to the full teacher.
        latest = tuple(
            (i + 1, y) for i, y in episode.history[-1].marks if i + 1 in request.past
        )
        limited = model(request, latest)
        return Policy(model(request, old).graph, limited.counts, limited.solution)

    for name in ACTORS:
        agent = Teacher(
            tags,
            spec,
            recent_order if name == "recent_order" else model,
            "adaptive" if name in ("recent", "recent_order") else name,
            last_only=name == "recent",
        )
        log = replay(episode, agent, materials, tags, spec, p.graph.mode)
        record = stats(log)
        record["comparisons"] = sum(x.move.kind == "contrast" for x in log)
        record["comparison_right"] = sum(
            x.mark for x in log if x.move.kind == "contrast"
        )
        record["errors_followed_by_success"] = sum(
            x.move.kind in ("trace", "contrast") and x.mark for x in log
        )
        if record["repaired"] != episode.marks.count(0) or record["items"] != len(
            req.cases
        ):
            raise RuntimeError("Missing correction")
        output[name] = (record, log)
    return output, fitted


def analyze(
    arm,
    label,
    lib,
    labels,
    books,
    positions,
    old,
    new,
    exe,
    out,
    examples,
    panels,
    matched,
):
    spec = guide()
    units = tuple(agendas(lib, labels))
    original = tuple(joined(modules(lib, labels)))
    refs = [
        r
        for k in manifest(linked=True)
        for r in gather(old, lib, labels, positions, k, arm)[0]
    ]
    fitted = frequencies(refs)
    library = training(refs) if matched else None
    model = factory(exe, fitted, library)
    free = factory(exe, fitted, library, mode="all")
    histories = defaultdict(list)
    users = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    distinct = defaultdict(set)
    for k in panels:
        rows, flow = gather(new, lib, labels, positions, k, arm)
        out["frame"].append(
            {
                "panel": label,
                "cohort": k,
                **flow,
                "courses": len(rows),
                "enrolled_with_work": len({r.owner for r in rows}),
            }
        )
        for rec in rows:
            g = rec.course
            for design, name, t, full in candidates(rec, units, original):
                result, fit = evaluate(
                    t,
                    free if design == "free_links" else model,
                    books[g],
                    labels[g],
                    spec,
                )
                for panel, topic in (
                    (k, name),
                    (k, "all"),
                    ("pooled", name),
                    ("pooled", "all"),
                ):
                    key = (panel, design, topic)
                    who = users[key][t.owner]
                    for actor, (row, _) in result.items():
                        who[actor] += row["supported"]
                        who[actor + "_error"] += row["errors_followed_by_success"]
                        totals[key, actor].update(row)
                    totals[key, "fits"].update({**fit, "complete": int(full)})
                    distinct[key].update(
                        (t.owner, g, i, y)
                        for i, y in zip(t.request.cases, t.marks, strict=True)
                    )
                if design == "expanded":
                    snapshot = (t.request, len(t.history), t.history[-1])
                    histories[snapshot].append(
                        (tuple(sorted(t.old)), model(t.request, t.old).solution)
                    )
                    a, trace = result["adaptive"]
                    b, baseline = result["defer"]
                    delta = a["supported"] - b["supported"]
                    key = "/".join(
                        (
                            label,
                            k,
                            name,
                            "win" if delta > 0 else "loss" if delta < 0 else "tie",
                        )
                    )
                    if key not in examples:
                        examples[key] = {
                            "past": t.old,
                            "cases": t.request.cases,
                            "waves": t.waves,
                            "adaptive": [asdict(x) for x in trace],
                            "defer": [asdict(x) for x in baseline],
                        }
        print(label, k, len(rows), flush=True)
    out["memory"].extend(opening_pairs(histories, label))
    for key, people in sorted(users.items()):
        cohort, design, name = key
        head = {
            "panel": label,
            "cohort": cohort,
            "design": design,
            "module": name,
            "students": len(people),
        }
        main = totals[key, "adaptive"]
        out["coverage"].append(
            {
                **head,
                "episodes": main["tasks"],
                "items": main["items"],
                "errors": main["repaired"],
                "distinct_items": len(distinct[key]),
                "distinct_errors": sum(y == 0 for *_, y in distinct[key]),
                **totals[key, "fits"],
            }
        )
        for actor in ACTORS:
            out["policy"].append({**head, "controller": actor, **totals[key, actor]})
            if actor == "adaptive":
                continue
            for suffix in ("", "_error"):
                differences = [
                    row["adaptive" + suffix] - row[actor + suffix]
                    for row in people.values()
                ]
                out["paired"].append(
                    {
                        **head,
                        "metric": "error_followup" if suffix else "supported",
                        "control": actor,
                        "adaptive": sum(
                            row["adaptive" + suffix] for row in people.values()
                        ),
                        "baseline": sum(row[actor + suffix] for row in people.values()),
                        **compare(differences),
                    }
                )
        if design == "expanded":
            control = users[cohort, "no_contrast", name]
            if people.keys() != control.keys():
                raise RuntimeError("Ablation mismatched")
            for actor in ("adaptive", "defer", "myopic"):
                out["ablation"].append(
                    {
                        **head,
                        "controller": actor,
                        **compare(
                            [
                                row[actor] - control[i][actor]
                                for i, row in people.items()
                            ]
                        ),
                    }
                )


def audit(transfer, old, new, reports, *, matched=False, replication=False):
    reports.mkdir(parents=True, exist_ok=True)
    lib, lookup = integrate(load(transfer, "catalog"))
    labels = rubric(lookup)
    positions = {
        g: {int(s): dict(v) for s, v in ss.items()}
        for g, ss in load(old, "placements").items()
    }
    books = teaching_library(lib, labels, load(old, "lectures"))
    out = defaultdict(list)
    examples = {}
    with TemporaryDirectory() as d:
        exe = compile_solver(d)
        for arm, label in (("streams", "extended"), ("direct_streams", "direct")):
            analyze(
                arm,
                label,
                lib,
                labels,
                books,
                positions,
                old,
                new,
                exe,
                out,
                examples,
                REPLICA if replication else PANELS,
                matched,
            )
    for name, rows in out.items():
        csv_file(reports / (name + ".csv"), rows)
    (reports / "examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("transfer", "old", "new", "reports"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--matched", action="store_true")
    a = parser.parse_args()
    audit(**vars(a))
