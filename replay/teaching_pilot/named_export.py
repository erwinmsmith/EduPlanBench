"""Paper-only export. Accept complete named-agent trajectory grids and matched controls."""

import csv
import gzip
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from . import paper_kdd, paper_paths, paper_tables
from .named_audit import inspect_run
from .named_policy import CITES, NAMES
from .named_run import filename
from .workshop_actor import dump

METHODS = (
    "Commit to a calendar from one worked example. Bind the scheduled targets to feasible actions.",
    "Use worked examples with intermediate explanations and return a justified action.",
    "Generate a zero-shot solution and extract the action in a separate model call.",
    "Interleave an intent and action with the observed outcome in a persistent trajectory.",
    "Translate the objective to PDDL, solve with Fast Downward and ground the resulting operators.",
    "Generate and evaluate branches, select with UCT, simulate, back up values and reflect after failures.",
    "Use a planner, a separate executor and an updated plan after observed actions.",
    "Expand agent nodes under sequence, fallback and parallel control. Recall prior work and propagate status.",
    "Archive completed subgoals, summarize their outcomes and allow explicit retrieval of the underlying steps.",
)


def assemble(main, combined):
    counts = Counter()
    usage = Counter()
    for t, n in paper_tables.N.items():
        for q in (4, 1, 2, 3):
            folder = paper_tables.folder(combined, q, t)
            folder.mkdir(exist_ok=True, parents=True)
            for i in range(1, n + 1):
                runs = []
                for m in NAMES:
                    for k in range(2 if t == 3 else 1):
                        path = filename(main, q, t, m, i, k)
                        entry = json.loads(gzip.decompress(path.read_bytes()))
                        row = entry["run"]
                        if (
                            entry["track"],
                            entry["quarter"],
                            entry["id"],
                            row["mode"],
                            row.get("tape", 0),
                        ) != (t, q, i, m, k):
                            raise ValueError(f"Method or identifier mismatch in {path}")
                        counts[t, q, m] += 1
                        paper_tables.measure(t, row)
                        for kind, value in inspect_run(t, row).items():
                            usage[m, kind] += value
                        # Exclude large traces only in the temporary aggregate input.
                        for d in row["log"]:
                            d.pop("events")
                        runs.append(row)
                # Retain every unit, including any failed or rejected action.
                failed = sum(any(d["invalid"] for d in row["log"]) for row in runs)
                status = (
                    "invalid" if failed == len(runs) else "partial" if failed else "ok"
                )
                obj = dict(track=t, id=i, quality=status, runs=runs)
                (folder / f"{i:04}.json.gz").write_bytes(
                    gzip.compress(dump(obj).encode(), compresslevel=1, mtime=0)
                )
    if sum(counts.values()) != 67356:
        raise ValueError("Incomplete grid")
    return counts, usage


def references(tables, latex):
    """Original table order is keyed by method name. No positional relabeling."""
    tbl = tables / "Table2.csv"
    with tbl.open() as f:
        h, *rows = csv.reader(f)
    if (
        len(h) != 11
        or h[:2] != ["Backbone", "Controller"]
        or any(r[0] != "Flash" for r in rows)
        or tuple(r[1] for r in rows) != NAMES
    ):
        raise ValueError("Mismatched Table 2 agents")
    path = latex / "fragments/Table2.tex"
    text = path.read_text().replace(
        r"\textbf{Backbone} & \textbf{Controller}", r"\textbf{Authors} & \textbf{Agent}"
    )
    for row, (author, ref, name) in zip(rows, CITES, strict=True):
        old = "Flash & " + row[1] + " &"
        if text.count(old) != 1:
            raise ValueError(old)
        row[0] = author + " et al."
        row[1] = name
        text = text.replace(old, row[0] + r"~\citep{" + ref + "} & " + name + " &")
    path.write_text(text)
    paper_tables.save(tables, "Table2", ["Authors", "Agent", *h[2:]], rows)
    for i in (3, 4, 7, 9, 10, 11, 12, 13):
        path = latex / f"fragments/Table{i}.tex"
        path.write_text(
            path.read_text().replace(r"\textbf{Controller}", r"\textbf{Agent}")
        )
        path = tables / f"Table{i}.csv"
        with path.open() as f:
            h, *rows = csv.reader(f)
        paper_tables.save(
            tables,
            "Table" + str(i),
            ["Agent" if x == "Controller" else x for x in h],
            rows,
        )
    if any(a in text for a in ("Agenda &", "Live &", "Horizon &")):
        raise ValueError("Legacy agent")
    if text.count(r"\citep{") != 9:
        raise ValueError("Expected nine method citations")


def export(main, rules, dest):
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "READY").unlink(missing_ok=True)
    raw = dest / "tables"
    raw.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paired.", dir=dest) as work:
        work = Path(work)
        counts, usage = assemble(main, work)
        paper_tables.build(work, raw, rules, controllers=NAMES, methods=METHODS)
        paper_paths.build(work, rules, raw, controllers=NAMES)
    (raw / "agenda.csv").replace(raw / "panel_quality.csv")

    paper_tables.save(
        raw,
        "coverage",
        ["Track", "Budget", "Agent", "Episodes"],
        [(t, q * 25, m, n) for (t, q, m), n in sorted(counts.items())],
    )
    paper_tables.save(
        raw,
        "execution",
        ["Agent", "Event", "Count"],
        [(m, ev, num) for (m, ev), num in sorted(usage.items())],
    )
    with sqlite3.connect(f"file:{main}/receipts.db?mode=ro", uri=True) as db:
        if db.execute("select distinct model from calls").fetchall() != [
            ("deepseek-flash",)
        ]:
            raise ValueError("Unexpected model in request cache")
        paper_tables.save(
            raw,
            "receipts",
            ["Role", "Model", "Requests", "Tokens"],
            db.execute(
                "select role,model,count(*),sum(tokens) from calls group by role,model order by role,model"
            ),
        )
    if Path("kt_reference.csv").exists():
        shutil.copy2("kt_reference.csv", raw)
    kdd = dest / "KDD_tables"
    tex = dest / "latex"
    paper_kdd.build(raw, kdd, tex, plots=False)
    references(kdd, tex)
    py = Path(".plotenv/bin/python")
    subprocess.run(
        [
            str(py) if py.is_file() else sys.executable,
            str(Path(__file__).with_name("paper_figure.py")),
            str(kdd),
            str(tex),
        ],
        check=True,
    )
    if len(list(csv.DictReader((tex / "figure3_values.csv").open()))) != 135:
        raise ValueError("Incomplete Figure 3")
    (dest / "READY").write_text("67356 episodes, 13 tables, 135 plotted values\n")


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
