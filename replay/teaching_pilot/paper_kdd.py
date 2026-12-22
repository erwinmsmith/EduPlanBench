"""Render KDD tables 1-13. Join the original case tables on their common trace IDs."""

import argparse
import shutil
from pathlib import Path

from .paper_run import RULES
from .paper_tables import save
from .paper_tex import figures, fragment, read

NAMES = [
    "Fixed order",
    "Precomputed schedule",
    "Local matching",
    "Shared matching",
    "Quantity order",
    "Final first",
    "Local plan",
    "Reservation",
    "Scheduled greedy",
    "Online greedy",
    "Two-step preplan",
    "Two-step online",
]
CROSSWALK = {
    **{i: str(i) for i in range(1, 7)},
    7: "S1",
    9: "S2",
    10: "S3",
    11: "S4",
    12: "S5",
}


def merged(k, head, rows, col, small=False):
    tex = [
        r"\begingroup\centering",
        r"\footnotesize" if small else r"\small",
        r"\setlength{\tabcolsep}{4.2pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabularx}{\linewidth}{@{}" + col + r"@{}}",
        r"\toprule",
        " & ".join(r"\textbf{" + x + "}" for x in head) + r"\\\midrule",
    ]
    for i, row in enumerate(rows):
        if i in (4, 8):
            tex.append(r"\midrule")
        tex.append(" & ".join([s.replace("-0.", r"$-$0.") for s in row]) + r"\\")
    tex += [r"\bottomrule\end{tabularx}\par\endgroup"]
    return "\n".join(tex) + "\n"


def build(tables, new, p, *, plots=True):
    new.mkdir(exist_ok=True, parents=True)
    dest = p / "fragments"
    dest.mkdir(exist_ok=True, parents=True)
    for num, source in CROSSWALK.items():
        name = f"Table{source}"
        (dest / f"Table{num}.tex").write_text(fragment(tables, name))
        shutil.copy2(tables / f"{name}.csv", new / f"Table{num}.csv")
    grid = {(int(row[0]), row[1]): row[3:] for row in read(tables, "budget_grid")[1:]}
    rules = [(t, m) for t in RULES for m in RULES[t]]
    cols = r">{\raggedright\arraybackslash}X"
    header = ["Track", "Rule", "B25", "B50", "B75", "B100"]
    controls = [
        ["T" + str(t), name, *grid[t, m]]
        for name, (t, m) in zip(NAMES, rules, strict=True)
    ]
    save(new, "Table8", header, controls)
    brief = [[*r[:2], *[f"{float(x):.4f}" for x in r[2:]]] for r in controls]
    (dest / "Table8.tex").write_text(merged(8, header, brief, "l" + cols + "rrrr"))
    cases = []
    for x, y in zip(
        read(tables, "Table7")[1:], read(tables, "TableS6")[1:], strict=True
    ):
        k, ident = y[0].split(" / ")
        if not (x[0] == k and x[1] == y[1] and x[3:] == y[2:]):
            raise ValueError("Inconsistent case trace")
        cases.append([k, ident, x[1], x[2], x[3], x[4]])
    header = ["Case", "Record", "Controller", "Steps", "Result", "Trajectory"]
    save(new, "Table13", header, cases)
    (dest / "Table13.tex").write_text(merged(13, header, cases, "lllrl" + cols, True))
    if plots:
        figures(tables, p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for a in ("tables", "csv_out", "tex_out"):
        parser.add_argument(a, type=Path)
    args = parser.parse_args()
    build(args.tables, args.csv_out, args.tex_out)
