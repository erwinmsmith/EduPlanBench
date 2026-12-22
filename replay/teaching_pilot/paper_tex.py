"""Render the CSV tables as LaTeX fragments and the full-budget Figure 3."""

import argparse
import csv
from pathlib import Path


def read(path, name):
    with (path / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def fragment(path, name):
    header, *body = read(path, name)
    grouped = name in ("Table2", "Table3")
    left = 2 if name in ("Table2", "TableS5") else 1
    narrow = name in ("Table4", "Table7")
    numeric = grouped or name in ("TableS2", "TableS3", "TableS4", "TableS5")
    wide = r">{\raggedright\arraybackslash}X"
    layout = {
        "Table4": "lll" + wide,
        "Table5": "ll" + wide,
        "Table6": "l" + wide + wide,
        "Table7": "llrl" + wide,
        "TableS1": "l" + wide,
        "TableS6": "lll" + wide,
    }
    cols = layout.get(name, "l" * left + "r" * (len(header) - left))
    font = (
        r"\scriptsize"
        if narrow
        else r"\footnotesize"
        if name in ("Table5", "Table6")
        else r"\small"
    )
    spacing = "2.1" if narrow else "3" if name in ("Table5", "Table6") else "5.5"
    lines = [
        r"\begingroup",
        r"\centering",
        font,
        r"\setlength{\tabcolsep}{" + spacing + "pt}",
        r"\renewcommand{\arraystretch}{1.14}",
    ]
    if name in layout:
        lines.append(r"\begin{tabularx}{\linewidth}{@{}" + cols + r"@{}}")
    else:
        if grouped:
            lines.append(r"\resizebox{\linewidth}{!}{%")
        lines.append(r"\begin{tabular}{@{}" + cols + r"@{}}")
    lines.append(r"\toprule")
    if grouped:
        lines.append(
            " & ".join(
                [""] * left
                + [
                    r"\multicolumn{3}{c}{\textbf{Track " + str(t) + r"}}"
                    for t in range(1, 4)
                ]
            )
            + r"\\"
        )
        lines.append(
            "".join(
                r"\cmidrule(lr){" + str(j + 1) + "-" + str(j + 3) + "}"
                for j in range(left, left + 9, 3)
            )
        )
        header = header[:left] + [s.split(" ", 1)[1] for s in header[left:]]
    lines.append(" & ".join(r"\textbf{" + k + "}" for k in header) + r"\\\midrule")
    for i, row in enumerate(body):
        if (name in ("Table4", "Table7", "TableS6") and i in (4, 8)) or (
            name == "TableS5" and i in (9, 18)
        ):
            lines.append(r"\midrule")
        if numeric:
            for c in range(left, len(row)):
                raw = float(row[c])
                row[c] = f"{raw:.4f}"
                if name == "Table2" and raw == max(
                    float(x[c]) for x in read(path, name)[1:]
                ):
                    row[c] = r"\textbf{" + row[c] + "}"
        if name in ("Table4", "Table7", "TableS6"):
            row = [s.replace("-0.", r"$-$0.") for s in row]
        lines.append(" & ".join(row) + r"\\")
    lines.extend(
        [r"\bottomrule", r"\end{tabularx}" if name in layout else r"\end{tabular}"]
    )
    if grouped:
        lines.append("}")
    lines.append(r"\par\endgroup")
    return "\n".join(lines) + "\n"


def figures(path, out):
    """Replace only Figure 3. Figures 1 and 2 are the manuscript artwork."""
    from .paper_figure import draw

    draw(path, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    dest = args.out / "fragments"
    dest.mkdir(exist_ok=True, parents=True)
    for file in args.tables.glob("Table*.csv"):
        (dest / (file.stem + ".tex")).write_text(fragment(args.tables, file.stem))
    figures(args.tables, args.out)
