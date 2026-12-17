"""Booktabs fragments with the original exhibit numbers and column counts."""

import csv
from pathlib import Path

T = Path("tables")
D = T / "fragments"
D.mkdir(exist_ok=True)


def table(key):
    k = "Table" + key if key != "Rules" else key
    with (T / (k + ".csv")).open(encoding="utf-8-sig") as f:
        head, *rows = list(csv.reader(f))
    multi = key in ("2", "3", "Rules")
    pos = 1 if key == "3" else 2
    if multi:
        style = "l" * pos + "r" * 9
        head = [x.split()[-1] for x in head]
    else:
        style = {
            "1": "lccc",
            "4": "llcX",
            "5": "llX",
            "6": "lXX",
            "7": "llrrX",
            "S1": "lX",
            "S6": "lllX",
            "S5": "llrrrr",
        }.get(key, "l" + "r" * (len(head) - 1))
    assert len(head) == len(style) and all(len(row) == len(head) for row in rows)
    compact = key in ("4", "7", "3")
    space = "2.0" if compact else ("4" if key in ("5", "6") else "5.3")
    lines = [
        r"\begingroup",
        r"\setlength{\tabcolsep}{" + space + r"pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\centering",
        r"\scriptsize" if compact else r"\small",
    ]
    fit = multi or key == "1"
    if fit:
        lines.append(r"\resizebox{\linewidth}{!}{%")
    if "X" in style:
        lines.append(
            r"\begin{tabularx}{\linewidth}{@{}"
            + style.replace("X", r">{\raggedright\arraybackslash}X")
            + r"@{}}"
        )
    else:
        lines.append(r"\begin{tabular}{@{}" + style + r"@{}}")
    lines.append(r"\toprule")
    if multi:
        lines.append(
            " & ".join(
                [""] * pos
                + [
                    r"\multicolumn{3}{c}{\textbf{Track " + str(i) + "}}"
                    for i in (1, 2, 3)
                ]
            )
            + r"\\"
        )
        lines.append(
            "".join(
                r"\cmidrule(lr){"
                + str(pos + i * 3 + 1)
                + "-"
                + str(pos + i * 3 + 3)
                + "}"
                for i in range(3)
            )
        )
    lines.append(" & ".join(r"\textbf{" + v + "}" for v in head) + r"\\\midrule")
    for j, row in enumerate(rows):
        if (key == "S5" and j in [9, 18]) or (key in ["4", "7", "S6"] and j in [4, 8]):
            lines.append(r"\midrule")
        if multi:
            for col in range(pos, len(head)):
                if key == "3" and (col - pos) % 3 == 0:
                    continue
                if float(row[col]) == max(
                    float(r[col].replace("\\textbf{", "").rstrip("}")) for r in rows
                ):
                    row[col] = r"\textbf{" + row[col] + "}"
        lines.append(" & ".join(row) + r"\\")
    lines.extend(
        [r"\bottomrule", r"\end{tabularx}" if "X" in style else r"\end{tabular}"]
    )
    if fit:
        lines.append("}")
    lines.append(r"\par\endgroup")
    (D / (k + ".tex")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for key in [
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "S6",
        "Rules",
    ]:
        table(key)
