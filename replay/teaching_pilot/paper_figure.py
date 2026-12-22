"""Rebuild the original three-panel EduPlanBench Figure 3 from full-run tables.

Usage: python paper_figure.py KDD_tables figures
Python 3.13, Matplotlib 3.10.8 (Agg, DejaVu Serif), NumPy 2.2.6.
"""

import argparse
import csv
import math
from pathlib import Path

# Geometry in pixels at the resolution of the original manuscript artwork.
WIDTH, HEIGHT, DPI = 5118, 3491, 600
TITLES = (
    "Track 1: Prerequisite-aware Planning",
    "Track 2: Misconception Correction",
    "Track 3: KT-based Closed-loop Control",
)
HEADINGS = ("#3a7a9e", "#6b4c8a", "#b8862e")
BARS = ("#d6eaf4", "#e7def2", "#f7eccf")
LINES = (
    ("#c45a38", "#d97a55", "#a84830", "#e89570"),
    ("#2e6b58", "#3f8a72", "#1f5245", "#5aa88c"),
    ("#3e5a8a", "#5278a8", "#2d4268", "#6b90b8"),
)
# First three series come from the main table, the last two from track diagnostics.
SERIES = (
    ("AUP", "End", "Any", "Check", "Apply"),
    ("AUP", "End", "Own", "AllMath", "Mixed"),
    ("AUG", "Gain", "Pos", "Joint", "Bridge"),
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    def short(row):
        agent = row.get("Controller") or row["Agent"]
        return agent.removesuffix(" Planner").removesuffix("-style")

    keyed = {short(row): row for row in rows}
    if len(keyed) != 9 or len(rows) != len(keyed):
        raise ValueError(f"Expected one row per controller in {path}")
    return keyed


def load_series(tables):
    tables = Path(tables)
    main = read_rows(tables / "Table2.csv")
    names = list(main)
    original = [
        "One-shot",
        "CoT",
        "ReAct",
        "Step-by-step",
        "LLM+P",
        "LATS",
        "Plan-and-Act",
        "ReAcTree",
        "HiAgent",
    ]
    if set(names) == set(original):
        names = original
    combined = []
    for track, labels in enumerate(SERIES, 1):
        diag_path = tables / f"Table{8 + track}.csv"
        if not diag_path.exists():
            diag_path = tables / f"TableS{track + 1}.csv"
        diag = read_rows(diag_path)
        if diag.keys() != main.keys():
            raise ValueError(f"Controller mismatch for track {track}")
        values = []
        for i, label in enumerate(labels):
            table, key = (main, f"T{track} {label}") if i < 3 else (diag, label)
            vals = [float(table[name][key]) for name in names]
            if not all(
                math.isfinite(v) and (label in ("Gain", "AUG") or 0 <= v <= 1)
                for v in vals
            ):
                raise ValueError(f"T{track} {label} outside metric domain")
            values.append(vals)
        combined.append(values)
    return names, combined


def draw(tables, out):
    import matplotlib as mpl
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names, data = load_series(tables)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "figure3_values.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Track", "Controller", "Metric", "Value", "Units", "Symbol", "BestBar"]
        )
        for t, track in enumerate(data):
            for metric, vals, symbol in zip(
                SERIES[t], track, ("bar", "o", "s", "^", "D")
            ):
                unit = "pp" if metric in ("AUG", "Gain") else "fraction"
                for name, val in zip(names, vals):
                    writer.writerow(
                        [
                            t + 1,
                            name,
                            metric,
                            val,
                            unit,
                            symbol,
                            int(symbol == "bar" and val == max(vals)),
                        ]
                    )

    settings = {
        "font.family": "DejaVu Serif",
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "eduplanbench",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(settings)
        fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
        FigureCanvasAgg(fig)
        x = np.arange(len(names))
        for t, (bars, *curves) in enumerate(data):
            h = 2952 / 3.36
            top = 160.71428571 + t * 1.18 * h
            ax = fig.add_axes(
                [
                    318.66666667 / WIDTH,
                    (HEIGHT - top - h) / HEIGHT,
                    4752 / WIDTH,
                    h / HEIGHT,
                ]
            )
            ax.set_title(
                TITLES[t],
                loc="left",
                color=HEADINGS[t],
                fontweight="bold",
                fontsize=10,
                pad=6,
            )
            lo = min(0, math.floor(min(min(values) for values in data[t]) * 5) / 5)
            hi = max(
                1.08, max(max(values) for values in data[t]) + 0.08, max(bars) + 0.17
            )
            ax.set(xlim=(-0.55, 8.55), ylim=(lo, hi))
            ax.set_yticks(np.arange(lo, hi - 0.01, 0.2))
            ax.set_ylabel("Score", fontsize=9)
            ax.set_xticks(x)
            if t == 2:
                ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.3)
            peaks = np.array(bars) == max(bars)
            rects = ax.bar(
                x,
                bars,
                width=0.48,
                color=BARS[t],
                edgecolor=[
                    mpl.colors.to_rgba("#111111" if p else "#333333", 0.55)
                    for p in peaks
                ],
                linewidth=np.where(peaks, 2.0, 0.6),
            )
            labels = [s + " (pp)" if s in ("Gain", "AUG") else s for s in SERIES[t]]
            handles = []
            for y, color, marker, style in zip(
                curves, LINES[t], "os^D", ("-", "--", ":", "-.")
            ):
                (line,) = ax.plot(
                    x,
                    y,
                    linestyle=style,
                    marker=marker,
                    color=color,
                    lw=1.6,
                    ms=4.2,
                    mfc="white",
                    mew=1.2,
                )
                handles.append(line)
            for i in np.where(peaks)[0]:
                ax.text(
                    i,
                    bars[i] + 0.025,
                    "*",
                    va="bottom",
                    ha="center",
                    fontsize=12,
                    fontweight="bold",
                    color=HEADINGS[t],
                )
            ax.legend(
                handles + [rects],
                labels[1:] + labels[:1],
                loc="upper left",
                ncol=2,
                fontsize=6.5,
                framealpha=0.92,
                handlelength=1.8,
                columnspacing=0.9,
                labelspacing=0.5,
            )
        for ext, metadata in (
            ("png", {}),
            ("pdf", {"CreationDate": None}),
            ("svg", {"Date": None}),
        ):
            fig.savefig(out / ("figure3." + ext), dpi=DPI, metadata=metadata)
        fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(args.tables, args.out)
