"""Rebuild the three-panel results chart from the primary experiment."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

T = Path("tables")
with (T / "Table2.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
fig, axes = plt.subplots(3, 1, figsize=(7.55, 6.15), sharex=True)
titles = [
    "Prerequisite-aware planning",
    "Diagnosis and dialogue reconstruction",
    "Closed-loop response replay",
]
for k, ax in enumerate(axes, 1):
    x = np.arange(len(rows))
    m = "FirstPass" if k == 2 else "PR"
    bar = np.array([float(r[f"T{k} Overall"]) for r in rows])
    ax.bar(
        x,
        bar,
        color=["#c9e5f4", "#e4d9f3", "#f9e8bd"][k - 1],
        width=0.58,
        edgecolor=["#324f68" if y == bar.max() else "#92a4b0" for y in bar],
        linewidth=[1.4 if y == bar.max() else 0.55 for y in bar],
        label="Overall",
    )
    for name, col, sym, sty in zip(
        ["GSR", m], ["#a7351e", "#085e64"], ["o", "s"], ["-", "--"]
    ):
        data = np.array([float(r[f"T{k} {name}"]) for r in rows])
        ax.plot(
            x,
            data,
            marker=sym,
            color=col,
            linestyle=sty,
            lw=1.65,
            ms=5,
            mfc="white",
            mew=1.3,
            label=name,
        )
    ax.set_title(
        f"Track {k}    {titles[k - 1]}",
        fontsize=11,
        loc="left",
        fontweight="bold",
        color="#15354a",
        pad=8,
    )
    ax.set_ylim(-0.01, 1.055)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.grid(axis="y", color="#ced9df", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.5, 8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=9.5)
    ax.legend(
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.01),
        fontsize=9.3,
        columnspacing=1.0,
        borderaxespad=0,
        handlelength=1.5,
        frameon=False,
        handletextpad=0.4,
    )
axes[-1].set_xticks(
    np.arange(len(rows)),
    [r["Controller"] for r in rows],
    rotation=30,
    ha="right",
    rotation_mode="anchor",
)
fig.subplots_adjust(left=0.061, right=0.987, top=0.941, hspace=0.4, bottom=0.112)
for ext in ("pdf", "svg", "png"):
    fig.savefig(T / f"Figure3.{ext}", dpi=250, facecolor="white")
