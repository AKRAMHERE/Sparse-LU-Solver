#!/usr/bin/env python3
"""Plot fill-in and runtime vs matrix size from the benchmark CSV.

Usage: python3 scripts/plot_results.py [results/results.csv] [docs]
Writes fill_in.png, factor_time.png, solve_time.png into the output folder and a markdown
summary table (largest size of every case) to results/summary.md.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated pair)
CASES = ["ladder-natural", "ladder-shuffled", "grid-natural", "grid-shuffled", "random"]
TITLES = {
    "ladder-natural": "Resistor ladder, natural numbering",
    "ladder-shuffled": "Resistor ladder, shuffled numbering",
    "grid-natural": "2D resistor grid, natural numbering",
    "grid-shuffled": "2D resistor grid, shuffled numbering",
    "random": "Random sparse (unsymmetric)",
}

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
})


def panel_grid(title):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig, axes.ravel()


def style(ax, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):  # plain numbers on major ticks, no minor tick labels
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(True, color=GRID, linewidth=0.6, which="major")
    ax.set_xlabel("matrix size n")
    ax.set_ylabel(ylabel)


def draw(ax, df, lines):
    """lines: list of (ordering rows to use, column, label, color, marker, linestyle)."""
    for ordering, column, label, color, marker, ls in lines:
        d = df[df.ordering == ordering].sort_values("n")
        ax.plot(d.n, d[column], label=label, color=color, marker=marker, linestyle=ls,
                linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=1)


def figure(df, title, ylabel, lines, out, floor=None):
    fig, axes = panel_grid(title)
    for ax, case in zip(axes, CASES):
        style(ax, ylabel)
        ax.set_title(TITLES[case])
        draw(ax, df[df.case == case], lines)
        if floor:  # fill factor cannot go below 1: start the axis just under it, top fitted to the data
            top = df[df.case == case].fill_factor.max()
            ax.set_ylim(floor, top * 1.3)
            if top < 3:  # narrow range: label the minor ticks too so values can be read off
                ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(handles, labels, loc="center left", frameon=False, fontsize=10)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    csv = Path(sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv)
    df["factor_plus_order_ms"] = df.factor_ms + df.order_ms
    def eig(col):  # Eigen is measured once per matrix; both ordering rows carry it, so use the "none" rows
        return ("none", col, "Eigen SparseLU incl. COLAMD (reference)", "#7f7f7f", None, ":")

    figure(df, "Fill-in: nnz(L) + nnz(U) relative to nnz(A)  (lower is better)", "fill factor",
           [("none", "fill_factor", "LU, original ordering", BLUE, "o", "-"),
            ("rcm", "fill_factor", "LU + reverse Cuthill-McKee", ORANGE, "s", "-")],
           out / "fill_in.png", floor=0.9)
    figure(df, "Factorization time, median in ms  (lower is better)", "milliseconds",
           [("none", "factor_ms", "LU, original ordering", BLUE, "o", "-"),
            ("rcm", "factor_ms", "LU + reverse Cuthill-McKee", ORANGE, "s", "-"),
            ("rcm", "factor_plus_order_ms", "... including RCM ordering time", ORANGE, None, "--"),
            eig("eigen_factor_ms")],
           out / "factor_time.png")
    figure(df, "Solve time for one right-hand side, median in ms  (lower is better)", "milliseconds",
           [("none", "solve_ms", "LU, original ordering", BLUE, "o", "-"),
            ("rcm", "solve_ms", "LU + reverse Cuthill-McKee", ORANGE, "s", "-"),
            eig("eigen_solve_ms")],
           out / "solve_time.png")

    # Markdown table of the largest size per case (the numbers quoted in the README).
    rows = ["| case | n | ordering | bandwidth | nnz(L)+nnz(U) | fill factor | RCM ms | factor ms | solve ms |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for case in CASES:
        d = df[df.case == case]
        for _, r in d[d.n == d.n.max()].sort_values("ordering", ascending=False).iterrows():
            rows.append(f"| {case} | {r.n} | {r.ordering} | {r.bandwidth} | {r.nnz_L + r.nnz_U:,} | "
                        f"{r.fill_factor:.2f} | {r.order_ms:.2f} | {r.factor_ms:.2f} | {r.solve_ms:.3f} |")
    Path("results/summary.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print(f"\nwrote 3 PNGs to {out}/ and results/summary.md")


if __name__ == "__main__":
    main()
