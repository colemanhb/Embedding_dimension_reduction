#!/usr/bin/env python3
"""When does keeping 512 dimensions with PCA pay off against random removal?

Fixes PCA at 512 components and asks what random removal must keep to be at
least as accurate. On the tested grid (powers of two) random-512 is less
accurate than PCA-512 on most datasets, so random removal has to keep all 1024
dimensions, i.e. the original embeddings (no one-time cost). PCA-512 pays a
one-time cost (fit + reduce the corpus) and saves per query (half the scoring
work, minus projecting the query). The break-even is the query count after
which PCA-512's total cost is lower.

Datasets where random-512 already matches or beats PCA-512 are flagged: there
PCA-512 offers no accuracy gain at the same size, so it never pays off.

Reuses the cost model of plot_break_even.py; reads results only.

    python plot_pca512_break_even.py

Outputs:
    results/pca512_break_even.csv
    results/pca512_break_even.png
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

import plot_break_even as be

RESULTS = be.DEFAULT_RESULTS_DIR
K = 512


def row(rows, run, k):
    return next(r for r in rows if r["run"] == run and int(r["components"]) == k)


def main() -> None:
    names = sorted(p.name for p in RESULTS.iterdir() if (p / f"{p.name}_all_results.csv").is_file())
    table = []
    for name in names:
        d = be.load_dataset(RESULTS, name)
        if d is None:
            continue
        rows = d["rows"]
        pca, rnd = row(rows, "pca", K), row(rows, "random", K)
        original = {**row(rows, "original", 1024), "run": "random"}
        pca_acc = be.number(pca["relative_performance_percent"])
        rnd_acc = be.number(rnd["relative_performance_percent"])
        entry = {"dataset": name, "documents": d["n_docs"],
                 "pca512_relative_percent": round(pca_acc, 2),
                 "random512_relative_percent": round(rnd_acc, 2),
                 "pca_more_accurate": pca_acc > rnd_acc}
        for kind in ("measured", "flops"):
            point = be.break_even(be.costs(pca, kind, d), be.costs(original, kind, d))
            entry[f"break_even_queries_{kind}"] = point if entry["pca_more_accurate"] else float("inf")
        table.append(entry)
    table.sort(key=lambda e: e["documents"])

    with (RESULTS / "pca512_break_even.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        for e in table:
            writer.writerow({k: ("never" if v == float("inf") else v) for k, v in e.items()})

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.6))
    never_x = 3e6
    labelled = False
    for y, e in enumerate(table):
        if not e["pca_more_accurate"]:
            ax.text(1.5, y, f"random-512 more accurate ({e['random512_relative_percent']:.1f}% vs "
                    f"{e['pca512_relative_percent']:.1f}%): PCA-512 never pays off",
                    va="center", fontsize=8, color="#555555")
            continue
        flops, meas = e["break_even_queries_flops"], e["break_even_queries_measured"]
        mx = never_x if meas == float("inf") else max(meas, 1)
        ax.plot([flops, mx], [y, y], color="#cccccc", linewidth=2, zorder=1)
        ax.scatter(flops, y, s=50, color=be.PCA_COLOR, zorder=3,
                   label=None if labelled else "FLOP estimate")
        ax.scatter(mx, y, s=50, facecolor="white", edgecolor=be.PCA_COLOR, linewidth=2, zorder=3,
                   marker=">" if meas == float("inf") else "o",
                   label=None if labelled else "Measured time")
        labelled = True
        left = mx >= flops
        ax.text(flops / 1.35 if left else flops * 1.35, y, f"{flops:,.0f}", ha="right" if left else "left", va="center", fontsize=8)
    ax.set_yticks(range(len(table)),
                  [f"{e['dataset']} ({e['documents']:,} docs)\nPCA {e['pca512_relative_percent']:.1f}% "
                   f"vs random {e['random512_relative_percent']:.1f}%" for e in table], fontsize=8)
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xscale("log")
    ax.set_xlim(1, 1e7)
    ax.axvline(never_x, color="#999999", linestyle=":", linewidth=1)
    ax.text(never_x * 1.1, len(table) - 0.55, "never", ha="left", fontsize=8, color="#555555")
    ax.set_xlabel("Queries after which PCA-512 is cheaper than random removal at equal accuracy (log)")
    ax.set_title("Break-even for PCA-512 vs. random removal (which must keep all 1024 dims to match)",
                 fontsize=10)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "pca512_break_even.png", dpi=150)

    for e in table:
        f = lambda v: "never" if v == float("inf") else f"{v:,.0f}"
        print(f"{e['dataset']:18} flops {f(e['break_even_queries_flops']):>8}   measured {f(e['break_even_queries_measured']):>8}")


if __name__ == "__main__":
    main()
