#!/usr/bin/env python3
"""Total time of PCA vs. random removal when half of the dimensions are removed.

Both methods keep the same number of dimensions (default: half of the original
embedding size, 512 for E5-large). For each dataset, the total time to answer
Q queries is

    total(Q) = one-time cost + Q x per-query cost

  one-time cost  = fit (PCA only) + reduce every document   (index_build_s)
  per-query cost = reduce the query + score + top-10

and the figure plots total(Q) for both methods, one panel per dataset. Where
the lines cross, the cheaper method changes. Each panel's title also shows the
accuracy each method reaches at this size, since equal size is not equal
accuracy.

Costs come from the <dataset>_all_results.csv files written by
run_nfcorpus_pca.py; nothing is re-measured. Top-10 selection uses one shared
time per dataset (see plot_break_even.py). Embedding the corpus and the queries
is the same for both methods and is left out.

    python compare_half_dimensions.py                     # every dataset, measured time
    python compare_half_dimensions.py --kind flops        # analytic FLOP estimates
    python compare_half_dimensions.py --datasets fiqa nq --components 256

Outputs:
    results/half_dimensions_total_<kind>.png
    results/half_dimensions_total_<kind>.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_break_even as be
from panel_labels import label_panels

QUERY_RANGE = (1.0, 1e9)


def run_at(dataset: dict, run: str, components: int) -> dict:
    for row in dataset["rows"]:
        if row["run"] == run and int(row["components"]) == components:
            return row
    raise SystemExit(f"{dataset['name']}: no {run} run with {components} components")


def crossover(a: tuple[float, float], b: tuple[float, float]) -> float | None:
    """Query count where lines a and b meet, or None if they never do for Q > 0."""
    (a_one, a_each), (b_one, b_each) = a, b
    if a_each == b_each:
        return None
    point = (b_one - a_one) / (a_each - b_each)
    return point if point > 0 else None


def cheaper(pca: tuple[float, float], rand: tuple[float, float], queries: float) -> str:
    pca_total = pca[0] + queries * pca[1]
    rand_total = rand[0] + queries * rand[1]
    return "PCA" if pca_total < rand_total else "random"


def summarize(dataset: dict, components: int, kind: str) -> dict:
    pca_row = run_at(dataset, "pca", components)
    rand_row = run_at(dataset, "random", components)
    pca = be.costs(pca_row, kind, dataset)
    rand = be.costs(rand_row, kind, dataset)
    point = crossover(pca, rand)
    return {
        "dataset": dataset["name"],
        "documents": dataset["n_docs"],
        "components": components,
        "pca_relative_percent": be.number(pca_row["relative_performance_percent"]),
        "random_relative_percent": be.number(rand_row["relative_performance_percent"]),
        "pca_one_time": pca[0],
        "pca_per_query": pca[1],
        "random_one_time": rand[0],
        "random_per_query": rand[1],
        "crossover_queries": point,
        # Which method is cheaper before and after the crossover (or throughout).
        "cheaper_at_first": "PCA" if pca[0] < rand[0] else "random",
        "cheaper_eventually": ("PCA" if pca[1] < rand[1] else "random") if point is not None
                              else cheaper(pca, rand, 1.0),
    }


def format_count(value: float) -> str:
    return f"{value:,.0f}" if value < 1e6 else f"{value:.1e}"


def format_time(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1e3:.3g} ms"
    if seconds < 60:
        return f"{seconds:.3g} s"
    if seconds < 3600:
        return f"{seconds / 60:.3g} min"
    return f"{seconds / 3600:.3g} h"


def describe(entry: dict) -> str:
    point = entry["crossover_queries"]
    if point is None or point < 1:
        return f"{entry['cheaper_eventually']} cheaper throughout"
    return (f"{entry['cheaper_at_first']} cheaper until {format_count(point)} queries, "
            f"then {entry['cheaper_eventually']}")


def plot(path: Path, datasets: list[dict], entries: list[dict], kind: str, components: int) -> None:
    queries = np.logspace(np.log10(QUERY_RANGE[0]), np.log10(QUERY_RANGE[1]), 300)
    columns = 4
    rows = int(np.ceil(len(entries) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 3.5 * rows), squeeze=False)
    unit = "seconds" if kind == "measured" else "FLOPs"
    for ax, dataset, entry in zip(axes.flat, datasets, entries):
        pca_total = entry["pca_one_time"] + queries * entry["pca_per_query"]
        rand_total = entry["random_one_time"] + queries * entry["random_per_query"]
        ax.plot(queries, pca_total, color=be.PCA_COLOR, linewidth=2,
                label=f"PCA ({entry['pca_relative_percent']:.1f}% accuracy)")
        ax.plot(queries, rand_total, color=be.RANDOM_COLOR, linewidth=2,
                label=f"Random ({entry['random_relative_percent']:.1f}% accuracy)")
        point = entry["crossover_queries"]
        if point is not None and QUERY_RANGE[0] <= point <= QUERY_RANGE[1]:
            total = entry["pca_one_time"] + point * entry["pca_per_query"]
            ax.plot([point], [total], marker="o", markersize=8, color="black",
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*QUERY_RANGE)
        ax.grid(True, which="major", alpha=0.25)
        ax.set_title(f"{dataset['name']} ({dataset['n_docs']:,} docs)", fontsize=9)
        ax.text(0.03, 0.97, describe(entry), transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        ax.legend(loc="lower right", fontsize=7, frameon=False)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(entries):]:
        ax.axis("off")
    label_panels(list(axes.flat)[:len(entries)])
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Total cost ({unit})", fontsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel("Queries answered", fontsize=9)
    source = "measured time" if kind == "measured" else "FLOP estimates"
    fig.suptitle(f"Total cost of keeping {components} dimensions: PCA vs. random removal ({source})", y=1.0)
    note = ("Total = one-time cost (PCA fit + reduce documents) + queries x (reduce query + score + top-10). "
            "Embedding time is the same for both and is left out. Black dot: the lines cross.")
    if kind == "flops":
        note += "\nFLOPs count arithmetic only; selecting the kept columns for random removal counts as 0."
    fig.text(0.5, -0.01, note, ha="center", fontsize=8, color="dimgray")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, entries: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        for entry in entries:
            writer.writerow({**entry, "crossover_queries": entry["crossover_queries"] or "none"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=be.DEFAULT_RESULTS_DIR)
    parser.add_argument("--datasets", nargs="+", default=None, help="Default: every dataset with cost results")
    parser.add_argument("--components", type=int, default=None,
                        help="Dimensions both methods keep (default: half of the original size)")
    parser.add_argument("--kind", choices=["measured", "flops"], default="measured",
                        help="Cost from measured time (default) or analytic FLOP estimates")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = args.datasets or sorted(p.name for p in args.results_dir.iterdir() if p.is_dir())
    datasets = [d for d in (be.load_dataset(args.results_dir, name) for name in names) if d is not None]
    if not datasets:
        raise SystemExit("No datasets with cost results found")
    datasets.sort(key=lambda d: d["n_docs"])

    entries = []
    for dataset in datasets:
        original = next(row for row in dataset["rows"] if row["run"] == "original")
        components = args.components or int(original["components"]) // 2
        entries.append(summarize(dataset, components, args.kind))

    stem = f"half_dimensions_total_{args.kind}"
    png, csv_path = args.results_dir / f"{stem}.png", args.results_dir / f"{stem}.csv"
    plot(png, datasets, entries, args.kind, entries[0]["components"])
    write_csv(csv_path, entries)

    for entry in entries:
        one = format_time if args.kind == "measured" else format_count
        print(f"{entry['dataset']:18} PCA {one(entry['pca_one_time']):>10} + Q x {one(entry['pca_per_query']):>10}"
              f"   random {one(entry['random_one_time']):>10} + Q x {one(entry['random_per_query']):>10}"
              f"   {describe(entry)}")
    print(f"Saved {png}\nSaved {csv_path}")


if __name__ == "__main__":
    main()
