#!/usr/bin/env python3
"""Plot when PCA becomes cheaper than random dimension removal.

Reads the <dataset>_all_results.csv files that run_nfcorpus_pca.py wrote to
results/<dataset>/ and makes no new measurements, so it runs in seconds on a
laptop.

For a given accuracy target, each method uses the smallest tested n that
reaches it (random removal judged on its mean over repeats). The total cost of
answering Q queries is then

    one-time cost + Q x per-query cost

  one-time cost  = fit + reduce every document   (index_build_s)
  per-query cost = reduce the query + search     (online_s_per_query)

PCA usually has the larger one-time cost (fitting) and, at high targets, the
smaller per-query cost (it needs fewer dimensions), so it becomes cheaper after
enough queries: the break-even point. If random removal needs all dimensions,
nothing is removed and it is costed as the original embeddings, as in
run_nfcorpus_pca.py.

Each figure is made twice: from measured times, and from the analytic FLOP
estimates in the same CSVs (free of timing noise).

Top-10 selection is costed the same for every run of a dataset: the fastest
top-10 time measured on it. Choosing the 10 best of N scores does not depend on
n or on the method, but on corpora of millions of documents its measured time
varies about 15x between runs, because each batch allocates a temporary
array of several GB. Using one shared value removes that noise. It cancels out
of the break-even point, which depends only on the costs that differ.

    python plot_break_even.py                    # every dataset in results/
    python plot_break_even.py --datasets fiqa nq

Outputs:
    results/break_even_map_measured.png   decision map, one panel per dataset
    results/break_even_map_flops.png      the same from FLOP estimates
    results/break_even_summary.csv        break-even per dataset and target
    results/<dataset>/<dataset>_cumulative_cost.png
                                          total cost vs. queries at a few targets
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from panel_labels import label_panels

DEFAULT_RESULTS_DIR = Path(__file__).parent / "results"

# Same hues as the other plots: PCA blue, random removal red.
PCA_COLOR = "#1f77b4"
RANDOM_COLOR = "#d62728"
# Light tints of those hues fill the map regions; gray marks unreachable targets.
REGION_COLORS = ["#c6dbef", "#f6c5c5", "#e0e0e0"]
PCA_CHEAPER, RANDOM_CHEAPER, PCA_UNREACHABLE = 0, 1, 2

# Queries on the map's vertical axis: 1 to 10^12.
QUERY_EXPONENTS = (0, 12)


def number(value: str) -> float:
    return float(value) if value not in ("", None) else 0.0


def load_dataset(results_dir: Path, name: str) -> dict | None:
    """Rows and corpus size for one dataset, or None if it has no cost results."""
    path = results_dir / name / f"{name}_all_results.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or rows[0].get("index_build_s", "") == "":
        return None  # run with --skip-timing: no costs to compare
    metadata_path = results_dir / name / f"{name}_run_metadata.json"
    if metadata_path.is_file():
        n_docs = int(json.loads(metadata_path.read_text(encoding="utf-8"))["corpus_documents"])
    else:
        n_docs = int(number(rows[0]["doc_vectors_bytes"]) / number(rows[0]["bytes_per_doc"]))
    topk_times = [number(row["search_topk_s_per_query"]) for row in rows
                  if row.get("search_topk_s_per_query", "") != ""]
    return {"name": name, "rows": rows, "n_docs": n_docs, "topk_s": min(topk_times)}


def costs(row: dict, kind: str, dataset: dict) -> tuple[float, float]:
    """(one-time, per-query) cost of a run: seconds if kind is "measured", else FLOPs."""
    n_docs = dataset["n_docs"]
    if kind == "measured":
        per_query = (number(row["reduce_query_s_per_query"]) + number(row["search_score_s_per_query"])
                     + dataset["topk_s"])
        return number(row["index_build_s"]), per_query
    per_vector = number(row["reduce_flops_per_vector"])
    one_time = number(row["fit_flops_estimate"]) + n_docs * per_vector
    return one_time, per_vector + number(row["search_flops_per_query"])


def choose(dataset: dict, run: str, target: float) -> dict | None:
    """The smallest-n run of a method reaching `target` percent, or None."""
    rows = dataset["rows"]
    original = next(row for row in rows if row["run"] == "original")
    reaching = [
        row for row in rows
        if row["run"] == run and number(row["relative_performance_percent"]) >= target
    ]
    if not reaching:
        if run == "random" and target <= 100.0:
            # Keeping every dimension is the original embeddings, which score
            # 100% by definition; the random run at full size can miss that by
            # floating-point rounding.
            return {**original, "run": "random"}
        return None
    best = min(reaching, key=lambda row: int(row["components"]))
    if run == "random" and int(best["components"]) == int(original["components"]):
        # Keeping every dimension removes nothing: cost it as the original.
        best = {**original, "run": "random",
                "relative_performance_percent": best["relative_performance_percent"]}
    return best


def break_even(pca: tuple[float, float], rand: tuple[float, float]) -> float:
    """Queries after which PCA's total cost drops below random removal's.

    0 if PCA is never more expensive; infinity if it never catches up.
    """
    extra_one_time = pca[0] - rand[0]
    saving_per_query = rand[1] - pca[1]
    if extra_one_time <= 0 and saving_per_query >= 0:
        return 0.0
    if saving_per_query <= 0:
        return float("inf")
    return extra_one_time / saving_per_query


def compare(dataset: dict, target: float, kind: str) -> dict:
    """Both methods' choices and costs at one target, plus the break-even point."""
    pca, rand = choose(dataset, "pca", target), choose(dataset, "random", target)
    result = {"pca": pca, "random": rand, "break_even": None}
    if pca is not None and rand is not None:
        result["pca_costs"] = costs(pca, kind, dataset)
        result["random_costs"] = costs(rand, kind, dataset)
        result["break_even"] = break_even(result["pca_costs"], result["random_costs"])
    return result


def format_queries(value: float) -> str:
    if value == float("inf"):
        return "never"
    if value < 1:
        return "0 (PCA cheaper from the start)"
    if value < 1e6:
        return f"{value:,.0f} queries"
    return f"{value:.1e} queries"


def write_map(path: Path, datasets: list[dict], kind: str, min_target: float) -> None:
    """Decision map: for each accuracy target and query count, which method is cheaper."""
    targets = np.arange(min_target, 100.0 + 1e-9, 0.25)
    query_exponents = np.linspace(*QUERY_EXPONENTS, 241)
    columns = 4
    rows_needed = int(np.ceil(len(datasets) / columns))
    fig, axes = plt.subplots(rows_needed, columns, figsize=(4.2 * columns, 3.3 * rows_needed),
                             sharex=True, sharey=True, squeeze=False)
    cmap = ListedColormap(REGION_COLORS)
    for ax, dataset in zip(axes.flat, datasets):
        grid = np.empty((len(query_exponents), len(targets)))
        boundary = np.full(len(targets), np.nan)
        for column, target in enumerate(targets):
            comparison = compare(dataset, target, kind)
            if comparison["pca"] is None:
                grid[:, column] = PCA_UNREACHABLE
                continue
            point = comparison["break_even"]
            # PCA is cheaper for every query count above the break-even point.
            grid[:, column] = np.where(10.0 ** query_exponents > point, PCA_CHEAPER, RANDOM_CHEAPER)
            if 0 < point < float("inf"):
                boundary[column] = np.log10(max(point, 1.0))
        ax.pcolormesh(targets, query_exponents, grid, cmap=cmap, vmin=0, vmax=2, shading="nearest",
                      rasterized=True)
        ax.plot(targets, boundary, color="black", linewidth=1.5, drawstyle="steps-mid")
        ax.set_title(f"{dataset['name']} ({dataset['n_docs']:,} docs)", fontsize=9)
        ax.set_xlim(min_target, 100)
        ax.set_ylim(*QUERY_EXPONENTS)
        ax.set_yticks(range(QUERY_EXPONENTS[0], QUERY_EXPONENTS[1] + 1, 3),
                      [f"$10^{{{e}}}$" for e in range(QUERY_EXPONENTS[0], QUERY_EXPONENTS[1] + 1, 3)])
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(datasets):]:
        ax.axis("off")
    label_panels(list(axes.flat)[:len(datasets)])
    for ax in axes[:, 0]:
        ax.set_ylabel("Total queries answered", fontsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel("Accuracy target (relative nDCG@10, %)", fontsize=9)
    legend = [
        Patch(facecolor=REGION_COLORS[PCA_CHEAPER], edgecolor=PCA_COLOR, label="PCA has the lower total cost"),
        Patch(facecolor=REGION_COLORS[RANDOM_CHEAPER], edgecolor=RANDOM_COLOR,
              label="Random removal has the lower total cost"),
        Patch(facecolor=REGION_COLORS[PCA_UNREACHABLE], edgecolor="gray",
              label="PCA never reaches this accuracy"),
        plt.Line2D([], [], color="black", linewidth=1.5, label="Break-even point"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    source = "measured times" if kind == "measured" else "FLOP estimates"
    fig.suptitle(f"When is PCA cheaper than random dimension removal? (from {source})", y=1.03)
    note = ("Each method uses the smallest tested n (1024, 512, ..., 1) reaching the target, so the "
            "boundary changes in steps. Total cost = fit + reduce documents + queries x (reduce query + search).")
    if kind == "measured":
        note += ("\nTop-10 selection uses one shared time per dataset (the fastest measured), since that "
                 "step is the same for both methods.")
    else:
        note += "\nFLOPs count arithmetic only; copying the kept columns for random removal counts as 0."
    fig.text(0.5, -0.01, note, ha="center", fontsize=8, color="dimgray")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_cumulative(path: Path, dataset: dict, targets: list[float]) -> None:
    """PCA's total cost as a fraction of random removal's, against number of queries.

    One panel per target; top row from measured times, bottom row from FLOPs.
    The curve starts high (PCA's fit), crosses 1 at the break-even point, and
    levels off at the ratio of the two per-query costs.
    """
    queries = np.logspace(*QUERY_EXPONENTS, 400)
    kinds = [("measured", "measured time"), ("flops", "FLOP estimate")]
    fig, axes = plt.subplots(len(kinds), len(targets), figsize=(4.6 * len(targets), 7.6),
                             squeeze=False, sharex=True)
    for row_index, (kind, source) in enumerate(kinds):
        for ax, target in zip(axes[row_index], targets):
            comparison = compare(dataset, target, kind)
            if comparison["pca"] is None or comparison["random"] is None:
                missing = "PCA" if comparison["pca"] is None else "Random removal"
                ax.set_title(f"Target {target:g}%", fontsize=10)
                ax.text(0.5, 0.5, f"{missing} never reaches {target:g}%", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="dimgray")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("lightgray")
                continue
            pca_one, pca_each = comparison["pca_costs"]
            rand_one, rand_each = comparison["random_costs"]
            ratio = (pca_one + queries * pca_each) / (rand_one + queries * rand_each)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.25)
            low, high = min(ratio.min(), 0.5), max(ratio.max(), 2.0)
            ax.set_ylim(low / 1.3, high * 1.3)
            # Below 1, PCA has the lower total cost.
            ax.axhspan(low / 1.3, 1.0, color=REGION_COLORS[PCA_CHEAPER], alpha=0.6, zorder=0)
            ax.axhspan(1.0, high * 1.3, color=REGION_COLORS[RANDOM_CHEAPER], alpha=0.6, zorder=0)
            ax.axhline(1.0, color="black", linewidth=0.8)
            ax.plot(queries, ratio, color=PCA_COLOR, linewidth=2)
            point = comparison["break_even"]
            if 1 <= point <= queries[-1]:
                ax.plot([point], [1.0], marker="o", markersize=8, color="black",
                        markeredgecolor="white", markeredgewidth=2, zorder=3)
            ax.set_title(f"Target {target:g}%: PCA n = {comparison['pca']['components']} "
                         f"vs. random n = {comparison['random']['components']}", fontsize=9)
            ax.text(0.97, 0.95, f"Break-even: {format_queries(point)}\n"
                                f"Eventually {pca_each / rand_each:.2f}x random's cost",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        axes[row_index, 0].set_ylabel(f"PCA total cost / random total cost\n({source})", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Queries answered")
    label_panels(axes.flat)
    handles = [
        Patch(facecolor=REGION_COLORS[PCA_CHEAPER], label="Below 1: PCA has the lower total cost"),
        Patch(facecolor=REGION_COLORS[RANDOM_CHEAPER], label="Above 1: random removal has the lower total cost"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.97))
    fig.suptitle(f"{dataset['name']}: total cost of PCA relative to random removal at equal accuracy", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(path: Path, datasets: list[dict], targets: list[float]) -> None:
    fields = ["dataset", "documents", "target_relative_percent", "pca_components", "random_components",
              "pca_one_time_s", "pca_per_query_s", "random_one_time_s", "random_per_query_s",
              "break_even_queries_measured", "break_even_queries_flops"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset in datasets:
            for target in targets:
                measured = compare(dataset, target, "measured")
                flops = compare(dataset, target, "flops")
                row = {"dataset": dataset["name"], "documents": dataset["n_docs"],
                       "target_relative_percent": target}
                if measured["pca"] is not None:
                    row["pca_components"] = measured["pca"]["components"]
                if measured["random"] is not None:
                    row["random_components"] = measured["random"]["components"]
                if measured["break_even"] is not None:
                    row["pca_one_time_s"], row["pca_per_query_s"] = measured["pca_costs"]
                    row["random_one_time_s"], row["random_per_query_s"] = measured["random_costs"]
                    for key, comparison in (("break_even_queries_measured", measured),
                                            ("break_even_queries_flops", flops)):
                        value = comparison["break_even"]
                        row[key] = "never" if value == float("inf") else value
                writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--datasets", nargs="+", default=None, help="Default: every dataset with cost results")
    parser.add_argument("--targets", type=float, nargs="+", default=[99.0, 95.0, 90.0],
                        help="Targets for the cumulative-cost plots (default: 99 95 90)")
    parser.add_argument("--min-target", type=float, default=50.0,
                        help="Lowest accuracy target on the decision maps (default: 50)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = args.datasets or sorted(p.name for p in args.results_dir.iterdir() if p.is_dir())
    datasets = []
    for name in names:
        dataset = load_dataset(args.results_dir, name)
        if dataset is None:
            print(f"Skipping {name}: no {name}_all_results.csv with cost results")
            continue
        datasets.append(dataset)
    if not datasets:
        raise SystemExit("No datasets with cost results found")
    datasets.sort(key=lambda dataset: dataset["n_docs"])  # smallest corpus first

    for kind in ("measured", "flops"):
        path = args.results_dir / f"break_even_map_{kind}.png"
        write_map(path, datasets, kind, args.min_target)
        print(f"Saved {path}")
    summary_targets = sorted({*range(int(np.ceil(args.min_target)), 100), *args.targets}, reverse=True)
    summary_path = args.results_dir / "break_even_summary.csv"
    write_summary(summary_path, datasets, [float(t) for t in summary_targets])
    print(f"Saved {summary_path}")
    for dataset in datasets:
        path = args.results_dir / dataset["name"] / f"{dataset['name']}_cumulative_cost.png"
        write_cumulative(path, dataset, args.targets)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
