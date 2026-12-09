#!/usr/bin/env python3
"""Compare the one-time cost of embedding each corpus with the cost of PCA.

Embedding time is estimated as encode_s_per_doc (E5, timed on a 128-document
sample on the GPU named in <dataset>_encoding_timing.json) x corpus size.
PCA time is the measured fit + projection of every document to 512 components
(index_build_s of the pca/512 run). Reads results only.

    python plot_embedding_vs_pca_time.py

Outputs:
    results/embedding_vs_pca_time.csv
    results/embedding_vs_pca_time.png
"""

from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

import plot_break_even as be

RESULTS = be.DEFAULT_RESULTS_DIR
K = 512
EMBED_COLOR = "#ff7f0e"


def human(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def pct(value: float) -> str:
    return f"{value:.2f}%" if value < 0.1 else f"{value:.1f}%"


def main() -> None:
    table = []
    for path in sorted(RESULTS.iterdir()):
        d = be.load_dataset(RESULTS, path.name)
        timing_path = path / f"{path.name}_encoding_timing.json"
        if d is None or not timing_path.is_file():
            continue
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        pca = next(r for r in d["rows"] if r["run"] == "pca" and int(r["components"]) == K)
        gpu = timing["encoding_device"].split("(")[-1].rstrip(")").replace("NVIDIA ", "").split("-")[0]
        table.append({
            "dataset": path.name,
            "documents": d["n_docs"],
            "gpu": gpu,
            "embed_corpus_s": timing["encode_s_per_doc"] * d["n_docs"],
            "pca_fit_s": be.number(pca["fit_s"]),
            "pca_reduce_docs_s": be.number(pca["reduce_docs_s"]),
            "pca_total_s": be.number(pca["index_build_s"]),
        })
    table.sort(key=lambda e: e["documents"])
    for e in table:
        e["pca_percent_of_embedding"] = 100 * e["pca_total_s"] / e["embed_corpus_s"]

    with (RESULTS / "embedding_vs_pca_time.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    y = np.arange(len(table))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(table) + 1.8))
    embed = [e["embed_corpus_s"] for e in table]
    pca = [e["pca_total_s"] for e in table]
    ax.barh(y - h / 2, embed, h, color=EMBED_COLOR, label="Embed corpus with E5 (GPU, estimated)")
    ax.barh(y + h / 2, pca, h, color=be.PCA_COLOR, label=f"PCA-{K}: fit + project corpus (measured)")
    for yi, e in zip(y, table):
        ax.text(e["embed_corpus_s"] * 1.15, yi - h / 2, human(e["embed_corpus_s"]), va="center", fontsize=7.5)
        ax.text(e["pca_total_s"] * 1.15, yi + h / 2,
                f"{human(e['pca_total_s'])}  ({pct(e['pca_percent_of_embedding'])} of embedding)",
                va="center", fontsize=7.5)
    ax.set_yticks(y, [f"{e['dataset']}\n{e['documents']:,} docs · {e['gpu']}" for e in table], fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.1, max(embed) * 8)
    ticks = [1, 60, 3600, 86400]
    ax.set_xticks(ticks, ["1 s", "1 min", "1 h", "1 day"])
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_xlabel("One-time wall-clock time (log scale)")
    ax.set_title("Embedding the corpus vs. fitting and applying PCA, per benchmark", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "embedding_vs_pca_time.png", dpi=150)

    for e in table:
        print(f"{e['dataset']:18} {e['gpu']:6} embed {human(e['embed_corpus_s']):>9}  "
              f"pca fit {human(e['pca_fit_s']):>8} + reduce {human(e['pca_reduce_docs_s']):>8}  "
              f"= {e['pca_percent_of_embedding']:.2f}%")


if __name__ == "__main__":
    main()
