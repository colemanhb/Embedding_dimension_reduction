#!/usr/bin/env python3
"""Separate the effect of centering from the effect of removing dimensions.

Standard PCA does two things: it subtracts the mean document vector
(centering) and then keeps the top n directions of variance. Centering alone
changes cosine similarities, so PCA can score above or below the original
embeddings even when all 1024 components are kept.

This script compares, for each n:

  centered PCA    -- standard PCA (the same projection run_nfcorpus_pca.py
                     uses): subtract the document mean, keep the top n
                     eigenvectors of the document covariance matrix.
  uncentered PCA  -- no mean subtraction: keep the top n eigenvectors of the
                     documents' second-moment matrix X^T X / N (equivalent to a
                     truncated SVD of the raw document matrix). With all
                     components kept it is a pure rotation, so it scores exactly
                     the same as the original embeddings.

The gap between the two at each n is the effect of centering; the gap between
uncentered PCA and 100% is the effect of removing dimensions alone.

Both are fit on document embeddings only, as in the main script. Accuracy only:
the per-query cost of the two is the same except for one vector subtraction.

It needs the cached embeddings that run_nfcorpus_pca.py (or the cluster embed
job) already made; it does not run the embedding model.

    python run_centering.py --dataset-dir nfcorpus

Outputs in results/<dataset>/:
    <dataset>_centering.csv   nDCG@10 per method and n, plus the centering effect
    <dataset>_centering.png   relative nDCG@10 by n, and the centering effect by n
    <dataset>_centering.json  how far the document and query means sit from the
                              origin, and the angle between them
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from panel_labels import label_panels
from run_nfcorpus_pca import (
    COMPONENT_COUNTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_RESULTS_DIR,
    QUERIES_FROM_CORPUS,
    embedding_cache_path,
    evaluate,
    load_beir,
    load_or_embed,
    self_match_indices,
)

# Rows of the document matrix processed at a time when summing X^T X, so the
# float64 copy used for accurate sums stays small (about 4 GB per chunk).
GRAM_CHUNK = 500_000


def document_moments(docs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean vector, X^T X), summed in float64 chunk by chunk."""
    dim = docs.shape[1]
    gram = np.zeros((dim, dim), dtype=np.float64)
    total = np.zeros(dim, dtype=np.float64)
    for start in range(0, docs.shape[0], GRAM_CHUNK):
        chunk = docs[start:start + GRAM_CHUNK].astype(np.float64)
        gram += chunk.T @ chunk
        total += chunk.sum(axis=0)
    return total / docs.shape[0], gram


def top_eigenvectors(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors of a symmetric matrix, largest first."""
    values, vectors = np.linalg.eigh(matrix)  # eigh returns ascending order
    order = np.argsort(values)[::-1]
    return np.clip(values[order], 0, None), vectors[:, order]


def sweep(
    method: str,
    docs: np.ndarray,
    queries: np.ndarray,
    basis: np.ndarray,
    shift: np.ndarray | None,
    eigenvalues: np.ndarray,
    counts: list[int],
    score_args: dict,
    original_score: float,
) -> list[dict[str, object]]:
    """Project onto `basis` (after subtracting `shift`, if any) and score each n.

    Projecting once with all components and keeping the first n columns is the
    same as projecting with n components, because the eigenvectors are sorted.
    """
    basis32 = basis.astype(np.float32)
    projected_docs = docs @ basis32
    projected_queries = queries @ basis32
    if shift is not None:
        # (x - mean) @ V == x @ V - mean @ V, without a centered copy of x.
        offset = (shift @ basis).astype(np.float32)
        projected_docs -= offset
        projected_queries -= offset
    kept_share = np.cumsum(eigenvalues) / eigenvalues.sum()
    rows = []
    for count in counts:
        score = evaluate(projected_docs[:, :count], projected_queries[:, :count], **score_args)
        rows.append({
            "run": method,
            "components": count,
            "nDCG@10": score,
            "relative_performance_percent": 100.0 * score / original_score,
            # Centered: share of variance kept. Uncentered: share of the total
            # squared length (second moment) kept.
            "share_kept": float(kept_share[count - 1]),
        })
        print(f"{method:15s} {count:4d}: nDCG@10={score:.6f} ({rows[-1]['relative_performance_percent']:.1f}%)")
    return rows


def write_plot(path: Path, rows: list[dict[str, object]], random_rows: list[dict[str, str]], label: str) -> None:
    """Left: relative nDCG@10 by n for each method. Right: the centering effect."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    series = [
        ("pca_centered", "Centered PCA (standard)", "tab:blue", "-"),
        ("pca_uncentered", "Uncentered PCA (rotation only)", "tab:green", "-"),
    ]
    for run, name, color, style in series:
        points = [row for row in rows if row["run"] == run]
        left.plot([r["components"] for r in points], [r["relative_performance_percent"] for r in points],
                  marker="o", color=color, linestyle=style, label=name)
    if random_rows:
        # Random removal from the main script's results, for reference.
        left.plot([int(r["components"]) for r in random_rows],
                  [float(r["relative_performance_percent"]) for r in random_rows],
                  marker=".", color="tab:red", alpha=0.5, linestyle="--", label="Random n dimensions (main results)")
    left.axhline(100.0, color="black", linestyle="--", linewidth=0.8)
    left.set_xlabel("Retained dimensions n")
    left.set_ylabel("Relative nDCG@10 (%)")
    left.set_title("Centered vs. uncentered PCA")

    # Largest n first, matching the main PCA vs. random figure.
    effect = sorted((row for row in rows if row["run"] == "centering_effect"),
                    key=lambda r: int(r["components"]), reverse=True)
    counts = [r["components"] for r in effect]
    values = [r["relative_performance_percent"] for r in effect]
    right.bar(range(len(counts)), values,
              color=["tab:blue" if v >= 0 else "tab:orange" for v in values])
    right.axhline(0.0, color="black", linewidth=0.8)
    right.set_xticks(range(len(counts)), [str(c) for c in counts])
    right.set_xlabel("Retained dimensions n")
    right.set_ylabel("Centered minus uncentered (percentage points)")
    right.set_title("Effect of centering\n(above 0: centering helps; below 0: it hurts)")

    for ax in (left, right):
        ax.grid(True, alpha=0.25)
    # Reversed like the main figure: reads left to right as more dimensions removed.
    left.set_xscale("log", base=2)
    left.invert_xaxis()
    left.set_xticks(counts, [str(c) for c in counts])
    left.legend(fontsize=8)
    fig.suptitle(f"{label}: how much of PCA's result comes from centering")
    label_panels([left, right])
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def read_random_rows(output_dir: Path, dataset_name: str) -> list[dict[str, str]]:
    """Random removal rows from the main script's results, if they exist."""
    main_csv = output_dir / f"{dataset_name}_pca_results.csv"
    if not main_csv.is_file():
        return []
    with main_csv.open(encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["run"] == "random"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="BEIR-format dataset folder")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--model", default="intfloat/e5-large-v2", help="Model whose cached embeddings to use")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: results/<dataset>")
    parser.add_argument("--components", type=int, nargs="+", default=COMPONENT_COUNTS)
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw the plot from an existing <dataset>_centering.csv (no embeddings needed)")
    parser.add_argument("--ignore-identical-ids", choices=("auto", "yes", "no"), default="auto",
                        help="Same as in run_nfcorpus_pca.py (auto: only for arguana and quora)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_name = args.dataset_dir.resolve().name.lower()
    output_dir = args.output_dir or DEFAULT_RESULTS_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        rows = []
        with (output_dir / f"{dataset_name}_centering.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["components"] = int(row["components"])
                row["relative_performance_percent"] = float(row["relative_performance_percent"])
                rows.append(row)
        plot_path = output_dir / f"{dataset_name}_centering.png"
        write_plot(plot_path, rows, read_random_rows(output_dir, dataset_name), dataset_name)
        print(f"Saved {plot_path}")
        return

    print(f"Loading {dataset_name} {args.split} split from {args.dataset_dir}")
    docs, queries, qrels = load_beir(args.dataset_dir, args.split)
    doc_ids = list(docs)
    query_ids = list(qrels)

    def no_model():
        raise SystemExit(
            "Embeddings are not cached for this dataset. Run run_nfcorpus_pca.py "
            "(or the cluster embed job) on it first."
        )

    # Same cache file names as run_nfcorpus_pca.py, so its embeddings are reused.
    doc_cache = embedding_cache_path(args.cache_dir, args.model, f"{dataset_name}-docs", doc_ids, docs, "passage: ")
    query_cache = embedding_cache_path(
        args.cache_dir, args.model, f"{dataset_name}-{args.split}-queries", query_ids, queries, "query: "
    )
    doc_embeddings = load_or_embed(doc_cache, no_model, doc_ids, docs, "passage: ", 1, "document")
    query_embeddings = load_or_embed(query_cache, no_model, query_ids, queries, "query: ", 1, "query")
    del docs, queries  # the texts are no longer needed

    dim = doc_embeddings.shape[1]
    counts = sorted({c for c in args.components if 1 <= c <= dim}, reverse=True)
    ignore_identical = args.ignore_identical_ids == "yes" or (
        args.ignore_identical_ids == "auto" and dataset_name in QUERIES_FROM_CORPUS
    )
    score_args = {
        "doc_ids": doc_ids,
        "query_ids": query_ids,
        "qrels": qrels,
        "k": 10,
        "self_indices": self_match_indices(doc_ids, query_ids) if ignore_identical else None,
    }

    original_score = evaluate(doc_embeddings, query_embeddings, **score_args)
    print(f"Original embeddings: nDCG@10={original_score:.6f}")
    rows: list[dict[str, object]] = [{
        "run": "original", "components": dim, "nDCG@10": original_score,
        "relative_performance_percent": 100.0, "share_kept": 1.0,
    }]

    # Both methods are fit on document embeddings only.
    print(f"Computing document moments over {len(doc_ids)} documents")
    mean, gram = document_moments(doc_embeddings)
    n_docs = doc_embeddings.shape[0]
    covariance = (gram - n_docs * np.outer(mean, mean)) / (n_docs - 1)
    second_moment = gram / n_docs

    values, vectors = top_eigenvectors(covariance)
    rows += sweep("pca_centered", doc_embeddings, query_embeddings, vectors, mean, values,
                  counts, score_args, original_score)
    values, vectors = top_eigenvectors(second_moment)
    rows += sweep("pca_uncentered", doc_embeddings, query_embeddings, vectors, None, values,
                  counts, score_args, original_score)

    # The centering effect at each n, in percentage points of relative nDCG@10.
    by_key = {(row["run"], row["components"]): row for row in rows}
    for count in counts:
        centered = by_key[("pca_centered", count)]
        uncentered = by_key[("pca_uncentered", count)]
        rows.append({
            "run": "centering_effect",
            "components": count,
            "nDCG@10": centered["nDCG@10"] - uncentered["nDCG@10"],
            "relative_performance_percent": (
                centered["relative_performance_percent"] - uncentered["relative_performance_percent"]
            ),
            "share_kept": "",
        })

    csv_path = output_dir / f"{dataset_name}_centering.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "components", "nDCG@10",
                                                    "relative_performance_percent", "share_kept"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path}")

    # Random removal from the main script's results, if they exist, as a reference line.
    plot_path = output_dir / f"{dataset_name}_centering.png"
    write_plot(plot_path, rows, read_random_rows(output_dir, dataset_name), dataset_name)
    print(f"Saved {plot_path}")

    # Mean length: how far the documents' average sits from the origin. A long
    # mean means the embeddings share a common direction, which centering removes.
    summary = {
        "dataset": dataset_name,
        "split": args.split,
        "documents": n_docs,
        "queries": len(query_ids),
        "document_mean_length": float(np.linalg.norm(mean)),
        "query_mean_length": float(np.linalg.norm(query_embeddings.mean(axis=0))),
        "cosine_document_mean_vs_query_mean": float(
            mean @ query_embeddings.mean(axis=0)
            / (np.linalg.norm(mean) * np.linalg.norm(query_embeddings.mean(axis=0)))
        ),
    }
    summary_path = output_dir / f"{dataset_name}_centering.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
