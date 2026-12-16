#!/usr/bin/env python3
"""Is PCA with all components kept significantly worse than the original embeddings?

Keeping every PCA component is a rotation of the mean-centered embeddings, and
a rotation leaves cosine similarity unchanged. So "PCA-1024" ranks documents
exactly as centering alone does: subtract the document mean from documents and
queries, then rank by cosine. This script scores each query under both the
original and the centered embeddings and tests the per-query differences in
nDCG@10 (centered - original), paired by query:

  paired randomization test  -- the usual significance test in IR: flip the
                                sign of each query's difference at random and
                                see how often the mean moves this far
                                (two-sided)
  paired t-test              -- same question, assuming roughly normal means
  Wilcoxon signed-rank test  -- uses ranks, robust to outliers; queries with
                                no change are dropped (zero_method="wilcox")
  bootstrap 95% CI           -- for the mean difference, resampling queries

Needs the cached embeddings made by run_nfcorpus_pca.py (or the cluster embed
job); it does not run the embedding model.

    python significance_test.py --dataset-dir nfcorpus
    python significance_test.py --summarize        # combine all datasets, Holm-corrected

Outputs:
    results/<dataset>/<dataset>_significance.json        test results
    results/<dataset>/<dataset>_per_query_ndcg.csv       per-query nDCG@10, both runs
    results/significance_summary.csv                     (--summarize) one row per dataset
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from run_nfcorpus_pca import (
    DEFAULT_CACHE_DIR,
    DEFAULT_RESULTS_DIR,
    QUERIES_FROM_CORPUS,
    QUERY_BATCH,
    embedding_cache_path,
    l2_normalize,
    load_beir,
    load_or_embed,
    ndcg_at_k,
    self_match_indices,
)

DEFAULT_MODEL = "intfloat/e5-large-v2"
ALPHA = 0.05
# Rows of the document matrix summed at a time in float64 for the mean.
MEAN_CHUNK = 500_000


def per_query_ndcg(docs: np.ndarray, queries: np.ndarray, doc_ids: list[str], query_ids: list[str],
                   qrels: dict[str, dict[str, int]], self_indices: np.ndarray | None, k: int = 10) -> np.ndarray:
    """nDCG@k of every query, ranking by cosine (same procedure as run_nfcorpus_pca.evaluate)."""
    doc_vectors = l2_normalize(docs)
    query_vectors = l2_normalize(queries)
    doc_id_array = np.asarray(doc_ids, dtype=object)
    top_count = min(k, len(doc_ids))
    result = np.empty(len(query_ids))
    for start in range(0, len(query_ids), QUERY_BATCH):
        stop = min(start + QUERY_BATCH, len(query_ids))
        scores = query_vectors[start:stop] @ doc_vectors.T
        if self_indices is not None:
            rows = np.nonzero(self_indices[start:stop] >= 0)[0]
            scores[rows, self_indices[start:stop][rows]] = -np.inf
        for row in range(stop - start):
            top = np.argpartition(scores[row], -top_count)[-top_count:]
            top = top[np.argsort(scores[row, top])[::-1]]
            result[start + row] = ndcg_at_k(doc_id_array[top].tolist(), qrels[query_ids[start + row]], k=k)
    return result


def document_mean(docs: np.ndarray) -> np.ndarray:
    total = np.zeros(docs.shape[1], dtype=np.float64)
    for start in range(0, docs.shape[0], MEAN_CHUNK):
        total += docs[start:start + MEAN_CHUNK].astype(np.float64).sum(axis=0)
    return (total / docs.shape[0]).astype(docs.dtype)


def randomization_test(diff: np.ndarray, permutations: int, rng: np.random.Generator) -> float:
    """Two-sided paired sign-flip randomization test on the mean difference."""
    observed = abs(diff.mean())
    extreme = 0
    batch = max(1, 2_000_000 // max(len(diff), 1))
    done = 0
    while done < permutations:
        size = min(batch, permutations - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(diff)))
        extreme += int(np.sum(np.abs(signs @ diff) / len(diff) >= observed - 1e-15))
        done += size
    # Count the observed assignment itself, so p is never exactly 0.
    return (extreme + 1) / (permutations + 1)


def bootstrap_ci(diff: np.ndarray, resamples: int, rng: np.random.Generator) -> tuple[float, float]:
    means = np.empty(resamples)
    batch = max(1, 2_000_000 // max(len(diff), 1))
    for start in range(0, resamples, batch):
        stop = min(start + batch, resamples)
        idx = rng.integers(0, len(diff), size=(stop - start, len(diff)))
        means[start:stop] = diff[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def test_dataset(args: argparse.Namespace) -> None:
    name = args.dataset_dir.resolve().name.lower()
    output_dir = DEFAULT_RESULTS_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {name} {args.split} split from {args.dataset_dir}")
    docs, queries, qrels = load_beir(args.dataset_dir, args.split)
    doc_ids, query_ids = list(docs), list(qrels)

    def no_model():
        raise SystemExit("Embeddings are not cached for this dataset. Run run_nfcorpus_pca.py "
                         "(or the cluster embed job) on it first.")

    doc_cache = embedding_cache_path(args.cache_dir, args.model, f"{name}-docs", doc_ids, docs, "passage: ")
    query_cache = embedding_cache_path(args.cache_dir, args.model, f"{name}-{args.split}-queries",
                                       query_ids, queries, "query: ")
    doc_emb = load_or_embed(doc_cache, no_model, doc_ids, docs, "passage: ", 1, "document")
    query_emb = load_or_embed(query_cache, no_model, query_ids, queries, "query: ", 1, "query")
    del docs, queries

    ignore_identical = args.ignore_identical_ids == "yes" or (
        args.ignore_identical_ids == "auto" and name in QUERIES_FROM_CORPUS)
    self_indices = self_match_indices(doc_ids, query_ids) if ignore_identical else None

    original = per_query_ndcg(doc_emb, query_emb, doc_ids, query_ids, qrels, self_indices)
    mean = document_mean(doc_emb)
    doc_emb -= mean  # in place, to avoid a second copy of a large corpus
    query_emb = query_emb - mean
    centered = per_query_ndcg(doc_emb, query_emb, doc_ids, query_ids, qrels, self_indices)

    diff = centered - original
    rng = np.random.default_rng(args.seed)
    changed = int(np.count_nonzero(diff))
    wilcoxon_p = float(stats.wilcoxon(diff).pvalue) if changed else 1.0
    low, high = bootstrap_ci(diff, args.bootstrap, rng)
    result = {
        "dataset": name,
        "split": args.split,
        "queries": len(diff),
        "queries_changed": changed,
        "queries_better": int(np.sum(diff > 0)),
        "queries_worse": int(np.sum(diff < 0)),
        "ndcg_original": float(original.mean()),
        "ndcg_pca_1024": float(centered.mean()),
        "relative_percent": 100 * float(centered.mean() / original.mean()) if original.mean() else None,
        "mean_difference": float(diff.mean()),
        "bootstrap_ci95_low": low,
        "bootstrap_ci95_high": high,
        "p_randomization": randomization_test(diff, args.permutations, rng),
        "p_ttest": float(stats.ttest_rel(centered, original).pvalue) if changed else 1.0,
        "p_wilcoxon": wilcoxon_p,
        "permutations": args.permutations,
        "bootstrap_resamples": args.bootstrap,
        "seed": args.seed,
    }
    json_path = output_dir / f"{name}_significance.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    csv_path = output_dir / f"{name}_per_query_ndcg.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "ndcg_original", "ndcg_pca_1024", "difference"])
        writer.writerows(zip(query_ids, original, centered, diff))
    for key, value in result.items():
        print(f"  {key:22} {value}")
    print(f"Saved {json_path}\nSaved {csv_path}")


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def summarize() -> None:
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(DEFAULT_RESULTS_DIR.glob("*/*_significance.json"))]
    if not results:
        raise SystemExit("No <dataset>_significance.json files found; run the per-dataset test first.")
    results.sort(key=lambda r: r["relative_percent"] or 0)
    adjusted = holm([r["p_randomization"] for r in results])
    path = DEFAULT_RESULTS_DIR / "significance_summary.csv"
    fields = ["dataset", "queries", "relative_percent", "mean_difference", "bootstrap_ci95_low",
              "bootstrap_ci95_high", "queries_better", "queries_worse", "p_randomization",
              "p_randomization_holm", "p_ttest", "p_wilcoxon", "significant_holm_0.05"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r, p_holm in zip(results, adjusted):
            writer.writerow({**{f: r.get(f) for f in fields}, "p_randomization_holm": p_holm,
                             "significant_holm_0.05": p_holm < ALPHA})
    print(f"{'dataset':18}{'queries':>8}{'rel %':>8}{'diff':>9}  {'95% CI':>18}{'p (rand)':>10}{'p Holm':>9}")
    for r, p_holm in zip(results, adjusted):
        print(f"{r['dataset']:18}{r['queries']:>8}{r['relative_percent']:8.1f}{r['mean_difference']:+9.4f}  "
              f"[{r['bootstrap_ci95_low']:+.4f}, {r['bootstrap_ci95_high']:+.4f}]"
              f"{r['p_randomization']:10.4g}{p_holm:9.4g}")
    print(f"Saved {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, help="BEIR dataset folder, e.g. nfcorpus")
    parser.add_argument("--summarize", action="store_true",
                        help="Combine existing <dataset>_significance.json files instead of testing")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--ignore-identical-ids", choices=["auto", "yes", "no"], default="auto")
    parser.add_argument("--permutations", type=int, default=100_000)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.summarize and args.dataset_dir is None:
        parser.error("give --dataset-dir, or --summarize")
    return args


def main() -> None:
    args = parse_args()
    if args.summarize:
        summarize()
    else:
        test_dataset(args)


if __name__ == "__main__":
    main()
