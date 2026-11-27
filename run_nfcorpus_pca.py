#!/usr/bin/env python3
"""Evaluate E5 retrieval on NFCorpus with document-fitted PCA projections and
random dimension removal.

PCA is fit exclusively on NFCorpus document embeddings. The fitted transform is
then applied to both documents and queries; query vectors are never used to fit
the PCA model.
"""

# ---------------------------------------------------------------------------
# Overview of the pipeline
# ---------------------------------------------------------------------------
# 1. Load NFCorpus (documents, queries, relevance judgments) straight from the
#    original .tar.gz archive.
# 2. Embed every document and query with an E5 model (default: e5-large-v2),
#    reusing cached embeddings from disk when they exist.
# 3. Score retrieval with the full embeddings. This is the baseline that all
#    "relative performance" percentages are measured against.
# 4. Fit PCA on the document embeddings only, project documents and queries,
#    and score retrieval when keeping the first n principal components.
# 5. As a control, keep n randomly chosen original embedding dimensions instead,
#    repeat with several random subsets, and score each one.
# 6. Write a CSV of results, a comparison plot, and a JSON metadata file.
#
# Retrieval quality is measured with nDCG@10: for each query, rank all
# documents by cosine similarity, look at the top 10, and reward relevant
# documents more the higher they appear. The score is averaged over queries.

# Makes type hints like `dict[str, str]` and `Path | None` work as plain
# annotations on older Python 3 versions.
from __future__ import annotations

import argparse  # command-line options
import csv  # writing the results table
import hashlib  # hashing inputs to name embedding cache files
import json  # writing run metadata
import math  # log2 for the nDCG discount
import tarfile  # reading NFCorpus without extracting it
from pathlib import Path
from typing import Callable, TextIO

import matplotlib.pyplot as plt  # plotting results
import numpy as np  # all vector math
from sentence_transformers import SentenceTransformer  # the E5 embedding model
from sklearn.decomposition import PCA  # principal component analysis


# ---------------------------------------------------------------------------
# Default locations and settings
# ---------------------------------------------------------------------------
# All defaults are relative to this script's folder, so the script works no
# matter which directory it is launched from.
DEFAULT_ARCHIVE = Path(__file__).parent / "NF_Corpus" / "nfcorpus.tar.gz"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "results" / "nfcorpus"
DEFAULT_CACHE_DIR = Path(__file__).parent / "embedding_cache"

# Numbers of dimensions to keep, for both PCA and random removal. Halving each
# time (powers of two) gives an even spread on the log-scale plot. 1024 is the
# full size of E5-large embeddings.
COMPONENT_COUNTS = [1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]


# ---------------------------------------------------------------------------
# Loading NFCorpus
# ---------------------------------------------------------------------------
def open_member(archive: tarfile.TarFile, name: str) -> TextIO:
    """Open a text file inside a tar archive without extracting it to disk."""
    # extractfile() returns None for directories and other non-file entries,
    # so treat that the same as a missing file.
    member = archive.extractfile(name)
    if member is None:
        raise FileNotFoundError(f"Archive is missing required member: {name}")
    # TarExtFile is binary; wrap it so UTF-8 rows can be read as text.
    import io

    return io.TextIOWrapper(member, encoding="utf-8")


def read_id_text_rows(archive: tarfile.TarFile, name: str) -> dict[str, str]:
    """Read a tab-separated "ID<TAB>text" file into a dict of ID -> text.

    NFCorpus stores both documents (*.docs) and queries (*.queries) in this
    format. Only the first tab splits the line, so any tabs inside the text
    itself are kept.
    """
    rows: dict[str, str] = {}
    with open_member(archive, name) as stream:
        # Line numbers start at 1 so error messages match what an editor shows.
        for line_number, line in enumerate(stream, start=1):
            line = line.rstrip("\r\n")  # drop the line ending (Unix or Windows)
            if not line:
                continue  # skip blank lines
            fields = line.split("\t", maxsplit=1)
            if len(fields) != 2:
                raise ValueError(f"Expected ID and text in {name}:{line_number}")
            item_id, text = fields
            rows[item_id] = text
    return rows


def load_nfcorpus(archive_path: Path, split: str) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Load the full deduplicated corpus and one query/qrels split.

    Returns three things:
      docs    -- document ID -> document text, for the whole corpus
      queries -- query ID -> query text, only queries that have judgments
      qrels   -- query ID -> {document ID -> relevance grade}, positive grades only
    """
    prefix = "nfcorpus"  # folder name inside the archive
    docs: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}

    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = set(archive.getnames())

        # The retrieval corpus is the union of the train, dev, and test document
        # files, so every query is searched against the same full collection.
        for doc_split in ("train", "dev", "test"):
            member_name = f"{prefix}/{doc_split}.docs"
            if member_name not in members:
                raise FileNotFoundError(f"Archive is missing required member: {member_name}")
            # IDs may occur in more than one split. Keep one copy per document.
            # setdefault() only inserts if the ID is not already present.
            for doc_id, text in read_id_text_rows(archive, member_name).items():
                docs.setdefault(doc_id, text)

        # Queries for the chosen split. "all" is the NFCorpus query variant that
        # uses all available query text fields.
        query_name = f"{prefix}/{split}.all.queries"
        queries = read_id_text_rows(archive, query_name)

        # Relevance judgments ("qrels") in standard TREC format, one per line:
        #   query_id <TAB> iteration <TAB> doc_id <TAB> relevance_grade
        # The "2-1-0" file uses graded relevance levels 2, 1, and 0, where a
        # higher grade means a more directly relevant document and 0 means
        # not relevant.
        qrel_name = f"{prefix}/{split}.2-1-0.qrel"
        with open_member(archive, qrel_name) as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != 4:
                    raise ValueError(f"Expected TREC qrel row in {qrel_name}:{line_number}")
                query_id, _iteration, doc_id, relevance = fields  # iteration is unused
                grade = int(relevance)
                # Grade 0 contributes nothing to nDCG, so only store positive
                # grades. If a (query, document) pair appears more than once,
                # keep the highest grade.
                if grade > 0:
                    qrels.setdefault(query_id, {})[doc_id] = max(
                        grade, qrels.get(query_id, {}).get(doc_id, 0)
                    )

    # Evaluate only queries that have judgments, as required by the benchmark.
    # First make sure every judged query actually has text...
    missing_queries = sorted(set(qrels) - set(queries))
    if missing_queries:
        raise ValueError(f"{len(missing_queries)} qrel query IDs are absent from {split}.all.queries")
    # ...then drop queries with no positive judgments (nDCG is undefined for them).
    queries = {query_id: queries[query_id] for query_id in qrels}

    # Every judged document must exist in the corpus; otherwise a relevant
    # document could never be retrieved and scores would be silently too low.
    judged_missing_docs = {
        doc_id for judgments in qrels.values() for doc_id in judgments if doc_id not in docs
    }
    if judged_missing_docs:
        raise ValueError(f"{len(judged_missing_docs)} judged documents are absent from the corpus")

    return docs, queries, qrels


# ---------------------------------------------------------------------------
# Embedding and caching
# ---------------------------------------------------------------------------
def embed_texts(
    model: SentenceTransformer,
    ids: list[str],
    texts: dict[str, str],
    prefix: str,
    batch_size: int,
) -> np.ndarray:
    """Embed texts in the order given by `ids`; returns an (n_items, dim) array.

    E5 models are trained with a role prefix on every input: "query: " for
    queries and "passage: " for documents. Leaving it off noticeably hurts
    retrieval quality, so it is added here.
    """
    prefixed_texts = [prefix + texts[item_id] for item_id in ids]
    embeddings = model.encode(
        prefixed_texts,
        batch_size=batch_size,  # texts encoded at once; larger is faster but uses more memory
        show_progress_bar=True,  # the "Batches: ..." progress bar
        convert_to_numpy=True,
        normalize_embeddings=True,  # scale each vector to length 1, as E5 recommends
    )
    # float32 halves memory compared with float64 and is plenty precise here.
    return np.asarray(embeddings, dtype=np.float32)


def embedding_cache_path(
    cache_dir: Path,
    model_name: str,
    kind: str,
    ids: list[str],
    texts: dict[str, str],
    prefix: str,
) -> Path:
    """Name a cache file by model, kind, and a hash of the exact inputs.

    The hash covers the model name, prefix, item order, IDs, and texts, so any
    change to the data or model produces a different file instead of a stale hit.
    """
    digest = hashlib.sha256()
    # "\0" (a null byte) separates fields so that, for example, ID "ab" + text
    # "c" can never hash the same as ID "a" + text "bc".
    digest.update(f"{model_name}\0{prefix}\0".encode("utf-8"))
    for item_id in ids:
        digest.update(f"{item_id}\0{texts[item_id]}\n".encode("utf-8"))
    # Model names like "intfloat/e5-large-v2" contain "/", which is not allowed
    # in a file name.
    safe_model = model_name.replace("/", "__")
    # The first 16 hex characters of the hash are enough to avoid collisions.
    # Example name: intfloat__e5-large-v2__nfcorpus-docs__c2d78fde9d0e8b46.npy
    return cache_dir / f"{safe_model}__{kind}__{digest.hexdigest()[:16]}.npy"


def load_or_embed(
    cache_path: Path | None,
    get_model: Callable[[], SentenceTransformer],
    ids: list[str],
    texts: dict[str, str],
    prefix: str,
    batch_size: int,
    label: str,
) -> np.ndarray:
    """Return embeddings from the cache if available; otherwise compute and cache them.

    `cache_path` is None when caching is turned off (--no-cache).
    `get_model` is a function rather than a model so the slow model load only
    happens if something actually needs to be embedded.
    `label` ("document" or "query") is only used in progress messages.
    """
    if cache_path is not None and cache_path.is_file():
        embeddings = np.load(cache_path)
        # Sanity check: one row per item. The file name already encodes the
        # inputs, so a mismatch would mean the file is corrupt.
        if embeddings.shape[0] == len(ids):
            print(f"Loaded cached {label} embeddings: {cache_path}")
            return embeddings
        print(f"Ignoring cached {label} embeddings with unexpected shape: {cache_path}")

    print(f"Embedding {len(ids)} {label} texts")
    embeddings = embed_texts(get_model(), ids, texts, prefix, batch_size)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file first so an interrupted run never leaves a
        # truncated cache file behind.
        temp_path = cache_path.with_suffix(".tmp.npy")
        np.save(temp_path, embeddings)
        # Renaming is atomic: the cache file either appears complete or not at all.
        temp_path.replace(cache_path)
        print(f"Cached {label} embeddings: {cache_path}")
    return embeddings


# ---------------------------------------------------------------------------
# Retrieval evaluation
# ---------------------------------------------------------------------------
def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so a dot product equals cosine similarity.

    This is needed even though the model already normalizes its output: PCA
    projection and dropping dimensions both change vector lengths.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # np.maximum(..., eps) avoids dividing by zero if a vector is all zeros.
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


def ndcg_at_k(
    ranked_doc_ids: list[str],
    query_qrels: dict[str, int],
    k: int = 10,
) -> float:
    """Compute trec_eval/BEIR-style nDCG@k with linear relevance gains.

    DCG  = sum over the top-k ranks of  grade / log2(rank + 1)   (rank starts at 1)
    IDCG = the DCG of the best possible ranking (most relevant documents first)
    nDCG = DCG / IDCG, from 0 (nothing relevant retrieved) to 1 (perfect ranking).
    """
    # Relevance grade of each retrieved document; unjudged documents count as 0.
    gains = [float(query_qrels.get(doc_id, 0)) for doc_id in ranked_doc_ids[:k]]
    # enumerate() counts from 0, so "rank + 2" is log2(position + 1) with
    # positions starting at 1. Position 1 is divided by log2(2) = 1 (no discount).
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    # Ideal ranking: all judged grades sorted from highest to lowest.
    ideal_gains = sorted((float(gain) for gain in query_qrels.values()), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    doc_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> float:
    """Exhaustively rank the small NFCorpus collection by cosine similarity.

    Returns nDCG@k averaged over all queries. Row i of `document_embeddings`
    must belong to doc_ids[i], and likewise for queries.
    """
    doc_vectors = l2_normalize(document_embeddings)
    query_vectors = l2_normalize(query_embeddings)
    # One matrix multiply gives every query-document cosine similarity at once:
    # scores[q, d] is the similarity of query q and document d. NFCorpus is small
    # enough (about 323 x 3,633) that this fits easily in memory.
    scores = query_vectors @ doc_vectors.T
    # An object array lets us look up many IDs at once with an index array.
    doc_id_array = np.asarray(doc_ids, dtype=object)

    query_scores: list[float] = []
    for row, query_id in enumerate(query_ids):
        top_count = min(k, len(doc_ids))
        # argpartition finds the indices of the top_count highest scores without
        # fully sorting all ~3,600 scores (faster), but in no particular order...
        top_indices = np.argpartition(scores[row], -top_count)[-top_count:]
        # ...so sort just those few by score, highest first.
        top_indices = top_indices[np.argsort(scores[row, top_indices])[::-1]]
        ranked_ids = doc_id_array[top_indices].tolist()
        query_scores.append(ndcg_at_k(ranked_ids, qrels[query_id], k=k))
    # Mean over queries, the standard way nDCG@10 is reported.
    return float(np.mean(query_scores))


# ---------------------------------------------------------------------------
# Writing outputs
# ---------------------------------------------------------------------------
def write_results(path: Path, results: list[dict[str, object]]) -> None:
    """Write one CSV row per run (original, each PCA count, each random count).

    Columns:
      run                            -- "original", "pca", or "random"
      components                     -- number of dimensions kept (n)
      repeats                        -- random subsets averaged (1 for original/PCA)
      nDCG@10                        -- retrieval score (mean over repeats for random)
      nDCG@10_std                    -- std over random repeats (blank otherwise)
      relative_performance_percent   -- 100 * nDCG@10 / original nDCG@10
      relative_performance_std       -- std of the above over random repeats
      cumulative_explained_variance  -- share (0-1) of document-embedding variance kept
    """
    fieldnames = [
        "run",
        "components",
        "repeats",
        "nDCG@10",
        "nDCG@10_std",
        "relative_performance_percent",
        "relative_performance_std",
        "cumulative_explained_variance",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        # restval="" leaves a column blank when a row does not have that key
        # (e.g. the std columns for PCA rows).
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(results)


def write_plot(path: Path, results: list[dict[str, object]]) -> None:
    """Save a two-panel figure comparing PCA with random dimension removal.

    Left panel:  relative nDCG@10 (%) against the number of dimensions kept.
    Right panel: share of document-embedding variance kept against the same axis.
    """
    # results[0] is always the "original" row, whose relative performance is 100%.
    baseline = float(results[0]["relative_performance_percent"])
    # (run name in the results, legend label, line color)
    series = [
        ("pca", "PCA (first n components)", "tab:blue"),
        ("random", "Random n dimensions (mean ± std)", "tab:red"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    all_x: set[int] = set()  # every n plotted, used for the axis ticks
    for run, label, color in series:
        rows = [row for row in results if row["run"] == run]
        if not rows:
            continue  # e.g. random removal was turned off with --random-repeats 0
        x = [int(row["components"]) for row in rows]
        all_x.update(x)
        relative = np.array([float(row["relative_performance_percent"]) for row in rows])
        explained = [100 * float(row["cumulative_explained_variance"]) for row in rows]  # 0-1 -> %
        axes[0].plot(x, relative, marker="o", color=color, label=label)
        axes[1].plot(x, explained, marker="o", color=color, label=label)
        if run == "random":
            # Shaded band showing one standard deviation above and below the
            # mean across the random subsets.
            std = np.array([float(row["relative_performance_std"]) for row in rows])
            axes[0].fill_between(x, relative - std, relative + std, color=color, alpha=0.2)

    # Dashed reference line at 100%: the full, unreduced embeddings.
    axes[0].axhline(baseline, color="black", linestyle="--", label="Original embeddings")
    ticks = sorted(all_x)
    for ax in axes:
        # Log base 2 spaces 1, 2, 4, ..., 1024 evenly. The axis is reversed so
        # it reads left to right as "more and more dimensions removed".
        ax.set_xscale("log", base=2)
        ax.invert_xaxis()
        ax.set_xticks(ticks, labels=[str(value) for value in ticks])
        ax.set_xlabel("Retained dimensions n")
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Relative nDCG@10 (%)")
    axes[0].set_title("Retrieval performance")
    axes[1].set_ylabel("Share of document embedding variance (%)")
    axes[1].set_title("Variance retained")

    fig.suptitle("NFCorpus retrieval: document-fitted PCA vs. random dimension removal")
    fig.tight_layout()  # keep labels from overlapping
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)  # free the figure's memory


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Define and read the command-line options. Run with --help to list them."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Input and output locations.
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="NFCorpus .tar.gz archive")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for CSV, plot, and metadata")
    # Which queries and judgments to evaluate (the document corpus is always the full set).
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test", help="Query and qrels split to evaluate")
    # Embedding model settings.
    parser.add_argument("--model", default="intfloat/e5-large-v2", help="SentenceTransformers model identifier")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--device", default=None, help="Optional SentenceTransformers device, such as cpu, cuda, or mps")
    # Experiment settings. nargs="+" accepts one or more numbers, e.g. --components 512 64 8
    parser.add_argument(
        "--components",
        type=int,
        nargs="+",
        default=COMPONENT_COUNTS,
        help="Numbers of retained PCA components / random dimensions to evaluate (default: 1024 512 256 128 64 32 16 8 4 2 1)",
    )
    parser.add_argument(
        "--random-repeats",
        type=int,
        default=10,  # matches the 10 random removals in the reference paper
        help="Random dimension subsets drawn per count; results are averaged (0 disables random removal)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for random dimension selection")
    # Embedding cache settings.
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory for cached document and query embeddings (.npy)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",  # a flag: present = True, absent = False
        help="Neither read nor write cached embeddings",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Recompute embeddings and overwrite any cached copies",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Check inputs up front so mistakes fail immediately, not after a long
    # embedding step.
    if not args.archive.is_file():
        raise FileNotFoundError(f"NFCorpus archive not found: {args.archive}")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.random_repeats < 0:
        raise ValueError("--random-repeats must be zero or positive")

    # --- Step 1: load the data ---------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading NFCorpus {args.split} split from {args.archive}")
    docs, queries, qrels = load_nfcorpus(args.archive, args.split)
    # Fix an order for documents and queries. Row i of each embedding matrix
    # corresponds to doc_ids[i] / query_ids[i] for the rest of the script.
    doc_ids = list(docs)
    query_ids = list(qrels)
    print(f"Corpus documents: {len(doc_ids)}; judged queries: {len(query_ids)}")

    # --- Step 2: get embeddings (from cache or by running the model) --------
    # The model is loaded only if at least one embedding set is not cached.
    model: SentenceTransformer | None = None

    def get_model() -> SentenceTransformer:
        """Load the model the first time it is needed, then reuse it."""
        # nonlocal lets this inner function update `model` in main()'s scope.
        nonlocal model
        if model is None:
            print(f"Loading embedding model: {args.model}")
            model_kwargs = {} if args.device is None else {"device": args.device}
            model = SentenceTransformer(args.model, **model_kwargs)
        return model

    # Cache file paths stay None when caching is disabled.
    doc_cache = query_cache = None
    if not args.no_cache:
        # Documents are cached independently of the split (the corpus is the
        # same for all splits); queries get a separate file per split.
        doc_cache = embedding_cache_path(
            args.cache_dir, args.model, "nfcorpus-docs", doc_ids, docs, "passage: "
        )
        query_cache = embedding_cache_path(
            args.cache_dir, args.model, f"nfcorpus-{args.split}-queries", query_ids, queries, "query: "
        )
        if args.refresh_cache:
            # Deleting the old files forces load_or_embed() to recompute them.
            doc_cache.unlink(missing_ok=True)
            query_cache.unlink(missing_ok=True)

    doc_embeddings = load_or_embed(
        doc_cache, get_model, doc_ids, docs, "passage: ", args.batch_size, "document"
    )
    query_embeddings = load_or_embed(
        query_cache, get_model, query_ids, queries, "query: ", args.batch_size, "query"
    )
    model = None  # release the model's memory; it is not needed after embedding

    # Read the embedding size from the data (1024 for E5-large) rather than
    # hard-coding it, so other models work too.
    embedding_dimension = int(doc_embeddings.shape[1])
    if query_embeddings.shape[1] != embedding_dimension:
        raise ValueError("Document and query embeddings have different dimensions")
    # Remove duplicates and process from largest to smallest n.
    component_counts = sorted(set(args.components), reverse=True)
    if any(count < 1 or count > embedding_dimension for count in component_counts):
        raise ValueError(f"Component counts must be between 1 and {embedding_dimension}")

    # --- Step 3: baseline ----------------------------------------------------
    # Full, unprojected E5 embeddings are the reference baseline.
    # Every relative_performance_percent below is 100 * score / original_score.
    original_score = evaluate(doc_embeddings, query_embeddings, doc_ids, query_ids, qrels, k=10)
    # `results` collects one dict per run; it becomes the CSV and the plot.
    results: list[dict[str, object]] = [
        {
            "run": "original",
            "components": embedding_dimension,
            "repeats": 1,
            "nDCG@10": original_score,
            "relative_performance_percent": 100.0,
            "cumulative_explained_variance": 1.0,  # nothing removed: all variance kept
        }
    ]
    print(f"Original embeddings: nDCG@10={original_score:.6f}")

    # --- Step 4: PCA ---------------------------------------------------------
    # This is the only PCA fit call: its input contains database/document vectors
    # only. Query embeddings are passed to transform() after fit() has completed.
    #
    # PCA is fit once with the largest n. Components come out sorted by how
    # much variance they explain, so keeping the first n columns of this single
    # projection is identical to fitting a separate n-component PCA.
    # svd_solver="full" computes an exact (not approximate) decomposition.
    #
    # Note: PCA subtracts the mean document vector before projecting. That
    # shift changes cosine similarities, so PCA with all components kept can
    # score slightly differently from the original embeddings.
    pca = PCA(n_components=max(component_counts), svd_solver="full")
    print(f"Fitting PCA on {len(doc_ids)} document embeddings only")
    pca.fit(doc_embeddings)
    reduced_docs = pca.transform(doc_embeddings).astype(np.float32, copy=False)
    # explained_variance_ratio_[i] is the share of total variance captured by
    # component i; the running total gives the share kept by the first n.
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

    # Transform the queries only after PCA has been fit on documents.
    reduced_queries = pca.transform(query_embeddings).astype(np.float32, copy=False)

    for count in component_counts:
        # Keep the first `count` principal components (columns) of each vector.
        score = evaluate(
            reduced_docs[:, :count],
            reduced_queries[:, :count],
            doc_ids,
            query_ids,
            qrels,
            k=10,
        )
        relative = 100.0 * score / original_score if original_score else 0.0
        explained = float(cumulative_variance[count - 1])  # index count-1 = first `count` components
        row = {
            "run": "pca",
            "components": count,
            "repeats": 1,
            "nDCG@10": score,
            "relative_performance_percent": relative,
            "cumulative_explained_variance": explained,
        }
        results.append(row)
        print(
            f"PCA {count:4d}: nDCG@10={score:.6f}; "
            f"relative={relative:.2f}%; explained_variance={explained:.4f}"
        )

    # --- Step 5: random dimension removal (control) --------------------------
    # Random dimension removal: keep n of the original (unprojected) embedding
    # dimensions, chosen uniformly without replacement, and average over repeats.
    # The variance column is the share of total document-embedding variance that
    # lies in the kept dimensions, comparable to PCA's cumulative explained variance.
    if args.random_repeats > 0:
        # A seeded generator makes the random subsets, and therefore the
        # results, identical every time the script is run with the same seed.
        rng = np.random.default_rng(args.seed)
        # Variance of each original dimension across documents. float64 avoids
        # rounding error when summing 1024 small numbers.
        dimension_variance = doc_embeddings.var(axis=0, dtype=np.float64)
        total_variance = float(dimension_variance.sum())
        for count in component_counts:
            scores = []
            variance_shares = []
            for _ in range(args.random_repeats):
                # Pick `count` distinct dimension indices at random.
                kept = rng.choice(embedding_dimension, size=count, replace=False)
                # Use the same kept dimensions for documents and queries so
                # they stay comparable.
                scores.append(
                    evaluate(
                        doc_embeddings[:, kept],
                        query_embeddings[:, kept],
                        doc_ids,
                        query_ids,
                        qrels,
                        k=10,
                    )
                )
                variance_shares.append(float(dimension_variance[kept].sum()) / total_variance)
            score_array = np.asarray(scores)
            # Each repeat is converted to a percentage of the baseline first,
            # then the percentages are averaged.
            relative_array = 100.0 * score_array / original_score if original_score else np.zeros_like(score_array)
            row = {
                "run": "random",
                "components": count,
                "repeats": args.random_repeats,
                "nDCG@10": float(score_array.mean()),
                # np.std() is the population standard deviation (divides by N).
                "nDCG@10_std": float(score_array.std()),
                "relative_performance_percent": float(relative_array.mean()),
                "relative_performance_std": float(relative_array.std()),
                "cumulative_explained_variance": float(np.mean(variance_shares)),
            }
            results.append(row)
            print(
                f"Random {count:4d}: nDCG@10={row['nDCG@10']:.6f} ± {row['nDCG@10_std']:.6f}; "
                f"relative={row['relative_performance_percent']:.2f}%; "
                f"variance_share={row['cumulative_explained_variance']:.4f}"
            )

    # --- Step 6: save outputs ------------------------------------------------
    results_path = args.output_dir / "nfcorpus_pca_results.csv"
    plot_path = args.output_dir / "nfcorpus_pca_analysis.png"
    metadata_path = args.output_dir / "nfcorpus_run_metadata.json"
    write_results(results_path, results)
    write_plot(plot_path, results)
    # Record the settings used, so each results folder documents how it was made.
    metadata = {
        "dataset": "NFCorpus",
        "split": args.split,
        "model": args.model,
        "embedding_dimension": embedding_dimension,
        "corpus_documents": len(doc_ids),
        "evaluated_queries": len(query_ids),
        "pca_fit_data": "document embeddings only",
        "query_transform": "same fitted PCA model, applied after fit",
        "query_source": f"{args.split}.all.queries",
        "qrels_source": f"{args.split}.2-1-0.qrel",
        "component_counts": component_counts,
        "random_removal": {
            "repeats_per_count": args.random_repeats,
            "seed": args.seed,
            "selection": "uniform without replacement from original embedding dimensions",
            "aggregation": "mean and population std over repeats",
        },
        "metric": "nDCG@10 (linear relevance gain)",
        "similarity": "cosine",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results: {results_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved metadata: {metadata_path}")


# Run main() only when this file is executed directly (python3 run_nfcorpus_pca.py),
# not when it is imported from another script.
if __name__ == "__main__":
    main()
