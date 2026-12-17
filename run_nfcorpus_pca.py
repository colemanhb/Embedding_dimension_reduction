#!/usr/bin/env python3
"""Evaluate E5 retrieval on NFCorpus or any BEIR-format dataset with
document-fitted PCA projections and random dimension removal.

By default the script reads the NFCorpus .tar.gz archive. Pass --dataset-dir
to use a dataset in the standard BEIR layout (corpus.jsonl, queries.jsonl,
qrels/<split>.tsv) instead.

PCA is fit exclusively on the dataset's document embeddings. The fitted transform is
then applied to both documents and queries; query vectors are never used to fit
the PCA model.
"""

# ---------------------------------------------------------------------------
# Overview of the pipeline
# ---------------------------------------------------------------------------
# 1. Load the dataset (documents, queries, relevance judgments): NFCorpus
#    straight from its original .tar.gz archive, or a BEIR-format folder.
# 2. Embed every document and query with an E5 model (default: e5-large-v2),
#    reusing cached embeddings from disk when they exist.
# 3. Score retrieval with the full embeddings. This is the baseline that all
#    "relative performance" percentages are measured against.
# 4. Fit PCA on the document embeddings only, project documents and queries,
#    and score retrieval when keeping the first n principal components.
# 5. As a control, keep n randomly chosen original embedding dimensions instead,
#    repeat with several random subsets, and score each one.
# 6. Measure the computational cost of every run, step by step: fitting,
#    reducing documents, reducing queries, and searching (plus storage sizes
#    and analytic FLOP estimates). Optionally time E5 encoding on a sample.
# 7. Write the accuracy CSV, a combined accuracy + cost CSV, an equal-accuracy
#    summary CSV, two plots, and a JSON metadata file.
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
import platform  # recording the machine the timings came from
import tarfile  # reading NFCorpus without extracting it
import time  # perf_counter for step timings
import tracemalloc  # peak memory allocated during the PCA fit
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, TextIO

import matplotlib.pyplot as plt  # plotting results
import numpy as np  # all vector math
import sklearn
from sentence_transformers import SentenceTransformer  # the E5 embedding model
from sklearn.decomposition import PCA  # principal component analysis
from threadpoolctl import threadpool_info, threadpool_limits  # BLAS thread control (installed with scikit-learn)

from panel_labels import label_panels  # bold a, b, c, ... on each panel


# ---------------------------------------------------------------------------
# Default locations and settings
# ---------------------------------------------------------------------------
# All defaults are relative to this script's folder, so the script works no
# matter which directory it is launched from.
DEFAULT_ARCHIVE = Path(__file__).parent / "NF_Corpus" / "nfcorpus.tar.gz"
DEFAULT_RESULTS_DIR = Path(__file__).parent / "results"  # outputs go to results/<dataset>/
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "nfcorpus"
DEFAULT_CACHE_DIR = Path(__file__).parent / "embedding_cache"

# Numbers of dimensions to keep, for both PCA and random removal. Halving each
# time (powers of two) gives an even spread on the log-scale plot. 1024 is the
# full size of E5-large embeddings.
COMPONENT_COUNTS = [1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]

# PCA solvers whose fit time is measured. "full" is the exact solver used for
# the accuracy results; the others are faster alternatives a deployed system
# might use. A solver missing from the installed scikit-learn is skipped.
PCA_TIMING_SOLVERS = ["full", "randomized", "covariance_eigh"]

# Relative-performance targets (%) for the equal-accuracy comparison: the
# smallest n at which each method reaches the target.
ACCURACY_TARGETS = [99.0, 95.0, 90.0]

# Number of documents retrieved per query (the "10" in nDCG@10).
TOP_K = 10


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


def load_beir(dataset_dir: Path, split: str) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Load a dataset in the standard BEIR layout; same return values as load_nfcorpus().

    The folder holds:
      corpus.jsonl       -- one {"_id", "title", "text"} object per line
      queries.jsonl      -- one {"_id", "text"} object per line
      qrels/<split>.tsv  -- header row, then query-id <TAB> corpus-id <TAB> score
    Document text is the title and body joined by a space, as in BEIR.
    """
    docs: dict[str, str] = {}
    with (dataset_dir / "corpus.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                docs[str(item["_id"])] = f"{item.get('title') or ''} {item.get('text') or ''}".strip()

    all_queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                all_queries[str(item["_id"])] = item.get("text") or ""

    qrel_path = dataset_dir / "qrels" / f"{split}.tsv"
    if not qrel_path.is_file():
        raise FileNotFoundError(f"No qrels for split {split!r}: {qrel_path}")
    qrels: dict[str, dict[str, int]] = {}
    with qrel_path.open(encoding="utf-8") as stream:
        next(stream)  # header row
        for line_number, line in enumerate(stream, start=2):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 3:
                raise ValueError(f"Expected query-id, corpus-id, score in {qrel_path}:{line_number}")
            query_id, doc_id, score = fields
            grade = int(score)
            # Same rule as NFCorpus: keep positive grades only (some datasets
            # also use 0 and -1 for non-relevant documents).
            if grade > 0:
                qrels.setdefault(query_id, {})[doc_id] = max(grade, qrels.get(query_id, {}).get(doc_id, 0))

    missing_queries = sorted(set(qrels) - set(all_queries))
    if missing_queries:
        raise ValueError(f"{len(missing_queries)} qrel query IDs are absent from queries.jsonl")
    queries = {query_id: all_queries[query_id] for query_id in qrels}
    judged_missing_docs = {
        doc_id for judgments in qrels.values() for doc_id in judgments if doc_id not in docs
    }
    if judged_missing_docs:
        # A known quirk of some released BEIR datasets (e.g. 5 in ArguAna).
        # BEIR's own evaluation keeps these judgments, so the documents count
        # toward the ideal ranking but can never be retrieved; do the same so
        # scores stay comparable with published BEIR numbers.
        print(
            f"Warning: {len(judged_missing_docs)} judged documents are absent from the corpus; "
            "keeping their judgments, as BEIR does"
        )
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

    if cache_path is None or len(ids) <= EMBED_SHARD_SIZE:
        print(f"Embedding {len(ids)} {label} texts")
        embeddings = embed_texts(get_model(), ids, texts, prefix, batch_size)
    else:
        # Large corpora (millions of documents) take hours to embed. Save each
        # shard as it finishes, so a run that is stopped (for example by a job
        # time limit) resumes from the last finished shard instead of starting over.
        shard_count = math.ceil(len(ids) / EMBED_SHARD_SIZE)
        part_paths = []
        for shard in range(shard_count):
            start = shard * EMBED_SHARD_SIZE
            shard_ids = ids[start:start + EMBED_SHARD_SIZE]
            part_path = shard_path(cache_path, shard)
            part_paths.append(part_path)
            if part_path.is_file():
                # mmap_mode reads only the header, so checking is instant.
                if np.load(part_path, mmap_mode="r").shape[0] == len(shard_ids):
                    print(f"Found finished shard {shard + 1}/{shard_count}: {part_path.name}")
                    continue
            print(f"Embedding {label} shard {shard + 1}/{shard_count} ({len(shard_ids)} texts)")
            save_atomically(part_path, embed_texts(get_model(), shard_ids, texts, prefix, batch_size))
        # Join the shards on disk, one at a time, instead of holding every shard
        # and the joined copy in memory together (2 x 36 GB for MS MARCO).
        first = np.load(part_paths[0], mmap_mode="r")
        temp_path = cache_path.with_name(cache_path.stem + ".tmp.npy")
        joined = np.lib.format.open_memmap(
            temp_path, mode="w+", dtype=first.dtype, shape=(len(ids), first.shape[1])
        )
        for shard, part_path in enumerate(part_paths):
            start = shard * EMBED_SHARD_SIZE
            part = np.load(part_path)
            joined[start:start + part.shape[0]] = part
        joined.flush()
        del joined, first
        temp_path.replace(cache_path)
        print(f"Cached {label} embeddings: {cache_path}")
        for part_path in part_paths:
            part_path.unlink()
        return np.load(cache_path)
    if cache_path is not None:
        save_atomically(cache_path, embeddings)
        print(f"Cached {label} embeddings: {cache_path}")
        # Remove any shard files left from an earlier, interrupted run.
        for part_path in cache_path.parent.glob(cache_path.stem + ".part*.npy"):
            part_path.unlink()
    return embeddings


# Corpora larger than this are embedded and cached in shards of this many texts.
EMBED_SHARD_SIZE = 100_000


def shard_path(cache_path: Path, shard: int) -> Path:
    """Cache file for one shard of a large embedding job."""
    return cache_path.with_name(f"{cache_path.stem}.part{shard:04d}.npy")


def save_atomically(path: Path, array: np.ndarray) -> None:
    """Save an array so the file either appears complete or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so an interrupted run never leaves a
    # truncated file behind; renaming is atomic.
    temp_path = path.with_name(path.stem + ".tmp.npy")
    np.save(temp_path, array)
    temp_path.replace(path)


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


# BEIR datasets whose queries are themselves corpus documents, stored under the
# same ID. For these, the query's own document is left out of its ranking
# (BEIR's "ignore identical IDs" rule); otherwise every query would trivially
# retrieve itself. In other datasets (e.g. MS MARCO, FiQA, FEVER) query and
# document IDs are unrelated numbers that sometimes collide, so nothing is
# excluded by default.
QUERIES_FROM_CORPUS = {"arguana", "quora"}


def self_match_indices(doc_ids: list[str], query_ids: list[str]) -> np.ndarray:
    """For each query, the index of the document with the same ID, or -1."""
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    return np.array([doc_index.get(query_id, -1) for query_id in query_ids], dtype=np.int64)


# Queries scored per batch. Scoring every query against every document at once
# would need queries x documents floats (about 21 GB for Quora), so queries are
# processed in batches of this many.
QUERY_BATCH = 256


def evaluate(
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    doc_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
    self_indices: np.ndarray | None = None,
) -> float:
    """Exhaustively rank the whole collection by cosine similarity.

    Returns nDCG@k averaged over all queries. Row i of `document_embeddings`
    must belong to doc_ids[i], and likewise for queries. `self_indices` (from
    self_match_indices) lists documents to exclude per query; None excludes none.
    """
    doc_vectors = l2_normalize(document_embeddings)
    query_vectors = l2_normalize(query_embeddings)
    # An object array lets us look up many IDs at once with an index array.
    doc_id_array = np.asarray(doc_ids, dtype=object)
    top_count = min(k, len(doc_ids))

    query_scores: list[float] = []
    for start in range(0, len(query_ids), QUERY_BATCH):
        stop = min(start + QUERY_BATCH, len(query_ids))
        # One matrix multiply gives every similarity for this batch:
        # scores[q, d] is the similarity of query start+q and document d.
        scores = query_vectors[start:stop] @ doc_vectors.T
        if self_indices is not None:
            rows = np.nonzero(self_indices[start:stop] >= 0)[0]
            scores[rows, self_indices[start:stop][rows]] = -np.inf
        for row in range(stop - start):
            # argpartition finds the indices of the top_count highest scores
            # without fully sorting every score (faster), in no particular order...
            top_indices = np.argpartition(scores[row], -top_count)[-top_count:]
            # ...so sort just those few by score, highest first.
            top_indices = top_indices[np.argsort(scores[row, top_indices])[::-1]]
            ranked_ids = doc_id_array[top_indices].tolist()
            query_scores.append(ndcg_at_k(ranked_ids, qrels[query_ids[start + row]], k=k))
    # Mean over queries, the standard way nDCG@10 is reported.
    return float(np.mean(query_scores))


# ---------------------------------------------------------------------------
# Computational cost measurement
# ---------------------------------------------------------------------------
# Each run (original, PCA with n components, random n dimensions) is split into
# the steps a retrieval system would actually perform:
#
#   fit           -- learn the reduction: fit PCA, or choose n random indices.
#                    Done once per corpus.
#   reduce docs   -- project / select every document vector, then rescale to
#                    length 1 for cosine similarity. Done once at indexing time.
#   reduce query  -- the same for queries. Done for every query.
#   search score  -- dot product of each query with every document.
#   search top-k  -- pick the 10 highest-scoring documents per query.
#
# Steps are timed separately with time.perf_counter(): a warm-up call first
# (so one-time costs such as memory allocation are not counted), then several
# timed calls, reporting the fastest. nDCG computation is evaluation, not
# retrieval, so it is not timed.


def time_call(fn: Callable[[], object], repeats: int, warmup: int = 1) -> tuple[float, object]:
    """Return (fastest of `repeats` calls in seconds, result of the last call).

    The minimum rather than the median: on a shared cluster node, other jobs
    competing for memory bandwidth and caches can only add time, so the fastest
    run is the best estimate of the step's own cost (the same choice Python's
    timeit makes).
    """
    result = None
    for _ in range(warmup):
        result = fn()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        durations.append(time.perf_counter() - start)
    return float(min(durations)), result


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Vectorized top-k per row, highest first (same selection as evaluate())."""
    top_count = min(k, scores.shape[1])
    top = np.argpartition(scores, -top_count, axis=1)[:, -top_count:]
    order = np.argsort(np.take_along_axis(scores, top, axis=1), axis=1)[:, ::-1]
    return np.take_along_axis(top, order, axis=1)


def time_search(
    doc_vectors: np.ndarray, query_vectors: np.ndarray, repeats: int
) -> dict[str, float]:
    """Time exhaustive cosine search with already reduced, normalized vectors.

    Queries are processed in batches of QUERY_BATCH, as in evaluate(). The
    scoring and top-k times are summed over batches, the fastest of the
    repeats is taken (see time_call()), and the result is divided by the
    number of queries.
    """
    query_count = query_vectors.shape[0]
    # Contiguous copies so slicing/indexing layout does not distort the timing.
    doc_vectors = np.ascontiguousarray(doc_vectors)
    query_vectors = np.ascontiguousarray(query_vectors)

    def one_pass() -> tuple[float, float]:
        score_s = topk_s = 0.0
        for start in range(0, query_count, QUERY_BATCH):
            t0 = time.perf_counter()
            scores = query_vectors[start:start + QUERY_BATCH] @ doc_vectors.T
            t1 = time.perf_counter()
            top_k_indices(scores, TOP_K)
            score_s += t1 - t0
            topk_s += time.perf_counter() - t1
        return score_s, topk_s

    one_pass()  # warm-up
    passes = [one_pass() for _ in range(repeats)]
    score_s = float(min(p[0] for p in passes))
    topk_s = float(min(p[1] for p in passes))
    return {
        "search_score_s_per_query": score_s / query_count,
        "search_topk_s_per_query": topk_s / query_count,
        "search_s_per_query": (score_s + topk_s) / query_count,
    }


# scipy's exact SVD (svd_solver="full") uses 32-bit LAPACK indexing, so it
# fails on matrices with more entries than this: about 2.1 million documents
# of 1024 dimensions (NQ, DBPedia, HotpotQA, FEVER, Climate-FEVER, MS MARCO).
LAPACK_MAX_ELEMENTS = 2**31 - 1


def exact_pca_solver(n_docs: int, dim: int) -> str:
    """The exact PCA solver used for accuracy and for `fit_s`.

    "full" (an SVD of the centered document matrix) when it fits, as on the
    smaller datasets. Otherwise "covariance_eigh", which eigendecomposes the
    d x d covariance matrix: also exact, and much faster when N is much larger than d.
    """
    return "full" if n_docs * dim <= LAPACK_MAX_ELEMENTS else "covariance_eigh"


def pca_solver_available(solver: str) -> bool:
    """True if the installed scikit-learn accepts this svd_solver."""
    try:
        PCA(n_components=1, svd_solver=solver).fit(np.eye(4, dtype=np.float32))
        return True
    except (ValueError, TypeError):
        return False


def measure_pca_costs(
    doc_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    count: int,
    solvers: list[str],
    exact_solver: str,
    fit_repeats: int,
    repeats: int,
) -> dict[str, object]:
    """Time every step of PCA reduction to `count` components.

    Unlike the accuracy run (one 1024-component fit, then sliced), each count
    gets its own fit with n_components=count, as a deployed system would do.
    """
    n_docs, dim = doc_embeddings.shape
    costs: dict[str, object] = {}
    fitted: PCA | None = None
    for solver in solvers:
        # No warm-up fit: fits take seconds to minutes on large corpora, so
        # one-time start-up costs are negligible next to them.
        fit_s, model = time_call(
            lambda: PCA(n_components=count, svd_solver=solver, random_state=0).fit(doc_embeddings),
            fit_repeats,
            warmup=0,
        )
        costs[f"fit_s_{solver}"] = fit_s
        if solver == exact_solver:
            fitted = model
    if fitted is None:  # the exact solver was not among the timed solvers
        fitted = PCA(n_components=count, svd_solver=exact_solver).fit(doc_embeddings)
    costs["fit_s"] = costs.get(f"fit_s_{exact_solver}", "")
    costs["fit_solver"] = exact_solver

    # Peak memory allocated by one exact fit. Measured in a separate, untimed
    # call because tracemalloc slows code down.
    tracemalloc.start()
    PCA(n_components=count, svd_solver=exact_solver).fit(doc_embeddings)
    costs["fit_peak_memory_bytes"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    def reduce(vectors: np.ndarray) -> np.ndarray:
        return l2_normalize(fitted.transform(vectors).astype(np.float32, copy=False))

    reduce_docs_s, reduced_docs = time_call(lambda: reduce(doc_embeddings), repeats)
    reduce_queries_s, reduced_queries = time_call(lambda: reduce(query_embeddings), repeats)
    costs["reduce_docs_s"] = reduce_docs_s
    costs["reduce_query_s_per_query"] = reduce_queries_s / query_embeddings.shape[0]
    costs.update(time_search(reduced_docs, reduced_queries, repeats))
    # Extra state needed at query time: the projection matrix and the mean.
    costs["extra_state_bytes"] = int(fitted.components_.nbytes + fitted.mean_.nbytes)
    # Analytic estimates (multiply-adds counted as 2 FLOPs). The exact SVD of an
    # N x d matrix costs on the order of N*d^2 + d^3, whatever n is.
    costs["fit_flops_estimate"] = 2 * n_docs * dim * dim + dim**3
    costs["reduce_flops_per_vector"] = 2 * dim * count + dim  # center, then project
    return costs


def measure_random_costs(
    doc_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    count: int,
    seed: int,
    repeats: int,
) -> dict[str, object]:
    """Time every step of keeping `count` random original dimensions.

    The cost does not depend on which dimensions are kept, so one subset is
    timed. It uses its own generator, so the accuracy results are unaffected.
    """
    dim = doc_embeddings.shape[1]
    fit_s, kept = time_call(
        lambda: np.random.default_rng(seed).choice(dim, size=count, replace=False), repeats
    )
    reduce_docs_s, reduced_docs = time_call(lambda: l2_normalize(doc_embeddings[:, kept]), repeats)
    reduce_queries_s, reduced_queries = time_call(
        lambda: l2_normalize(query_embeddings[:, kept]), repeats
    )
    costs: dict[str, object] = {
        "fit_s": fit_s,
        "fit_peak_memory_bytes": int(kept.nbytes),
        "reduce_docs_s": reduce_docs_s,
        "reduce_query_s_per_query": reduce_queries_s / query_embeddings.shape[0],
        "extra_state_bytes": int(kept.nbytes),  # the kept indices
        "fit_flops_estimate": 0,
        "reduce_flops_per_vector": 0,  # copying values, no arithmetic
    }
    costs.update(time_search(reduced_docs, reduced_queries, repeats))
    return costs


def measure_original_costs(
    doc_embeddings: np.ndarray, query_embeddings: np.ndarray, repeats: int
) -> dict[str, object]:
    """Costs of the unreduced baseline: nothing to fit or reduce, only search.

    E5 already returns unit-length vectors, so no renormalization is needed.
    """
    costs: dict[str, object] = {
        "fit_s": 0.0,
        "fit_peak_memory_bytes": 0,
        "reduce_docs_s": 0.0,
        "reduce_query_s_per_query": 0.0,
        "extra_state_bytes": 0,
        "fit_flops_estimate": 0,
        "reduce_flops_per_vector": 0,
    }
    costs.update(time_search(doc_embeddings, query_embeddings, repeats))
    return costs


def add_shared_costs(row: dict[str, object], n_docs: int, bytes_per_value: int) -> None:
    """Add storage sizes, search FLOPs, and summary totals to a result row."""
    count = int(row["components"])
    row["bytes_per_doc"] = count * bytes_per_value
    row["doc_vectors_bytes"] = n_docs * count * bytes_per_value
    row["search_flops_per_query"] = 2 * n_docs * count
    # One-time cost of building the index vs. cost paid on every query.
    row["index_build_s"] = float(row["fit_s"]) + float(row["reduce_docs_s"])
    row["online_s_per_query"] = float(row["reduce_query_s_per_query"]) + float(row["search_s_per_query"])


def time_encoding(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int,
) -> float:
    """Seconds per text to embed `texts` with the model (after a short warm-up)."""
    model.encode(texts[: min(8, len(texts))], batch_size=batch_size, show_progress_bar=False)
    start = time.perf_counter()
    model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return (time.perf_counter() - start) / len(texts)


def break_even_queries(
    pca_one_time: float, pca_per_query: float, random_one_time: float, random_per_query: float
) -> float | str:
    """Number of queries after which PCA's total cost drops to random removal's.

    Total cost after Q queries is one_time + Q * per_query for each method.
    Returns 0 if PCA is never more expensive, and "never" if PCA's per-query
    cost is not lower (so its extra one-time cost is never paid back).
    """
    extra_one_time = pca_one_time - random_one_time
    saving_per_query = random_per_query - pca_per_query
    if extra_one_time <= 0 and saving_per_query >= 0:
        return 0.0
    if saving_per_query <= 0:
        return "never"
    return extra_one_time / saving_per_query


def equal_accuracy_summary(
    results: list[dict[str, object]], targets: list[float], n_docs: int
) -> list[dict[str, object]]:
    """For each target and method, the smallest n reaching it, with that run's costs.

    Random removal is judged on its mean relative performance over repeats.
    Only the evaluated counts are considered, so n is a power of two by default.

    If random removal needs every dimension, nothing is removed, so it is
    costed as the original embeddings (no fit, no reduce step).

    Both rows of a target get the same break-even values: the number of queries
    after which PCA's one-time cost (fit + reduce documents) is paid back by its
    cheaper per-query cost (reduce query + search). The measured version uses
    the timings; the FLOP version uses the analytic estimates.
    """
    original = next(row for row in results if row["run"] == "original")
    summary = []
    for target in targets:
        chosen: dict[str, dict[str, object] | None] = {}
        for run in ("pca", "random"):
            reaching = [
                row for row in results
                if row["run"] == run and float(row["relative_performance_percent"]) >= target
            ]
            best = min(reaching, key=lambda row: int(row["components"])) if reaching else None
            if run == "random" and best is not None and int(best["components"]) == int(original["components"]):
                # Keep the random run's accuracy but the original run's costs.
                best = {**original, "run": "random", "relative_performance_percent": best["relative_performance_percent"]}
            chosen[run] = best

        pca, rand = chosen["pca"], chosen["random"]
        measured: float | str = ""
        flops: float | str = ""
        if pca is not None and rand is not None:
            measured = break_even_queries(
                float(pca["index_build_s"]), float(pca["online_s_per_query"]),
                float(rand["index_build_s"]), float(rand["online_s_per_query"]),
            )

            def flop_costs(row: dict[str, object]) -> tuple[float, float]:
                per_vector = float(row["reduce_flops_per_vector"])
                one_time = float(row["fit_flops_estimate"]) + n_docs * per_vector
                return one_time, per_vector + float(row["search_flops_per_query"])

            flops = break_even_queries(*flop_costs(pca), *flop_costs(rand))

        for run in ("pca", "random"):
            entry: dict[str, object] = {"target_relative_percent": target, "run": run}
            best = chosen[run]
            if best is not None:
                for key in (
                    "components",
                    "relative_performance_percent",
                    "bytes_per_doc",
                    "doc_vectors_bytes",
                    "index_build_s",
                    "online_s_per_query",
                ):
                    entry[key] = best.get(key, "")
            entry["break_even_queries_measured"] = measured
            entry["break_even_queries_flops"] = flops
            summary.append(entry)
    return summary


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
        # (e.g. the std columns for PCA rows). extrasaction="ignore" drops the
        # cost columns, which go to the combined CSV instead, so this file keeps
        # its original format.
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


# Columns of the combined accuracy + cost CSV, in order. Times are seconds
# (fastest of the timing repeats); sizes are bytes.
ALL_RESULTS_FIELDS = [
    # Accuracy (same as nfcorpus_pca_results.csv)
    "run",
    "components",
    "repeats",
    "nDCG@10",
    "nDCG@10_std",
    "relative_performance_percent",
    "relative_performance_std",
    "cumulative_explained_variance",
    # Storage
    "bytes_per_doc",
    "doc_vectors_bytes",
    "extra_state_bytes",
    # One-time steps
    "fit_s",
    "fit_solver",
    *[f"fit_s_{solver}" for solver in PCA_TIMING_SOLVERS],
    "fit_peak_memory_bytes",
    "reduce_docs_s",
    "index_build_s",
    # Per-query steps
    "reduce_query_s_per_query",
    "search_score_s_per_query",
    "search_topk_s_per_query",
    "search_s_per_query",
    "online_s_per_query",
    # Analytic estimates
    "fit_flops_estimate",
    "reduce_flops_per_vector",
    "search_flops_per_query",
    # E5 encoding (identical for every run; blank if not measured)
    "encode_s_per_doc",
    "encode_s_per_query",
]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Write rows to a CSV with the given columns; missing keys are left blank."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_cost_plot(path: Path, results: list[dict[str, object]], dataset_label: str) -> None:
    """Save a four-panel accuracy vs. cost figure.

    Three panels plot relative nDCG@10 against one cost, one curve per method
    (upper left is better): storage per document, the per-query time that
    depends on n (reducing the query and scoring every document), and one-time
    index build time (fit + reduce documents). The fourth panel splits each
    query's total time into its parts, which shows the part that does not
    shrink with n: choosing the top 10 among every document's score.
    """
    series = [
        ("pca", "PCA (first n components)", "tab:blue"),
        ("random", "Random n dimensions (mean ± std)", "tab:red"),
    ]

    def scaling_query_s(row: dict[str, object]) -> object:
        # n = 1 is left out of this panel: BLAS multiplies slowly with a single
        # dimension, and its far-right point would squash every other point
        # together. It still appears in the bar chart.
        if row.get("search_score_s_per_query", "") == "" or int(row["components"]) == 1:
            return ""
        return float(row["reduce_query_s_per_query"] or 0) + float(row["search_score_s_per_query"])

    panels = [
        (lambda row: row.get("bytes_per_doc", ""), "Storage per document (bytes)", "Storage"),
        (scaling_query_s, "Query reduce + scoring time per query (s)",
         "Per-query cost that depends on n\n(top-10 selection excluded and n = 1 omitted; see bottom right)"),
        (lambda row: row.get("index_build_s", ""), "Fit + reduce documents time (s)", "One-time index cost"),
    ]
    original = results[0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (cost_of, xlabel, title) in zip([axes[0, 0], axes[0, 1], axes[1, 0]], panels):
        for run, label, color in series:
            rows = [row for row in results if row["run"] == run and cost_of(row) != ""]
            if not rows:
                continue
            x = np.array([float(cost_of(row)) for row in rows])
            y = np.array([float(row["relative_performance_percent"]) for row in rows])
            # Vertical error bars: the spread is in accuracy (over random
            # subsets), not in cost, which is measured once per n.
            yerr = (
                np.array([float(row["relative_performance_std"] or 0) for row in rows])
                if run == "random" else None
            )
            ax.errorbar(x, y, yerr=yerr, marker="o", color=color, label=label, capsize=2)
            # Label each point with its n so the curves can be read off.
            for row, xi, yi in zip(rows, x, y):
                ax.annotate(str(row["components"]), (xi, yi), textcoords="offset points",
                            xytext=(3, 3), fontsize=7, color=color)
        # The baseline has no index-build cost, so it cannot sit on a log axis
        # in that panel; there it is shown only as the 100% line.
        original_cost = cost_of(original)
        if original_cost != "" and float(original_cost) > 0:
            ax.plot([float(original_cost)], [100.0], marker="*", markersize=12,
                    color="black", linestyle="none", label="Original embeddings")
        ax.axhline(100.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Relative nDCG@10 (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    # Breakdown of each query's total time, PCA and random side by side per n.
    ax = axes[1, 1]
    counts = sorted({int(row["components"]) for row in results if row["run"] in ("pca", "random")},
                    reverse=True)
    by_key = {(row["run"], int(row["components"])): row for row in results}
    parts = [
        ("reduce_query_s_per_query", "Reduce query", 1.0),
        ("search_score_s_per_query", "Score every document", 0.65),
        ("search_topk_s_per_query", "Select top 10", 0.3),
    ]
    width = 0.4
    positions = np.arange(len(counts))
    for offset, (run, label, color) in zip((-width / 2, width / 2), series):
        bottom = np.zeros(len(counts))
        for key, part_label, alpha in parts:
            heights = np.array([
                float(by_key[(run, n)].get(key, "") or 0) * 1e6 if (run, n) in by_key else 0.0
                for n in counts
            ])
            ax.bar(positions + offset, heights, width, bottom=bottom, color=color, alpha=alpha,
                   edgecolor="white", linewidth=0.5,
                   label=f"{label.split(' (')[0]}: {part_label.lower()}")
            bottom += heights
    if original.get("search_s_per_query", "") != "":
        ax.axhline(float(original["online_s_per_query"]) * 1e6, color="black", linestyle="--",
                   linewidth=0.8, label="Original embeddings (total)")
    ax.set_xticks(positions, [str(n) for n in counts])
    ax.set_xlabel("Dimensions kept (n)")
    ax.set_ylabel("Time per query (µs)")
    ax.set_title("Where each query's time goes\n(left bar PCA, right bar random)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7, ncol=2)

    fig.suptitle(f"{dataset_label}: retrieval accuracy vs. computational cost")
    fig.text(0.5, -0.01,
             "Times are the fastest of the repeated runs. At n = 1 the BLAS library uses a slower "
             "matrix-multiply path, so scoring can take longer than at n = 2.",
             ha="center", fontsize=8, color="dimgray")
    label_panels(axes.flat)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_plot(path: Path, results: list[dict[str, object]], dataset_label: str) -> None:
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

    fig.suptitle(f"{dataset_label} retrieval: document-fitted PCA vs. random dimension removal")
    label_panels(axes)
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
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="NFCorpus .tar.gz archive (used when --dataset-dir is not given)")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="BEIR-format dataset folder (corpus.jsonl, queries.jsonl, qrels/<split>.tsv); its folder name names the outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for CSVs, plots, and metadata (default: results/<dataset>)",
    )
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
    # Computational cost measurement settings.
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="Skip the computational cost measurements (accuracy results only)",
    )
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=20,
        help="Timed calls per cheap step (reduce, search); the fastest is reported (default: 20)",
    )
    parser.add_argument(
        "--fit-timing-repeats",
        type=int,
        default=3,
        help="Timed calls per PCA fit and solver; the fastest is reported (default: 3)",
    )
    parser.add_argument(
        "--timing-solvers",
        nargs="+",
        default=PCA_TIMING_SOLVERS,
        choices=PCA_TIMING_SOLVERS,
        help="PCA solvers whose fit time is measured (default: full randomized covariance_eigh)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Limit BLAS/OpenMP threads during timing (default: library default)",
    )
    parser.add_argument(
        "--ignore-identical-ids",
        choices=("auto", "yes", "no"),
        default="auto",
        help="Leave a document with the same ID as the query out of its ranking. "
        "auto (default): only for datasets whose queries are corpus documents (ArguAna, Quora)",
    )
    parser.add_argument(
        "--timing-queries",
        type=int,
        default=512,
        help="Queries used for per-query timing (cost per query does not depend on how many are timed; default: 512)",
    )
    parser.add_argument(
        "--embed-only",
        action="store_true",
        help="Only compute and cache embeddings (and time encoding), then exit; for running the GPU step separately",
    )
    parser.add_argument(
        "--retime-encoding",
        action="store_true",
        help="Measure E5 encoding again even if a saved <dataset>_encoding_timing.json exists",
    )
    parser.add_argument(
        "--encoding-timing-samples",
        type=int,
        default=128,
        help="Documents and queries to embed when timing E5 encoding (0 skips it and avoids loading the model)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the figures from an existing <dataset>_all_results.csv, without loading data or embeddings",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def replot(output_dir: Path, dataset_name: str, dataset_label: str) -> None:
    """Redraw both figures from the saved <dataset>_all_results.csv."""
    all_results_path = output_dir / f"{dataset_name}_all_results.csv"
    if not all_results_path.is_file():
        raise FileNotFoundError(f"No saved results to plot: {all_results_path}")
    with all_results_path.open(encoding="utf-8") as stream:
        results: list[dict[str, object]] = list(csv.DictReader(stream))
    plot_path = output_dir / f"{dataset_name}_pca_analysis.png"
    write_plot(plot_path, results, dataset_label)
    print(f"Saved {plot_path}")
    if results[0].get("index_build_s", "") != "":  # blank when the run used --skip-timing
        cost_plot_path = output_dir / f"{dataset_name}_accuracy_vs_cost.png"
        write_cost_plot(cost_plot_path, results, dataset_label)
        print(f"Saved {cost_plot_path}")


def main() -> None:
    args = parse_args()

    # Check inputs up front so mistakes fail immediately, not after a long
    # embedding step.
    if args.dataset_dir is not None:
        if not args.dataset_dir.is_dir() and not args.plot_only:
            raise FileNotFoundError(f"Dataset folder not found: {args.dataset_dir}")
        # Folder name, e.g. "trec-covid"; it names the cache files and outputs.
        dataset_name = args.dataset_dir.resolve().name.lower()
    else:
        if not args.archive.is_file() and not args.plot_only:
            raise FileNotFoundError(
                f"NFCorpus archive not found: {args.archive}. "
                "For a BEIR-format folder, pass --dataset-dir instead (e.g. --dataset-dir nfcorpus)."
            )
        dataset_name = "nfcorpus"
    dataset_label = "NFCorpus" if dataset_name == "nfcorpus" else dataset_name
    if args.output_dir is None:
        args.output_dir = DEFAULT_RESULTS_DIR / dataset_name
    if args.plot_only:
        replot(args.output_dir, dataset_name, dataset_label)
        return
    if args.timing_queries < 1:
        raise ValueError("--timing-queries must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.random_repeats < 0:
        raise ValueError("--random-repeats must be zero or positive")
    if args.timing_repeats < 1 or args.fit_timing_repeats < 1:
        raise ValueError("--timing-repeats and --fit-timing-repeats must be positive")
    if args.encoding_timing_samples < 0:
        raise ValueError("--encoding-timing-samples must be zero or positive")
    if args.threads is not None and args.threads < 1:
        raise ValueError("--threads must be positive")

    # --- Step 1: load the data ---------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset_dir is not None:
        print(f"Loading {dataset_label} {args.split} split from {args.dataset_dir}")
        docs, queries, qrels = load_beir(args.dataset_dir, args.split)
    else:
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
            args.cache_dir, args.model, f"{dataset_name}-docs", doc_ids, docs, "passage: "
        )
        query_cache = embedding_cache_path(
            args.cache_dir, args.model, f"{dataset_name}-{args.split}-queries", query_ids, queries, "query: "
        )
        if args.refresh_cache:
            # Deleting the old files (and any unfinished shards) forces
            # load_or_embed() to recompute them.
            for path in (doc_cache, query_cache):
                path.unlink(missing_ok=True)
                for part_path in path.parent.glob(path.stem + ".part*.npy"):
                    part_path.unlink()

    doc_embeddings = load_or_embed(
        doc_cache, get_model, doc_ids, docs, "passage: ", args.batch_size, "document"
    )
    query_embeddings = load_or_embed(
        query_cache, get_model, query_ids, queries, "query: ", args.batch_size, "query"
    )

    # Time E5 encoding on a sample. This step is identical for every run, so it
    # shows how the reduction costs compare with the model itself. Model loading
    # time is excluded.
    #
    # The result is saved to <dataset>_encoding_timing.json and reused by later
    # runs, so encoding can be timed in a GPU job (--embed-only) and the rest of
    # the analysis run in a separate CPU job.
    encoding_costs: dict[str, object] = {}
    encoding_path = args.output_dir / f"{dataset_name}_encoding_timing.json"
    if (
        not args.skip_timing
        and args.encoding_timing_samples > 0
        and encoding_path.is_file()
        and not args.retime_encoding
    ):
        encoding_costs = json.loads(encoding_path.read_text(encoding="utf-8"))
        print(f"Loaded saved encoding timing: {encoding_path}")
    elif not args.skip_timing and args.encoding_timing_samples > 0:
        sample = args.encoding_timing_samples
        print(f"Timing E5 encoding on {sample} documents and {sample} queries")
        encoder = get_model()
        encoding_costs["encode_s_per_doc"] = time_encoding(
            encoder, ["passage: " + docs[doc_id] for doc_id in doc_ids[:sample]], args.batch_size
        )
        encoding_costs["encode_s_per_query"] = time_encoding(
            encoder, ["query: " + queries[query_id] for query_id in query_ids[:sample]], args.batch_size
        )
        encoding_costs["encoding_device"] = str(encoder.device)
        if encoder.device.type == "cuda":
            import torch  # installed with sentence-transformers

            # The GPU model matters for comparing encoding times across datasets.
            encoding_costs["encoding_device"] += f" ({torch.cuda.get_device_name(encoder.device)})"
        print(
            f"Encoding: {encoding_costs['encode_s_per_doc']:.5f} s/doc; "
            f"{encoding_costs['encode_s_per_query']:.5f} s/query on {encoding_costs['encoding_device']}"
        )
        encoding_costs["samples"] = sample
        encoding_costs["batch_size"] = args.batch_size
        encoding_path.write_text(json.dumps(encoding_costs, indent=2) + "\n", encoding="utf-8")
    model = None  # release the model's memory; it is not needed after embedding
    if args.embed_only:
        print("Embeddings cached; stopping because of --embed-only")
        return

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
    # Documents to leave out of each query's ranking (same ID as the query).
    ignore_identical = args.ignore_identical_ids == "yes" or (
        args.ignore_identical_ids == "auto" and dataset_name in QUERIES_FROM_CORPUS
    )
    self_indices = self_match_indices(doc_ids, query_ids) if ignore_identical else None
    excluded = int((self_indices >= 0).sum()) if self_indices is not None else 0
    if excluded:
        print(f"Excluding each query's own document from its ranking ({excluded} queries are also documents)")
    else:
        collisions = int((self_match_indices(doc_ids, query_ids) >= 0).sum())
        if collisions:
            print(f"Note: {collisions} query IDs equal document IDs; treated as unrelated (no exclusion)")
    original_score = evaluate(
        doc_embeddings, query_embeddings, doc_ids, query_ids, qrels, k=10, self_indices=self_indices
    )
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
    # The solver is exact (not approximate): "full" SVD where it fits, and
    # "covariance_eigh" on corpora too large for it (see exact_pca_solver()).
    #
    # Note: PCA subtracts the mean document vector before projecting. That
    # shift changes cosine similarities, so PCA with all components kept can
    # score slightly differently from the original embeddings.
    pca_solver = exact_pca_solver(len(doc_ids), embedding_dimension)
    pca = PCA(n_components=max(component_counts), svd_solver=pca_solver)
    print(f"Fitting PCA on {len(doc_ids)} document embeddings only (svd_solver={pca_solver!r})")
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
            self_indices=self_indices,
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
                        self_indices=self_indices,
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

    # --- Step 6: computational cost -----------------------------------------
    # Runs after all accuracy results, with its own random generator, so the
    # accuracy numbers are exactly what they would be without timing.
    solvers = [solver for solver in args.timing_solvers if pca_solver_available(solver)]
    skipped_solvers = sorted(set(args.timing_solvers) - set(solvers))
    if skipped_solvers:
        print(f"Skipping PCA solvers not supported by scikit-learn {sklearn.__version__}: {skipped_solvers}")
    if pca_solver != "full" and "full" in solvers:
        solvers.remove("full")
        print(f"Skipping the 'full' PCA solver: {len(doc_ids)} x {embedding_dimension} is too large for LAPACK")
    equal_accuracy: list[dict[str, object]] = []
    if not args.skip_timing:
        # Optionally pin the BLAS thread count so timings are comparable.
        limits = threadpool_limits(limits=args.threads) if args.threads else nullcontext()
        with limits:
            n_docs = len(doc_ids)
            bytes_per_value = doc_embeddings.dtype.itemsize  # 4 for float32
            # Per-query costs are measured on the first --timing-queries queries;
            # the cost per query does not depend on how many are timed, and this
            # keeps timing fast on datasets with thousands of queries.
            timing_queries = query_embeddings[: args.timing_queries]
            for row in results:
                count = int(row["components"])
                if row["run"] == "original":
                    costs = measure_original_costs(doc_embeddings, timing_queries, args.timing_repeats)
                elif row["run"] == "pca":
                    costs = measure_pca_costs(
                        doc_embeddings, timing_queries, count, solvers, pca_solver,
                        args.fit_timing_repeats, args.timing_repeats,
                    )
                else:
                    costs = measure_random_costs(
                        doc_embeddings, timing_queries, count, args.seed, args.timing_repeats
                    )
                row.update(costs)
                row.update({key: value for key, value in encoding_costs.items() if key.startswith("encode_s")})
                add_shared_costs(row, n_docs, bytes_per_value)
                print(
                    f"Cost {row['run']:8s} {count:4d}: fit={float(row['fit_s']):.5f}s; "
                    f"reduce_docs={float(row['reduce_docs_s']):.5f}s; "
                    f"online/query={float(row['online_s_per_query']) * 1e6:.1f}us; "
                    f"bytes/doc={row['bytes_per_doc']}"
                )
        equal_accuracy = equal_accuracy_summary(results, ACCURACY_TARGETS, len(doc_ids))
        for entry in equal_accuracy:
            n = entry.get("components", "not reached")
            print(f"Smallest n reaching {entry['target_relative_percent']:.0f}% ({entry['run']}): {n}")
            if entry["run"] == "random" and entry["break_even_queries_measured"] != "":
                print(
                    f"  PCA pays back its one-time cost after: "
                    f"{entry['break_even_queries_measured']} queries (measured), "
                    f"{entry['break_even_queries_flops']} queries (FLOP estimate)"
                )

    # --- Step 7: save outputs ------------------------------------------------
    results_path = args.output_dir / f"{dataset_name}_pca_results.csv"
    all_results_path = args.output_dir / f"{dataset_name}_all_results.csv"
    equal_accuracy_path = args.output_dir / f"{dataset_name}_equal_accuracy.csv"
    plot_path = args.output_dir / f"{dataset_name}_pca_analysis.png"
    cost_plot_path = args.output_dir / f"{dataset_name}_accuracy_vs_cost.png"
    metadata_path = args.output_dir / f"{dataset_name}_run_metadata.json"
    write_results(results_path, results)
    write_plot(plot_path, results, dataset_label)
    # The combined CSV is always written; its cost columns are blank with --skip-timing.
    write_csv(all_results_path, ALL_RESULTS_FIELDS, results)
    if not args.skip_timing:
        write_csv(
            equal_accuracy_path,
            [
                "target_relative_percent",
                "run",
                "components",
                "relative_performance_percent",
                "bytes_per_doc",
                "doc_vectors_bytes",
                "index_build_s",
                "online_s_per_query",
                "break_even_queries_measured",
                "break_even_queries_flops",
            ],
            equal_accuracy,
        )
        write_cost_plot(cost_plot_path, results, dataset_label)
    # Record the settings used, so each results folder documents how it was made.
    metadata = {
        "dataset": dataset_label,
        "dataset_source": str(args.dataset_dir if args.dataset_dir is not None else args.archive),
        "split": args.split,
        "model": args.model,
        "embedding_dimension": embedding_dimension,
        "corpus_documents": len(doc_ids),
        "evaluated_queries": len(query_ids),
        "pca_fit_data": "document embeddings only",
        "pca_solver": pca_solver,
        "query_transform": "same fitted PCA model, applied after fit",
        "query_source": f"{args.split}.all.queries" if args.dataset_dir is None else "queries.jsonl",
        "qrels_source": f"{args.split}.2-1-0.qrel" if args.dataset_dir is None else f"qrels/{args.split}.tsv",
        "query_batch": QUERY_BATCH,
        "ignore_identical_ids": f"{args.ignore_identical_ids} -> {'on' if ignore_identical else 'off'}; {excluded} queries had their own document excluded",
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
    if not args.skip_timing:
        metadata["timing"] = {
            "method": "time.perf_counter, 1 warm-up call, fastest of the timed calls",
            "repeats_per_step": args.timing_repeats,
            "repeats_per_pca_fit": args.fit_timing_repeats,
            "timed_queries": int(timing_queries.shape[0]),
            "pca_fit": "refit with n_components=n for each n (not the sliced fit used for accuracy)",
            "pca_solvers_timed": solvers,
            "fit_s_column_solver": pca_solver,
            "reduce_steps": "project or select dimensions, then L2-normalize",
            "search": "exhaustive dot product + top-10 selection over all queries, divided by query count",
            "random_removal": "one subset timed per n (cost does not depend on which dimensions)",
            "fit_peak_memory": "tracemalloc peak during one exact PCA fit",
            "threads_limit": args.threads,
            "encoding": encoding_costs,
            "equal_accuracy_targets_percent": ACCURACY_TARGETS,
            "environment": {
                "platform": platform.platform(),
                "processor": platform.processor() or platform.machine(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "blas_threadpools": [
                    {key: pool.get(key) for key in ("internal_api", "num_threads", "version")}
                    for pool in threadpool_info()
                ],
            },
        }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results: {results_path}")
    print(f"Saved combined accuracy + cost results: {all_results_path}")
    print(f"Saved plot: {plot_path}")
    if not args.skip_timing:
        print(f"Saved equal-accuracy summary: {equal_accuracy_path}")
        print(f"Saved accuracy vs. cost plot: {cost_plot_path}")
    print(f"Saved metadata: {metadata_path}")


# Run main() only when this file is executed directly (python3 run_nfcorpus_pca.py),
# not when it is imported from another script.
if __name__ == "__main__":
    main()
