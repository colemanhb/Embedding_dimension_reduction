# PCA and Downstream Performance of Text Embeddings

## Overview

This project studies how reducing the dimensionality of text embeddings with principal component analysis (PCA) affects retrieval performance. It is inspired by [“Randomly Removing 50% of Dimensions in Text Embeddings has Minimal Impact on Retrieval and Classification Tasks”](https://arxiv.org/abs/2508.17744), which evaluates how performance changes when embedding dimensions are removed.

This project projects embeddings onto a variable number of principal components and, as a control, also keeps the same number of randomly chosen original embedding dimensions. The goal is to measure how retrieval performance changes as the number of retained dimensions decreases, and to compare the degradation under PCA with the degradation under random dimension removal and with the original embeddings.

### Relation to the reference paper's PCA experiment

The reference paper already includes a limited PCA comparison (Section 4, "Random Truncation vs PCA"). It fits scikit-learn PCA on 20k sentences from the all-nli dataset, rather than on each retrieval corpus, and evaluates a single setting that halves the embedding dimension. It compares that PCA projection with the average of ten random truncations at the same 50% reduction and reports aggregate relative performance (Table 2). For E5 (large) on BEIR, for example, random truncation retains 95.9% of the original performance and PCA retains 90.6%. The authors find random truncation "surprisingly close to PCA, even outperforming it in some cases."

This project extends that comparison in three ways:

- PCA is fit separately on each dataset's own document embeddings instead of a general-purpose sentence corpus.
- PCA and random dimension removal are compared across a full sweep of retained dimension counts (1024 down to 1) rather than only at 50%.
- Cumulative explained variance is recorded at each count, for both PCA and the random subsets, and compared with relative retrieval performance.

## Research questions

- How does retrieval performance vary with the number of retained principal components?
- How does retrieval performance with PCA-reduced embeddings compare with the original embeddings?
- Does keeping the first n principal components preserve retrieval performance better than keeping n random embedding dimensions?
- How much dimensionality reduction is possible before performance degrades substantially?

## Planned approach

1. Generate or load text embeddings for the selected model and retrieval datasets.
2. For each dataset, fit PCA on the database item embeddings. Apply the same fitted PCA transformation to both database items and queries at each component count.
3. Rank database items for each query by cosine similarity using the original embeddings and PCA-reduced embeddings.
4. Measure retrieval quality with nDCG@10, report results for each dataset and an average across datasets, and plot performance against retained component count.
5. Also report relative performance, calculated for each dataset as `100 × (PCA nDCG@10 / original-embedding nDCG@10)`, and summarize it across datasets.
6. Record cumulative explained variance for each PCA component count and compare it with relative retrieval performance.
7. As a control, for each count n, keep n randomly chosen original embedding dimensions (the same dimensions for documents and queries), repeat with 10 different random subsets, and report the mean and standard deviation of nDCG@10 and relative performance. Also record the share of document-embedding variance that falls in the kept dimensions, for comparison with PCA's explained variance.

The initial end-to-end pilot will use **NFCorpus**, a biomedical retrieval dataset with 323 queries and about 3,600 documents. Once the pipeline works, the planned expansion is to the reference paper's full retrieval set: MS MARCO, TREC-COVID, NFCorpus, FiQA-2018, ArguAna, Touche-2020, Quora, DBPedia, SCIDOCS, FEVER, Climate-FEVER, SciFact, Natural Questions, and HotpotQA. This project compares PCA-reduced embeddings with both the original embeddings and random dimension removal.

The initial study will use **E5 (large)** (`intfloat/e5-large-v2`), one of the models evaluated in the reference paper. The reference paper does not specify which E5 (large) checkpoint it uses; this project uses the more recent `e5-large-v2`, so absolute scores may differ from the paper's. It produces 1024-dimensional embeddings. Following the model's retrieval instructions, queries use the `query: ` prefix and database items use the `passage: ` prefix. PCA will be fit separately for each dataset using that dataset's database item embeddings. For every component count, the same fitted PCA transformation will be applied to both database item embeddings and query embeddings. Retrieval ranks items by cosine similarity and is evaluated with nDCG@10. Results will be reported per dataset and averaged across datasets. Relative performance is calculated per dataset as PCA nDCG@10 divided by the original-embedding baseline nDCG@10, multiplied by 100; these relative scores will also be summarized across datasets. Cumulative explained variance will also be recorded at each component count. The unprojected 1024-dimensional embeddings provide the original-model baseline; PCA runs will retain 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, and 1 component, and random-removal runs will keep the same numbers of original dimensions, averaged over 10 random subsets per count (seeded for reproducibility).

## Results

Results and visualizations will be added here as experiments are run.

## Setup and usage

Install the Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the NFCorpus test-split analysis (the default archive path matches this repository layout):

```bash
python3 run_nfcorpus_pca.py
```

The first run downloads `intfloat/e5-large-v2` if it is not already cached. The script reads the original NFCorpus `.tar.gz` directly. It combines and deduplicates the train/dev/test document files to form the retrieval corpus, evaluates test queries with test relevance judgments, and writes:

- `results/nfcorpus/nfcorpus_pca_results.csv` — nDCG@10, relative performance, and cumulative explained variance for the original embeddings, each PCA component count (`run=pca`), and each random-removal count (`run=random`, with mean and standard deviation over the repeats).
- `results/nfcorpus/nfcorpus_pca_analysis.png` — relative retrieval performance and variance-retained plots, with PCA and random removal on the same axes.

Embeddings are cached as `.npy` files in `embedding_cache/` after the first run. Later runs load them and skip loading the model and encoding, which is the slow step. Each cache file name includes a hash of the model name and the exact input texts, so changing the model, split, or data creates a new cache file instead of reusing a stale one. Pass `--refresh-cache` to recompute and overwrite the cached embeddings, `--no-cache` to neither read nor write them, or `--cache-dir` to store them elsewhere. Delete `embedding_cache/` to free the disk space.

Random removal defaults to 10 subsets per count with seed 0. Change these with `--random-repeats` and `--seed`, or pass `--random-repeats 0` to skip random removal.
- `results/nfcorpus/nfcorpus_run_metadata.json` — model, split, and evaluation settings.

PCA is fit only on the document embedding matrix. After fitting, the script transforms document and query embeddings with that same PCA model. It uses cosine similarity for ranking and the NFCorpus graded test qrels for nDCG@10.

To specify a different archive location or device:

```bash
python3 run_nfcorpus_pca.py --archive /path/to/nfcorpus.tar.gz --device mps
```

## Reference

Takeshita, Sotaro, Yurina Takeshita, Daniel Ruffinelli, and Simone Paolo Ponzetto. [“Randomly Removing 50% of Dimensions in Text Embeddings has Minimal Impact on Retrieval and Classification Tasks.”](https://arxiv.org/abs/2508.17744) arXiv:2508.17744, 2025.
