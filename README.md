# PCA and Downstream Performance of Text Embeddings

## Overview

This project studies how reducing the dimensionality of text embeddings with principal component analysis (PCA) affects retrieval performance. It is inspired by [“Randomly Removing 50% of Dimensions in Text Embeddings has Minimal Impact on Retrieval and Classification Tasks”](https://arxiv.org/abs/2508.17744), which evaluates how performance changes when embedding dimensions are removed.

This project projects embeddings onto a variable number of principal components and, as a control, also keeps the same number of randomly chosen original embedding dimensions. The goal is to measure how retrieval performance changes as the number of retained dimensions decreases, and to compare the degradation under PCA with the degradation under random dimension removal and with the original embeddings.

### Relation to the reference paper's PCA experiment

The reference paper already includes a limited PCA comparison (Section 4, "Random Truncation vs PCA"). It fits scikit-learn PCA on 20k sentences from the all-nli dataset, rather than on each retrieval corpus, and evaluates a single setting that halves the embedding dimension. It compares that PCA projection with the average of ten random truncations at the same 50% reduction and reports aggregate relative performance (Table 2). For E5 (large) on BEIR, for example, random truncation retains 95.9% of the original performance and PCA retains 90.6%. The authors find random truncation "surprisingly close to PCA, even outperforming it in some cases."

This project extends that comparison in four ways:

- PCA is fit separately on each dataset's own document embeddings instead of a general-purpose sentence corpus.
- PCA and random dimension removal are compared across a full sweep of retained dimension counts (1024 down to 1) rather than only at 50%.
- Cumulative explained variance is recorded at each count, for both PCA and the random subsets, and compared with relative retrieval performance.
- The computational cost of each method (fitting, transforming, storage, and search) is measured alongside accuracy, to identify when each strategy is the better choice.

## Research questions

- How does retrieval performance vary with the number of retained principal components?
- How does retrieval performance with PCA-reduced embeddings compare with the original embeddings?
- Does keeping the first n principal components preserve retrieval performance better than keeping n random embedding dimensions?
- How much dimensionality reduction is possible before performance degrades substantially?
- How do the computational requirements of PCA and random dimension removal compare, and under what conditions (corpus size, query volume, corpus updates, compression target) is each strategy the better choice?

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

## Computational cost comparison

At the same number of retained dimensions *k*, PCA and random removal have identical storage and search costs: both produce an N × k document matrix, and each query is scored with a k-dimensional dot product against every document. The two methods differ only in the steps before search. The comparison therefore (1) breaks cost down by pipeline stage and (2) compares the methods at equal retrieval accuracy rather than at equal *k*.

### Cost by pipeline stage

Here N is the number of documents, d = 1024 is the original embedding dimension, and k is the number of retained dimensions.

| Stage | PCA | Random removal | Frequency |
|---|---|---|---|
| Encode text with E5 | same | same | per document / per query |
| Fit | SVD or eigendecomposition of the N × d document matrix, about O(N·d² + d³) with an exact solver | choose k indices, about O(k) | once per corpus |
| Reduce documents | (N × d) · (d × k) matrix multiply, O(N·d·k) | column selection, O(N·k) | at indexing time |
| Reduce each query | O(d·k) | O(k) | per query |
| Extra stored state | d × k projection matrix and a d-dimensional mean | k integer indices | — |
| Stored document vectors | N·k floats | N·k floats | — |
| Search per query (exhaustive) | O(N·k) | O(N·k) | per query |
| Corpus changes | may require refitting and re-projecting all documents | nothing | — |

Analytic FLOP and byte counts are reported because they do not depend on hardware. Measured timings back them up.

### Measurement plan

- Time the fit, the document transform, the query transform, and search separately with `time.perf_counter()`. Do one or two warm-up runs, repeat each step (for example, 20 times), and report the fastest run. Interference from other jobs on a shared machine can only add time, so the fastest run is the best estimate of a step's own cost; Python's `timeit` makes the same choice.
- Fix the number of threads (`OMP_NUM_THREADS` or `threadpoolctl`) and record the CPU, device, and BLAS library in the run metadata.
- Measure memory with `ndarray.nbytes` for stored vectors and with `resource.getrusage(...).ru_maxrss` for peak memory during the PCA fit.
- Also time E5 encoding. It is expected to take longer than every other step combined, and it is identical for both methods, so neither method reduces model inference cost.
- For the accuracy sweep, the script fits PCA once with all 1024 components and keeps the first *k*. A deployed system would fit with only *k* components, so the timing runs refit PCA with `n_components=k` at each *k*.
- `svd_solver="full"` is the slowest exact solver. The timing runs also report `"randomized"` (about O(N·d·k)), and `"covariance_eigh"` where available, so PCA is not judged only by its least efficient option.

### Showing when each method is better

All costs are measured on each full dataset; no corpus is subsampled or simulated. NFCorpus has only about 3,600 documents, so every step takes milliseconds there and per-query timings are noisy; the larger datasets in the planned expansion show the trade-offs more clearly. The analysis includes:

- **Equal-accuracy comparison (main result).** For target accuracy levels (for example, 95% and 90% relative nDCG@10), find the smallest *k* each method needs. If PCA reaches the target with a smaller *k*, it saves storage and search cost in proportion. Random removal has to make up the difference through its cheaper fit and transform steps.
- **Accuracy vs. cost plot.** Plot relative nDCG@10 against bytes per document and against search time per query, with one curve per method. Points toward the upper left are better.
- **Break-even analysis.** Model total cost as fit + N · reduce_doc + Q · (reduce_query + search(N, k)), where Q is the number of queries. PCA's one-time fit is spread over all queries, so solve for the query volume Q at which PCA's smaller *k* pays back its fit cost. Comparing this across datasets of different sizes shows how the trade-off changes with corpus size.

### Factors beyond compute

- Random removal does not depend on the data. It works for streaming or frequently updated corpora, needs no refitting when documents are added, and cannot overfit a small corpus.
- PCA needs the whole corpus, or a representative sample, before indexing, and refitting changes every stored vector.

### Expected outcome

PCA should be the better choice for large, mostly static corpora with high query volume and aggressive compression targets, where a smaller *k* at equal accuracy reduces storage and search cost. Random removal should be the better choice for small or frequently changing corpora, or for mild compression (around 50%), where the accuracy gap is small and PCA's fitting and refitting costs do not pay off.

## Results

Results and visualizations will be added here as experiments are run.

## Setup and usage

Install the Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

### Datasets

Each dataset is a folder in the standard [BEIR](https://github.com/beir-cellar/beir) layout, placed in the project root: `corpus.jsonl` (one `{"_id", "title", "text"}` object per line), `queries.jsonl` (one `{"_id", "text"}` object per line), and `qrels/test.tsv` (query ID, document ID, relevance grade). The folders used are the reference paper's 14 retrieval datasets: `msmarco`, `trec-covid`, `nfcorpus`, `fiqa`, `arguana`, `webis-touche2020`, `quora`, `dbpedia-entity`, `scidocs`, `fever`, `climate-fever`, `scifact`, `nq`, and `hotpotqa`. They are listed in `.gitignore` because they are large.

MS MARCO is evaluated on its dev split (`--split dev`, 6,980 queries), as in BEIR, MTEB, and the reference paper; its BEIR test split is the 43-query TREC DL 2019 set. Every other dataset uses its test split. `slurm/submit_all.sh` sets the split for each dataset.

### Running one dataset

```bash
python3 run_nfcorpus_pca.py --dataset-dir scifact
```

The first run downloads `intfloat/e5-large-v2` if it is not already cached. Document text is the title and body joined by a space, as in BEIR. Only queries with at least one positive relevance grade are evaluated, and grades of 0 or below are ignored. In ArguAna and Quora the queries are themselves corpus documents, so each query's own document is left out of its ranking (BEIR's "ignore identical IDs" rule); otherwise every query would retrieve itself. In other datasets, query and document IDs are unrelated numbers that sometimes coincide (all 6,980 MS MARCO dev queries, and some in FiQA, FEVER, and Climate-FEVER), so nothing is excluded there. `--ignore-identical-ids yes` or `no` overrides this. Five ArguAna judgments point to documents missing from BEIR's corpus; as in BEIR, they are kept, so those queries can never score. Queries are scored in batches of 256, so large datasets (up to millions of documents and thousands of queries) fit in memory.

Without `--dataset-dir`, the script reads the original NFCorpus `.tar.gz` from `NF_Corpus/nfcorpus.tar.gz` (`--archive` changes the path). Use `--device` to choose where E5 runs (for example `cuda`, `mps`, or `cpu`).

Outputs go to `results/<dataset>/` (change with `--output-dir`), each file prefixed with the dataset name:

- `<dataset>_pca_results.csv` — nDCG@10, relative performance, and cumulative explained variance for the original embeddings, each PCA component count (`run=pca`), and each random-removal count (`run=random`, with mean and standard deviation over the repeats).
- `<dataset>_pca_analysis.png` — relative retrieval performance and variance-retained plots, with PCA and random removal on the same axes.
- `<dataset>_all_results.csv` — every accuracy column above plus the computational cost of each run: storage (`bytes_per_doc`, `doc_vectors_bytes`, `extra_state_bytes`), one-time steps (`fit_s`, PCA fit time per solver, `fit_peak_memory_bytes`, `reduce_docs_s`, `index_build_s`), per-query steps (`reduce_query_s_per_query`, `search_score_s_per_query`, `search_topk_s_per_query`, `online_s_per_query`), analytic FLOP estimates, and E5 encoding time per document and per query.
- `<dataset>_equal_accuracy.csv` — for 99%, 95%, and 90% relative nDCG@10, the smallest evaluated n each method needs, that run's costs, and the break-even query count: the number of queries after which PCA's extra one-time cost (fit + reduce documents) is paid back by its cheaper per-query cost (reduce query + search). `break_even_queries_measured` uses the timings and `break_even_queries_flops` uses the analytic FLOP estimates; `0` means PCA is never more expensive and `never` means it never pays back. If random removal needs every dimension, nothing is removed, so it is costed as the original embeddings.
- `<dataset>_accuracy_vs_cost.png` — four panels.
  - Relative nDCG@10 against storage per document.
  - Relative nDCG@10 against the per-query time that depends on n: reducing the query plus scoring every document.
  - Relative nDCG@10 against one-time index build time.
  - A stacked bar chart that splits each query's total time into reducing the query, scoring, and selecting the top 10. Selecting the top 10 scans every document's score whatever n is, so it sets a floor that dimension reduction cannot lower. That is why total per-query time levels off below about 64 dimensions. At n = 1 the BLAS library uses a slower matrix-multiply path, so scoring can be slower than at n = 2.
- `<dataset>_encoding_timing.json` — E5 encoding time per document and per query, measured on a sample. Later runs reuse it (pass `--retime-encoding` to measure again), so encoding can be timed in a GPU job and the rest of the analysis run in a separate CPU job.
- `<dataset>_run_metadata.json` — model, split, evaluation settings, timing settings, and the machine and library versions.

PCA is fit only on the document embedding matrix. After fitting, the script transforms document and query embeddings with that same PCA model. It uses cosine similarity for ranking and the dataset's graded test qrels for nDCG@10. Random removal defaults to 10 subsets per count with seed 0. Change these with `--random-repeats` and `--seed`, or pass `--random-repeats 0` to skip random removal.

Timings are the fastest of repeated `time.perf_counter()` calls. For timing, PCA is refit with `n_components=n` at each n (the accuracy results still use one exact 1024-component fit, sliced). Fit time is reported for the `full`, `randomized`, and `covariance_eigh` solvers. `fit_s` and `index_build_s` use the exact solver named in the `fit_solver` column. That is `full` where it can run. scipy's `full` SVD cannot index a matrix with more than about 2.1 billion entries, which is about 2.1 million 1024-dimensional documents. NQ, DBPedia, HotpotQA, FEVER, Climate-FEVER, and MS MARCO are over that limit, so they use `covariance_eigh` for both the accuracy fit and `fit_s`, and their `full` timing is skipped. `covariance_eigh` is also exact: it eigendecomposes the 1024 × 1024 covariance matrix instead of the whole document matrix. Each reduce step includes renormalizing to unit length. Search time covers the query–document dot products and top-10 selection, divided by the number of queries; per-query steps are timed on the first `--timing-queries` queries (default 512), since the cost per query does not depend on how many are timed. Timing runs after the accuracy runs and uses its own random generator, so the accuracy results do not change. Cost options: `--skip-timing`, `--timing-repeats` (default 20), `--fit-timing-repeats` (default 3), `--timing-solvers`, `--timing-queries`, `--threads` (limit BLAS threads), and `--encoding-timing-samples` (default 128; 0 skips encoding timing and avoids loading the model).

Embeddings are cached as `.npy` files in `embedding_cache/`. Later runs load them and skip loading the model and encoding, which is the slow step. Each cache file name includes the dataset name and a hash of the model name and the exact input texts, so changing the model, split, or data creates a new cache file instead of reusing a stale one. Corpora larger than 100,000 documents are embedded in 100,000-document shards, each saved as it finishes, so an interrupted run resumes from the last finished shard. Pass `--embed-only` to stop after embedding (and encoding timing), `--refresh-cache` to recompute and overwrite the cached embeddings, `--no-cache` to neither read nor write them, or `--cache-dir` to store them elsewhere.

### Running everything on the BYU supercomputer

The full set is about 33 million documents. Embedding them with E5 on a laptop would take weeks, so the `slurm/` folder runs the experiment on the BYU Office of Research Computing (ORC) cluster. Each dataset runs as two jobs: a GPU job that embeds and caches (`slurm/embed.sbatch`), then a CPU-only job that runs the accuracy sweep and cost measurements (`slurm/analyze.sbatch`). The second job starts automatically once the first succeeds, and datasets run in parallel. Keeping the analysis on CPU-only jobs avoids holding a GPU for hours of CPU work and keeps the cost measurements on comparable hardware.

1. **Get an account.** Request an ORC account at [rc.byu.edu](https://rc.byu.edu); students need a faculty sponsor.
2. **Copy the project to the cluster** from the laptop (replace `NETID`). This leaves out local caches and git and editor folders:

   ```bash
   rsync -av --progress \
     --exclude embedding_cache --exclude results \
     --exclude .git --exclude .obsidian --exclude __pycache__ --exclude .DS_Store \
     ./ NETID@ssh.rc.byu.edu:~/ling581/
   ```

   Leaving out `embedding_cache` makes the cluster re-embed NFCorpus too, so every dataset's embeddings and timings come from the same hardware. The datasets are about 17 GB; the embeddings will add about 135 GB (4 GB per million documents), plus about 6 GB for the Python environment and model. Check your storage quota on ORC and, if home space is too small, put the project in your larger storage area instead.
3. **Set up the environment once** on the login node. This creates the `pca-retrieval` conda environment and downloads the model into `.hf_cache/`, because compute nodes may not have internet access:

   ```bash
   cd ~/ling581
   bash slurm/setup_env.sh
   ```

4. **Submit the jobs.** Test with a small dataset first, then submit the rest:

   ```bash
   bash slurm/submit_all.sh scifact          # one small dataset as a test
   bash slurm/submit_all.sh                  # all datasets in the table
   MAIL_USER=NETID@byu.edu bash slurm/submit_all.sh   # optional: email when each job ends or fails
   ```

   ORC has several GPU types, from older Tesla P100s to newer cards. `setup_env.sh` installs the PyTorch build for CUDA 12.6, which runs on all of them (the default build no longer supports P100s), and each embed job checks that PyTorch can actually run on its GPU before embedding. Encoding time depends on the GPU, so to keep encoding timings comparable across datasets, set `GPU_TYPE` to pin one type (list them with `sinfo -o "%G" | sort -u`), for example `GPU_TYPE=a100 bash slurm/submit_all.sh`. The GPU model is recorded in each dataset's `_encoding_timing.json`.

   The time and memory for each dataset are set in the table at the top of `slurm/submit_all.sh`. The datasets with millions of documents (`nq`, `dbpedia-entity`, `hotpotqa`, `fever`, `climate-fever`, and `msmarco` at 8.8 million) request 160–256 GB of memory, up to three days, and fewer timing repeats. ORC accepted those requests, but rejected a GPU job that asked for 2 days and 128 GB. `EXCLUSIVE=1 bash slurm/submit_all.sh` gives each analysis job a whole node, so other people's jobs can't slow down the timing measurements. It gives the cleanest timings, but jobs may wait longer in the queue. To rerun only the analysis for datasets whose embeddings are already cached, use `ANALYZE_ONLY=1 bash slurm/submit_all.sh DATASET ...`. That submits just the CPU job, with no GPU job to wait for. If a large dataset's embed job reaches its 1-day limit, its analyze job never starts; run `bash slurm/submit_all.sh DATASET` again and embedding resumes from the last finished 100,000-document shard.
5. **Log out.** The jobs keep running. Check them later with `squeue -u $USER`; logs are in `slurm/logs/`.
6. **Copy the results back** to the laptop:

   ```bash
   rsync -av NETID@ssh.rc.byu.edu:~/ling581/results/ ./results/
   ```

If an embed job hits its time limit, its analyze job never starts (it stays pending with reason `DependencyNeverSatisfied`). Cancel it with `scancel JOBID` and run `bash slurm/submit_all.sh DATASET` again; embedding resumes from the last finished shard. If an analyze job runs out of memory or time, raise that dataset's values in the table and resubmit; the cached embeddings are reused.

### When PCA becomes cheaper: break-even plots

`plot_break_even.py` reads the `_all_results.csv` files already in `results/` and makes no new measurements, so it runs in seconds on a laptop:

```bash
python plot_break_even.py                     # every dataset in results/
python plot_break_even.py --datasets fiqa nq  # only these
```

For each accuracy target, each method uses the smallest tested n that reaches it. Each method's total cost for Q queries is then its one-time cost (fit plus reducing every document) plus Q times its per-query cost (reducing the query plus searching). The script makes these files:
- `results/break_even_map_measured.png` and `results/break_even_map_flops.png`: decision maps with one panel per dataset, ordered by corpus size. The x-axis is the accuracy target, the y-axis is the total number of queries, and each region shows which method has the lower total cost. The black line is the break-even point, and gray marks accuracy PCA never reaches. The boundary changes in steps because only n = 1024, 512, ..., 1 were tested.
- `results/<dataset>/<dataset>_cumulative_cost.png`: PCA's total cost divided by random removal's, against the number of queries, at the 99, 95, and 90% targets. Change the targets with `--targets`. The curve starts high because of PCA's fit, crosses 1 at break-even, and levels off at the ratio of the two methods' per-query costs.
- `results/break_even_summary.csv`: for every dataset and every whole-number target from 50 to 99%, the n each method needs, both methods' costs, and the break-even point from measured times and from FLOPs.

Measured break-even uses one shared top-10 selection time per dataset, the fastest one measured. Selecting the 10 best of N scores is the same operation for both methods. On corpora of millions of documents, though, its measured time varied about 15× between runs, because each batch allocates a temporary array of several GB. That shared time cancels out of the break-even point.

The FLOP maps count arithmetic only, so copying the kept columns for random removal counts as free. On the large datasets that copy took longer than PCA's fit and projection, so the measured maps can show PCA cheaper from the first query where the FLOP maps do not.

### Optional: separating centering from dimension removal

Standard PCA subtracts the mean document vector before projecting. That shift alone changes cosine similarities, so PCA can score above or below the original embeddings even with all 1024 components kept. Depending on the dataset, it can go either way: from 87.7% on NFCorpus to 104.1% on Touché-2020.

`run_centering.py` is a separate, optional script that separates the two effects. For each n, it compares two versions of PCA:
- **Centered PCA:** standard PCA, the same projection the main script uses.
- **Uncentered PCA:** the top n eigenvectors of the documents' second-moment matrix XᵀX / N, with no mean subtracted. With all components kept it is a pure rotation, so it scores exactly 100%.

The gap between the two at each n is the effect of centering. The gap between uncentered PCA and 100% is the effect of removing dimensions alone. Both versions are fit on document embeddings only. The script measures only accuracy, since the two methods cost the same apart from one vector subtraction.

The script needs the dataset's cached embeddings and does not load the model:

```bash
python run_centering.py --dataset-dir nfcorpus           # one dataset, locally
bash slurm/submit_centering.sh                           # all datasets on the cluster
bash slurm/submit_centering.sh nfcorpus quora            # only these
```

It writes three files to `results/<dataset>/`:
- `<dataset>_centering.csv`: nDCG@10 for each method and n, with `centering_effect` rows giving centered minus uncentered in percentage points.
- `<dataset>_centering.png`: both curves with the main run's random removal for reference, plus a bar chart of the centering effect.
- `<dataset>_centering.json`: the lengths of the document and query mean vectors, and the cosine between them. These show how strongly the embeddings share a common direction and how far the queries sit from the document mean.

## Reference

Takeshita, Sotaro, Yurina Takeshita, Daniel Ruffinelli, and Simone Paolo Ponzetto. [“Randomly Removing 50% of Dimensions in Text Embeddings has Minimal Impact on Retrieval and Classification Tasks.”](https://arxiv.org/abs/2508.17744) arXiv:2508.17744, 2025.
