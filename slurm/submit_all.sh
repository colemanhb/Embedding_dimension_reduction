#!/bin/bash
# Submit the embed (GPU) and analyze (CPU) jobs for each dataset. Run from a
# login node after slurm/setup_env.sh:
#
#   bash slurm/submit_all.sh                 # every dataset in the table
#   bash slurm/submit_all.sh scifact fever   # only these
#
# Each dataset's analyze job waits for its own embed job and starts only if
# that job succeeded, so datasets run in parallel and independently.
#
# Optional email when each job ends or fails:
#   MAIL_USER=you@example.com bash slurm/submit_all.sh
#
# Optional GPU type for the embed jobs (default: any available GPU). Encoding
# time depends on the GPU, so pinning one type keeps the encoding timings
# comparable across datasets; list the types with: sinfo -o "%G" | sort -u
#   GPU_TYPE=a100 bash slurm/submit_all.sh
#
# Optional: give each analyze job a whole node to itself, so other people's
# jobs cannot slow down the timing measurements. Gives the cleanest timings,
# but jobs may wait longer in the queue for a free node:
#   EXCLUSIVE=1 bash slurm/submit_all.sh
#
# Rerun only the analysis, for datasets whose embeddings are already cached
# (no GPU job, no waiting):
#   ANALYZE_ONLY=1 bash slurm/submit_all.sh nq fever
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs

# Per-dataset settings. The split is the qrels file evaluated: BEIR and MTEB
# (and so the reference paper) report MS MARCO on dev, because its test split
# has only 43 queries; every other dataset uses test. Memory and time are
# estimates from the corpus size (documents x 1024 floats = 4 KB per document).
# The largest requests (1 day and 96G for a GPU job, 3 days and 256G for a CPU
# job) are known to be accepted on ORC with a normal account; a GPU job asking
# for 2 days and 128G was rejected. Embed jobs resume from their last finished shard, so a
# corpus that needs more than a day just needs its embed job submitted again.
#
# dataset           split  embed time  embed mem  analyze mem  analyze time  extra analyze options
CONFIG="
nfcorpus            test   1:00:00     16G        16G          6:00:00
scifact             test   1:00:00     16G        16G          6:00:00
arguana             test   1:00:00     16G        16G          6:00:00
scidocs             test   2:00:00     16G        32G          12:00:00
fiqa                test   2:00:00     16G        32G          12:00:00
trec-covid          test   6:00:00     32G        32G          1-00:00:00
webis-touche2020    test   8:00:00     32G        64G          1-00:00:00
quora               test   4:00:00     32G        64G          2-00:00:00
nq                  test   16:00:00    64G        160G         3-00:00:00    --timing-repeats 5 --fit-timing-repeats 1
dbpedia-entity      test   1-00:00:00  96G        256G         3-00:00:00    --timing-repeats 5 --fit-timing-repeats 1
hotpotqa            test   1-00:00:00  96G        256G         3-00:00:00    --timing-repeats 5 --fit-timing-repeats 1
fever               test   1-00:00:00  96G        256G         3-00:00:00    --timing-repeats 5 --fit-timing-repeats 1
climate-fever       test   1-00:00:00  96G        256G         3-00:00:00    --timing-repeats 5 --fit-timing-repeats 1
msmarco             dev    1-00:00:00  96G        256G         3-00:00:00    --timing-repeats 5 --fit-timing-repeats 1
"

MAIL_OPTS=()
if [[ -n "${MAIL_USER:-}" ]]; then
    MAIL_OPTS=(--mail-type=END,FAIL "--mail-user=$MAIL_USER")
fi
GPU_OPTS=()
ANALYZE_OPTS=()
if [[ -n "${EXCLUSIVE:-}" ]]; then
    ANALYZE_OPTS=(--exclusive)
fi
if [[ -n "${GPU_TYPE:-}" ]]; then
    GPU_OPTS=("--gpus=$GPU_TYPE:1")
fi

WANTED=("$@")
submitted=0
while read -r name split embed_time embed_mem analyze_mem analyze_time extra; do
    [[ -z "$name" ]] && continue
    if [[ ${#WANTED[@]} -gt 0 && ! " ${WANTED[*]} " =~ " $name " ]]; then
        continue
    fi
    if [[ ! -f "$name/corpus.jsonl" ]]; then
        echo "Skipping $name: $name/corpus.jsonl not found"
        continue
    fi
    if [[ -n "${ANALYZE_ONLY:-}" ]]; then
        # shellcheck disable=SC2086
        if analyze_id=$(sbatch --parsable ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"} ${ANALYZE_OPTS[@]+"${ANALYZE_OPTS[@]}"} \
            --job-name="analyze-$name" --time="$analyze_time" --mem="$analyze_mem" \
            slurm/analyze.sbatch "$name" --split "$split" $extra); then
            echo "$name ($split split): analyze job $analyze_id"
            submitted=$((submitted + 1))
        else
            echo "!! $name: analyze job rejected (see the sbatch error above)"
        fi
        continue
    fi
    # A rejected job is reported and skipped so the other datasets still go in.
    if ! embed_id=$(sbatch --parsable ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"} ${GPU_OPTS[@]+"${GPU_OPTS[@]}"} \
        --job-name="embed-$name" --time="$embed_time" --mem="$embed_mem" \
        slurm/embed.sbatch "$name" "$split"); then
        echo "!! $name: embed job rejected (see the sbatch error above); nothing submitted for $name"
        continue
    fi
    # $extra is intentionally unquoted so it splits into separate options.
    # shellcheck disable=SC2086
    if ! analyze_id=$(sbatch --parsable ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"} ${ANALYZE_OPTS[@]+"${ANALYZE_OPTS[@]}"} \
        --dependency="afterok:$embed_id" \
        --job-name="analyze-$name" --time="$analyze_time" --mem="$analyze_mem" \
        slurm/analyze.sbatch "$name" --split "$split" $extra); then
        echo "!! $name: analyze job rejected; cancelling embed job $embed_id"
        scancel "$embed_id" || true
        continue
    fi
    echo "$name ($split split): embed job $embed_id, analyze job $analyze_id (starts after $embed_id succeeds)"
    submitted=$((submitted + 1))
done <<< "$CONFIG"

echo "Submitted $submitted dataset(s). Check progress with: squeue -u \$USER"
