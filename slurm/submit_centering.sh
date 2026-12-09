#!/bin/bash
# Optional: submit the centered vs. uncentered PCA comparison (run_centering.py)
# for each dataset. Separate from submit_all.sh; run it only if you want this
# analysis. Each dataset's embeddings must already be cached, so run it after
# that dataset's embed job has finished.
#
#   bash slurm/submit_centering.sh                 # every dataset in the table
#   bash slurm/submit_centering.sh nfcorpus quora  # only these
#
# Optional email when each job ends or fails:
#   MAIL_USER=you@example.com bash slurm/submit_centering.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm/logs

# Memory: the document embeddings plus two working copies of the same size
# (4 KB per document each). Time: about 22 nDCG evaluations, far fewer than
# the main analysis, which also runs random removal and timing.
#
# dataset           split  mem    time
CONFIG="
nfcorpus            test   8G     1:00:00
scifact             test   8G     1:00:00
arguana             test   8G     1:00:00
scidocs             test   8G     1:00:00
fiqa                test   16G    2:00:00
trec-covid          test   16G    2:00:00
webis-touche2020    test   32G    2:00:00
quora               test   32G    4:00:00
nq                  test   96G    12:00:00
dbpedia-entity      test   160G   12:00:00
hotpotqa            test   160G   12:00:00
fever               test   160G   12:00:00
climate-fever       test   160G   12:00:00
msmarco             dev    256G   1-00:00:00
"

MAIL_OPTS=()
if [[ -n "${MAIL_USER:-}" ]]; then
    MAIL_OPTS=(--mail-type=END,FAIL "--mail-user=$MAIL_USER")
fi

WANTED=("$@")
submitted=0
while read -r name split mem time_limit; do
    [[ -z "$name" ]] && continue
    if [[ ${#WANTED[@]} -gt 0 && ! " ${WANTED[*]} " =~ " $name " ]]; then
        continue
    fi
    if [[ ! -f "$name/corpus.jsonl" ]]; then
        echo "Skipping $name: $name/corpus.jsonl not found"
        continue
    fi
    if job_id=$(sbatch --parsable ${MAIL_OPTS[@]+"${MAIL_OPTS[@]}"} \
        --job-name="centering-$name" --time="$time_limit" --mem="$mem" \
        slurm/centering.sbatch "$name" --split "$split"); then
        echo "$name ($split split): centering job $job_id"
        submitted=$((submitted + 1))
    else
        echo "!! $name: centering job rejected (see the sbatch error above)"
    fi
done <<< "$CONFIG"

echo "Submitted $submitted dataset(s). Check progress with: squeue -u \$USER"
