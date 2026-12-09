"""Score whether uncentered PCA helps or hurts compared with standard (centered) PCA.

Reads results/<dataset>/<dataset>_centering.csv (written by run_centering.py) and
writes results/centering_score.csv.

The score at each n is uncentered PCA's relative nDCG@10 minus centered PCA's,
in percentage points: positive means dropping the centering step helps, negative
means it hurts. n = 1024 is left out of the score, because there uncentered PCA
is a pure rotation and always scores exactly 100%, so that point measures what
centering does to the full embeddings rather than how well each method compresses.

    python score_centering.py
"""

import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TIE = 0.05  # differences smaller than this many points count as ties


def main() -> None:
    rows = []
    for path in sorted(RESULTS_DIR.glob("*/*_centering.csv")):
        dataset = path.name.removesuffix("_centering.csv")
        with path.open(encoding="utf-8") as handle:
            # The CSV stores centered minus uncentered; flip it so positive = uncentered better.
            effect = {
                int(row["components"]): -float(row["relative_performance_percent"])
                for row in csv.DictReader(handle)
                if row["run"] == "centering_effect"
            }
        scored = [value for n, value in effect.items() if n < 1024]
        if not scored:
            continue
        rows.append({
            "dataset": dataset,
            "score": sum(scored) / len(scored),
            "helps": sum(value > TIE for value in scored),
            "hurts": sum(value < -TIE for value in scored),
            "ties": sum(abs(value) <= TIE for value in scored),
            "best_n": max(effect, key=lambda n: effect[n] if n < 1024 else float("-inf")),
            "worst_n": min(effect, key=lambda n: effect[n] if n < 1024 else float("inf")),
            "at_1024": effect.get(1024, ""),
        })
    if not rows:
        raise SystemExit(f"No *_centering.csv files under {RESULTS_DIR}; run run_centering.py first.")

    rows.sort(key=lambda row: row["score"], reverse=True)
    overall = sum(row["score"] for row in rows) / len(rows)
    helps = sum(row["score"] > TIE for row in rows)
    hurts = sum(row["score"] < -TIE for row in rows)

    out = RESULTS_DIR / "centering_score.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"dataset": "OVERALL (mean of datasets)", "score": overall,
                         "helps": helps, "hurts": hurts, "ties": len(rows) - helps - hurts})

    print(f"{'dataset':18}{'score':>8}{'helps':>7}{'hurts':>7}{'ties':>6}{'best n':>8}{'worst n':>9}")
    for row in rows:
        print(f"{row['dataset']:18}{row['score']:+8.2f}{row['helps']:7d}{row['hurts']:7d}{row['ties']:6d}"
              f"{row['best_n']:8d}{row['worst_n']:9d}")
    print(f"\nOverall score: {overall:+.2f} points "
          f"(uncentered helps on {helps} datasets, hurts on {hurts}, of {len(rows)})")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
