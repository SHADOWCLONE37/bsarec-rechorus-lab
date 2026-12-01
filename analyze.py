"""Summarize complete runs and compute user-cluster paired bootstrap intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main", type=Path, default=Path("results"))
    p.add_argument("--ce", type=Path, default=Path("results_ce"))
    p.add_argument("--out", type=Path, default=Path("summary"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = pd.concat([pd.read_csv(folder / "runs.csv") for folder in [args.main, args.ce]], ignore_index=True)
    keys = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]
    runs.groupby(["dataset", "model"])[keys].mean().to_csv(args.out / "means.csv")
    intervals = []
    for dataset, group in runs.groupby("dataset"):
        for reference in ["GRU4Rec", "SASRec", "BSARec-alpha0", "BSARec-CE"]:
            differences = []
            for seed in sorted(group.seed.unique()):
                def load(label):
                    folder = args.ce if label == "BSARec-CE" else args.main
                    with np.load(folder / f"{dataset}-{label}-{seed}.npz") as f:
                        rank = f["rank"]
                        return f["user"], (rank <= 10) / np.log2(1 + rank)
                user, test = load("BSARec")
                user_ref, ref = load(reference)
                if not np.array_equal(user, user_ref):
                    raise ValueError("Paired rows differ")
                differences.append(test - ref)
            # Equal weight per event in both the estimate and the resampled statistic.
            _, index = np.unique(user, return_inverse=True)
            counts = np.bincount(index)
            totals = np.bincount(index, weights=np.mean(differences, axis=0))
            rng = np.random.default_rng(2026)
            reps = []
            for _ in range(2000):
                sample = rng.integers(len(counts), size=len(counts))
                reps.append(totals[sample].sum() / counts[sample].sum())
            lo, hi = np.quantile(reps, [.025, .975])
            intervals.append(dict(dataset=dataset, comparison="BSARec minus " + reference,
                                  delta=totals.sum()/counts.sum(), low=lo, high=hi, users=len(counts)))
    pd.DataFrame(intervals).to_csv(args.out / "paired_ndcg10.csv", index=False)


if __name__ == "__main__":
    main()

