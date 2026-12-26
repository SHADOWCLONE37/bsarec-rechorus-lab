"""核对提交的逐轮记录、汇总表，以及本地训练生成的排名。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    folder = Path(__file__).resolve().parent / "extended"
    cfg = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(folder / "runs.csv")
    stats = json.loads((folder / "data_stats.json").read_text(encoding="utf-8"))
    keys = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]
    assert set(runs.dataset) == set(stats)
    ranked = 0
    for dataset, group in runs.groupby("dataset"):
        expected = {(model, seed) for model in cfg["models"] for seed in cfg["seeds"]}
        assert set(zip(group.model, group.seed)) == expected and len(group) == len(expected)

    for _, run in runs.iterrows():
        tag = f"{run.dataset}-{run.model}-{run.seed}"
        log = json.loads((folder / (tag + ".json")).read_text(encoding="utf-8"))
        val = [r["NDCG@10"] for r in log["curve"]]
        assert len(val) == run.epochs_run <= cfg["epochs"], tag
        assert np.argmax(val) + 1 == run.best_epoch, tag
        np.testing.assert_allclose(max(val), run.dev_ndcg10)
        patience = cfg["patience"]
        if patience:
            best = 0
            for i, score in enumerate(val):
                if score > val[best]:
                    best = i
                if i - best == patience:
                    assert i + 1 == len(val), tag
                    break
            else:
                assert len(val) == cfg["epochs"], tag
        for key in keys:
            np.testing.assert_allclose(log["summary"][key], run[key])

        path = folder / (tag + ".npz")
        if path.exists():
            with np.load(path) as data:
                rank = data["rank"]
                assert len(rank) == stats[run.dataset]["eligible"]["test"]
                assert rank.min() >= 1 and rank.max() <= stats[run.dataset]["candidates"]
                for k in (5, 10):
                    hit = rank <= k
                    np.testing.assert_allclose(hit.mean(), run[f"HR@{k}"])
                    np.testing.assert_allclose((hit / np.log2(1 + rank)).mean(), run[f"NDCG@{k}"])
            ranked += 1
    means = pd.read_csv(folder / "summary" / "means.csv", index_col=[0, 1])
    pd.testing.assert_frame_equal(means, runs.groupby(["dataset", "model"])[keys].mean())
    print(f"Verified {len(runs)} logs, {ranked} local rank files and the summary table.")


if __name__ == "__main__":
    main()
