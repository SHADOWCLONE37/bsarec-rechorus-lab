"""核对提交的逐轮记录、汇总表，以及本地训练生成的排名。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def check_groups(folder, runs, stats):
    """用分组名次计数复算四个指标，不依赖原数据或逐人排名。"""
    summary = folder / "summary"
    counts = pd.read_csv(summary / "rank_counts.csv")
    keys = ["dataset", "model", "seed"]
    assert not counts.duplicated(keys + ["length"]).any()
    freq = counts[[f"rank_{r}" for r in range(1, 11)] + ["outside_top10"]].to_numpy()
    assert np.issubdtype(freq.dtype, np.integer) and freq.min() >= 0
    counts["events"] = freq.sum(axis=1)
    metrics = []
    for k in (5, 10):
        counts[f"HR@{k}"] = freq[:, :k].sum(axis=1)
        counts[f"NDCG@{k}"] = freq[:, :k] @ (1 / np.log2(np.arange(2, k + 2)))
        metrics.extend([f"HR@{k}", f"NDCG@{k}"])
    totals = counts.groupby(keys)[metrics + ["events"]].sum()
    recomputed = totals[metrics].div(totals.events, axis=0)
    pd.testing.assert_frame_equal(recomputed, runs.set_index(keys)[metrics].sort_index())

    groups = ["dataset", "length"]
    scores = counts.pivot(index=groups + ["seed"], columns="model", values="NDCG@10")
    events = counts.groupby(groups).events
    assert events.nunique().eq(1).all() and not scores.isna().any().any()
    scores = scores.div(events.first(), axis=0)
    report = pd.read_csv(summary / "lengths.csv", index_col=groups).sort_index()
    pd.testing.assert_series_equal(events.first(), report.events)
    for dataset, data in stats.items():
        assert report.loc[dataset].events.sum() == data["eligible"]["test"]
    pd.testing.assert_frame_equal(scores.groupby(level=groups).mean(), report[scores.columns],
                                  check_names=False)
    scores["length_minus_fixed"] = scores["BSARec-length"] - scores["BSARec"]
    saved = pd.read_csv(summary / "length_seeds.csv", index_col=groups + ["seed"])
    pd.testing.assert_frame_equal(scores, saved.sort_index(), check_names=False)

    grocery = "Grocery_and_Gourmet_Food"
    history = pd.read_csv(summary / "history_counts.csv", index_col="length")
    assert history.sum().to_dict() == stats[grocery]["eligible"]
    alpha = history.mul(history.index, axis=0).sum() / history.sum() / 32
    np.testing.assert_allclose(alpha["test"] * 32, stats[grocery]["mean_test_window"])
    print("Grocery mean weights:", alpha.round(4).to_dict())
    print("Dynamic minus fixed (0.5), NDCG@10:")
    changes = scores.loc[grocery, "length_minus_fixed"].unstack().loc[["1-7", "8-15", "16"]]
    changes["mean"] = changes.mean(axis=1)
    print(changes.round(5))

    # 报告中的两个区间来自用户重采样。这里只检查每次抽样的均值及其分位数。
    draws = pd.read_csv(summary / "grocery_bootstrap.csv")
    assert draws.shape == (2000, 2)
    intervals = pd.read_csv(summary / "paired_ndcg10.csv").set_index(["dataset", "model", "reference"])
    for model, ref in [("BSARec", "SASRec"), ("BSARec-CE", "SASRec-CE")]:
        row = intervals.loc[(grocery, model, ref)]
        mean = recomputed.loc[grocery, "NDCG@10"].groupby("model").mean()
        np.testing.assert_allclose(mean[model] - mean[ref], row.delta)
        np.testing.assert_allclose(np.quantile(draws[model], [.025, .975]), row[["low", "high"]])
        print(model, "minus", ref, "95%:", row[["low", "high"]].round(4).tolist())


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
    check_groups(folder, runs, stats)
    print(f"Verified {len(runs)} runs using logs and grouped rank counts.")
    if ranked:
        print(f"Also verified {ranked} local rank files.")


if __name__ == "__main__":
    main()
