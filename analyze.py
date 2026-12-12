"""汇总测试结果，比较同一批用户在不同模型下的排名。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_scores(folder, dataset, model, seed):
    with np.load(folder / f"{dataset}-{model}-{seed}.npz") as data:
        rank = data["rank"]
        return data["user"], (rank <= 10) / np.log2(1 + rank)


def paired_interval(users, differences):
    # 一名用户可能有多条电影评分。抽到该用户时，保留他的全部测试记录。
    _, index = np.unique(users, return_inverse=True)
    counts = np.bincount(index)
    totals = np.bincount(index, weights=differences)
    rng = np.random.default_rng(2026)
    reps = []
    for _ in range(2000):
        sample = rng.integers(len(counts), size=len(counts))
        reps.append(totals[sample].sum() / counts[sample].sum())
    lo, hi = np.quantile(reps, [.025, .975])
    return dict(delta=totals.sum() / counts.sum(), low=lo, high=hi, users=len(counts))


def review_groups(folder, users, scores):
    # Grocery 给每人留出一条验证记录和一条测试记录，按用户 ID 与名次文件对齐。
    def days(phase):
        df = pd.read_csv(folder / f"{phase}.csv", sep="\t", usecols=["user_id", "time"])
        return df.set_index("user_id", verify_integrity=True).loc[users, "time"].to_numpy() // 86400

    same_day = days("dev") == days("test")
    rows = []
    for name, mask in [("same_day", same_day), ("different_days", ~same_day)]:
        row = dict(group=name, users=mask.sum())
        for model, values in scores.items():
            row[model] = values[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main", type=Path, default=Path("results"))
    p.add_argument("--ce", type=Path, default=Path("results_ce"))
    p.add_argument("--out", type=Path, default=Path("summary"))
    p.add_argument("--framework", type=Path, help="提供 ReChorus 路径时，另做食品评论日期分组")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = pd.concat([pd.read_csv(folder / "runs.csv") for folder in [args.main, args.ce]])
    keys = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]
    runs.groupby(["dataset", "model"])[keys].mean().to_csv(args.out / "means.csv")
    intervals = []
    for dataset, group in runs.groupby("dataset"):
        scores = {}
        users = None
        for model in group.model.unique():
            folder = args.ce if model == "BSARec-CE" else args.main
            values = []
            for seed in sorted(group.seed.unique()):
                uid, ndcg = read_scores(folder, dataset, model, seed)
                if users is None:
                    users = uid
                elif not np.array_equal(users, uid):
                    raise ValueError("测试用户顺序不一致")
                values.append(ndcg)
            scores[model] = np.array(values)

        for ref in ["GRU4Rec", "SASRec", "BSARec-alpha0", "BSARec-CE"]:
            # 先在每条测试记录上对两个种子的差值取平均，再按用户重采样。
            diff = (scores["BSARec"] - scores[ref]).mean(axis=0)
            intervals.append(dict(dataset=dataset, comparison="BSARec minus " + ref,
                                  **paired_interval(users, diff)))

        if args.framework and dataset == "Grocery_and_Gourmet_Food":
            means = {model: values.mean(axis=0) for model, values in scores.items()}
            groups = review_groups(args.framework / "data" / dataset, users, means)
            groups.to_csv(args.out / "review_dates.csv", index=False)

    pd.DataFrame(intervals).to_csv(args.out / "paired_ndcg10.csv", index=False)


if __name__ == "__main__":
    main()
