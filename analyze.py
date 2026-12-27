"""汇总测试结果，比较同一批用户在不同模型下的排名。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def paired_interval(users, differences, save_draws=None):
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
    if save_draws is not None:
        save_draws.extend(reps)
    return dict(delta=totals.sum() / counts.sum(), low=lo, high=hi, users=len(counts))


def grocery_history(folder):
    """每个用户在验证集、测试集各有一条记录。首条训练交互没有可用历史。"""
    train = pd.read_csv(folder / "train.csv", sep="\t", usecols=["user_id"])
    n = train.groupby("user_id").size().to_numpy()
    lengths = {"train": np.concatenate([np.arange(1, size) for size in n]),
               "dev": n, "test": n + 1}
    counts = {phase: np.bincount(x.clip(max=16), minlength=17)[1:]
              for phase, x in lengths.items()}
    return pd.DataFrame(counts, index=pd.Index(range(1, 17), name="length"))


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


def summarize(folder, out, framework):
    runs = pd.read_csv(folder / "runs.csv")
    metrics = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]
    out.mkdir(parents=True, exist_ok=True)
    if runs.duplicated(["dataset", "model", "seed"]).any():
        raise ValueError("同一实验出现重复运行记录")
    runs.groupby(["dataset", "model"])[metrics].mean().to_csv(out / "means.csv")
    intervals, groups, per_seed = [], [], []
    histograms, by_length, draws = [], [], {}
    pairs = [("BSARec", "SASRec"), ("BSARec", "BSARec-alpha0"),
             ("BSARec-length", "BSARec"), ("BSARec-length", "BSARec-quarter"),
             ("BSARec-CE", "SASRec-CE"),
             ("BSARec-CE", "BSARec"), ("SASRec-CE", "SASRec")]
    for dataset, group in runs.groupby("dataset"):
        scores = {}
        users = lengths = None
        seeds = sorted(group.seed.unique())
        for model in group.model.unique():
            values = []
            for seed in seeds:
                with np.load(folder / f"{dataset}-{model}-{seed}.npz") as data:
                    if users is None:
                        users, lengths = data["user"], data["length"]
                    elif not (np.array_equal(users, data["user"]) and
                              np.array_equal(lengths, data["length"])):
                        raise ValueError("配对记录顺序不一致")
                    ranks = data["rank"]
                    values.append((ranks <= 10) / np.log2(1 + ranks))
                    # 只发布各组的名次频数。第 11 名以后对四个指标的贡献均为零。
                    bins = np.digitize(lengths, [8, 16])
                    for i, label in enumerate(["1-7", "8-15", "16"]):
                        counts = np.bincount(ranks[bins == i].clip(max=11), minlength=12)
                        row = dict(dataset=dataset, model=model, seed=seed, length=label)
                        row.update({f"rank_{k}": counts[k] for k in range(1, 11)})
                        histograms.append(dict(**row, outside_top10=counts[11]))
                        if counts.sum():
                            by_length.append(dict(dataset=dataset, model=model, seed=seed,
                                                  length=label, ndcg=values[-1][bins == i].mean()))
            scores[model] = np.array(values)

        for left, right in pairs:
            if left not in scores or right not in scores:
                continue
            diff = scores[left] - scores[right]
            for seed, change in zip(seeds, diff.mean(axis=1)):
                per_seed.append(dict(dataset=dataset, model=left, reference=right,
                                     seed=seed, delta=change))
            samples = None
            if dataset == "Grocery_and_Gourmet_Food" and (left, right) in [
                    ("BSARec", "SASRec"), ("BSARec-CE", "SASRec-CE")]:
                samples = draws[left] = []
            stats = paired_interval(users, diff.mean(axis=0), samples)
            intervals.append(dict(dataset=dataset, model=left, reference=right, **stats))

        means = {model: values.mean(axis=0) for model, values in scores.items()}
        # 按窗口一半、窗口上限分组。组内对事件等权，种子取平均。
        for name, mask in [("1-7", lengths < 8), ("8-15", (lengths >= 8) & (lengths < 16)),
                           ("16", lengths == 16)]:
            if mask.any():
                row = dict(dataset=dataset, length=name, events=mask.sum(),
                           users=np.unique(users[mask]).size)
                row.update({model: v[mask].mean() for model, v in means.items()})
                groups.append(row)
        if framework and dataset == "Grocery_and_Gourmet_Food":
            dates = review_groups(framework / "data" / dataset, users, means)
            dates.to_csv(out / "review_dates.csv", index=False)
            grocery_history(framework / "data" / dataset).to_csv(out / "history_counts.csv")

    pd.DataFrame(histograms).to_csv(out / "rank_counts.csv", index=False)
    if draws:
        pd.DataFrame(draws).to_csv(out / "grocery_bootstrap.csv", index=False)
    table = pd.DataFrame(by_length).pivot(index=["dataset", "length", "seed"],
                                         columns="model", values="ndcg")
    if {"BSARec", "BSARec-length"}.issubset(table.columns):
        table["length_minus_fixed"] = table["BSARec-length"] - table["BSARec"]
    table.to_csv(out / "length_seeds.csv")
    pd.DataFrame(groups).to_csv(out / "lengths.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out / "seed_deltas.csv", index=False)
    pd.DataFrame(intervals).to_csv(out / "paired_ndcg10.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("extended"))
    parser.add_argument("--framework", type=Path)
    args = parser.parse_args()
    summarize(args.input, args.input / "summary", args.framework)
