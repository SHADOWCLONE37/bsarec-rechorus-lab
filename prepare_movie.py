"""按 ReChorus 的 Top-K 示例处理 MovieLens-1M。"""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"


def prepare(source, dest):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The file does not match the GroupLens ml-1m.zip used in the study.")
    with ZipFile(source) as archive, archive.open("ml-1m/ratings.dat") as ratings:
        data = pd.read_csv(ratings, sep="::", engine="python", header=None,
                           names=["user_id", "item_id", "rating", "time"])
    data = data.loc[data.rating >= 4, ["user_id", "item_id", "time"]].copy()
    # 删去冷门电影后，部分用户的正反馈数也会降到 5 以下，所以需要反复筛选。
    while True:
        keep = ((data.groupby("user_id").item_id.transform("size") >= 5) &
                (data.groupby("item_id").user_id.transform("size") >= 5))
        if keep.all():
            break
        data = data[keep].copy()
    data = data.sort_values("time", kind="stable")
    days = pd.to_datetime(data.time, unit="s", utc=True).dt.floor("D")
    days = (days - days.min()).dt.days
    train_end, dev_end = int(days.max() * .8), int(days.max() * .9)
    train = data[days <= train_end].copy()
    known = data.user_id.isin(train.user_id) & data.item_id.isin(train.item_id)
    dev = data[known & (days > train_end) & (days <= dev_end)].copy()
    test = data[known & (days > dev_end)].copy()
    for col in ["user_id", "item_id"]:
        ids = sorted(train[col].unique())
        mapping = dict(zip(ids, range(1, len(ids) + 1)))
        for frame in (train, dev, test):
            frame[col] = frame[col].map(mapping)
    # 评估时排除该用户在三个时段中给过高分的电影。
    seen = pd.concat([train, dev, test]).groupby("user_id").item_id.agg(set)
    universe = np.arange(1, train.item_id.max() + 1)
    dest.mkdir(parents=True, exist_ok=True)
    for seed, (phase, frame) in enumerate(zip(["train", "dev", "test"], [train, dev, test])):
        if phase != "train":
            rng = np.random.default_rng(seed)
            candidates = {}
            sampled = []
            for uid in frame.user_id:
                if uid not in candidates:
                    candidates[uid] = np.setdiff1d(universe, list(seen[uid]))
                sampled.append(rng.choice(candidates[uid], 99, replace=False).tolist())
            frame["neg_items"] = sampled
        frame.to_csv(dest / f"{phase}.csv", sep="\t", index=False)
        print(phase, len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.zip, args.output)

