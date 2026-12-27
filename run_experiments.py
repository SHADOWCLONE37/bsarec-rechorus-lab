"""在相同的训练样本上比较 BSARec、GRU4Rec 和 SASRec。"""
import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
MODELS = ["GRU4Rec", "SASRec", "BSARec", "BSARec-alpha0", "BSARec-length",
          "SASRec-CE", "BSARec-CE", "BSARec-quarter"]


def make_arrays(reader, phase, window):
    df = reader.data_df[phase].query("position > 0").reset_index(drop=True)
    history = np.zeros((len(df), window), dtype=np.int32)
    lengths = np.minimum(df.position.to_numpy(), window).astype(np.int64)
    for uid, rows in df.groupby("user_id", sort=False).indices.items():
        items = np.array([item for item, _ in reader.user_his[uid]], dtype=np.int32)
        pos = df.position.to_numpy()[rows]
        # pos 是待预测物品的位置，每行只取 [pos - length, pos) 这段历史。
        start = pos - lengths[rows]
        idx = start[:, None] + np.arange(window)
        valid = idx < pos[:, None]
        # 短序列右侧的下标可能越界，先保证索引合法，再把填充位置清零。
        history[rows] = np.where(valid, items[idx.clip(max=len(items) - 1)], 0)
    target = df.item_id.to_numpy(dtype=np.int64)[:, None]
    candidates = target if phase == "train" else np.column_stack([target, df.neg_items.tolist()])
    return dict(history_items=torch.from_numpy(history), lengths=torch.from_numpy(lengths),
                item_id=torch.from_numpy(candidates), user_id=df.user_id.to_numpy())


def batch(data, rows, device, negatives=None):
    candidates = data["item_id"][rows]
    if negatives is not None:
        candidates = torch.cat([candidates, negatives], dim=1)
    return {"history_items": data["history_items"][rows].to(device, dtype=torch.long),
            "lengths": data["lengths"][rows].to(device), "item_id": candidates.to(device),
            "target_item": candidates[:, 0].to(device), "batch_size": len(rows)}


@torch.no_grad()
def evaluate(model, data, metric_fn, device):
    model.eval()
    predictions = []
    for start in range(0, len(data["lengths"]), 256):
        rows = np.arange(start, min(start + 256, len(data["lengths"])))
        predictions.append(model(batch(data, rows, device))["prediction"].cpu().numpy())
    scores = np.concatenate(predictions)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite candidate score")
    # 第 0 列是正例。按 ReChorus 的规则，同分的负例排在正例前面。
    ranks = (scores >= scores[:, :1]).sum(1)
    return metric_fn(scores, [5, 10], ["HR", "NDCG"]), ranks


def fit_one(cls, label, reader, arrays, cfg, seed, metrics_fn, out, device, probe=None):
    from utils.utils import init_seed
    init_seed(seed)
    cfg.alpha = {"BSARec-alpha0": 0., "BSARec-quarter": .25}.get(label, .5)
    cfg.length_weight = label == "BSARec-length"
    cfg.objective = "ce" if label.endswith("-CE") else "bpr"
    model = cls(cfg, reader).to(device)
    if probe is not None:
        probe.before_training(model)
    opt = torch.optim.Adam(model.customize_parameters(), lr=.001)
    sampler = np.random.default_rng(seed)
    train = arrays["train"]
    curve, best_value, best_epoch = [], -1, 0
    started = time.monotonic()
    for ep in range(1, cfg.epochs + 1):
        model.train()
        n = min(len(train["lengths"]), cfg.epoch_budget)
        indices = sampler.choice(len(train["lengths"]), n, replace=False)
        # CE 不使用这个负例，但保留相同的抽样过程，使下一轮的训练样本也一致。
        neg = sampler.integers(1, reader.n_items, size=n)
        for j, uid in enumerate(train["user_id"][indices]):
            while neg[j] in reader.train_clicked_set[uid]:
                neg[j] = sampler.integers(1, reader.n_items)
        losses = []
        for pos in range(0, n, cfg.batch_size):
            rows = indices[pos:pos+cfg.batch_size]
            neg_batch = torch.from_numpy(neg[pos:pos+len(rows), None])
            out_dict = model(batch(train, rows, device, neg_batch))
            loss = model.loss(out_dict)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        val, _ = evaluate(model, arrays["dev"], metrics_fn, device)
        mean_loss = torch.stack(losses).mean().item()
        if not np.isfinite(mean_loss):
            raise ValueError("Non-finite training loss")
        curve.append(dict(epoch=ep, loss=mean_loss, **val))
        if val["NDCG@10"] > best_value:
            best_value, best_epoch = val["NDCG@10"], ep
            best_weights = copy.deepcopy(model.state_dict())
        print(f"{cfg.dataset} {seed} {label} {ep}: dev={val['NDCG@10']:.4f}", flush=True)
        if cfg.patience and ep - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_weights)
    if probe is not None:
        probe.before_test(model, arrays["test"]["lengths"])
    test, ranks = evaluate(model, arrays["test"], metrics_fn, device)
    if probe is not None:
        probe.after_test()
    tag = f"{cfg.dataset}-{label}-{seed}"
    np.savez_compressed(out / (tag + ".npz"), rank=ranks, user=arrays["test"]["user_id"],
                        length=arrays["test"]["lengths"].numpy())
    record = dict(dataset=cfg.dataset, model=label, seed=seed, best_epoch=best_epoch, epochs_run=ep,
                  dev_ndcg10=float(best_value), params=model.count_variables(),
                  seconds=round(time.monotonic()-started, 2), **test)
    log = dict(summary=record, curve=curve)
    if probe is not None:
        log["probe"] = probe.results
    (out / (tag + ".json")).write_text(json.dumps(log, indent=2), encoding="utf-8")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--framework", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "extended")
    p.add_argument("--datasets", nargs="+", default=["Grocery_and_Gourmet_Food", "MovieLens_1M"])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=4, help="连续若干轮验证分数未提高时停止，0 表示关闭")
    p.add_argument("--epoch-budget", type=int, default=24576)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(args.framework.resolve() / "src"))
    from helpers.SeqReader import SeqReader
    from helpers.BaseRunner import BaseRunner
    from models.sequential.GRU4Rec import GRU4Rec
    from models.sequential.SASRec import SASRec, SASRecBase
    from BSARec import BSARec

    class SASRecCE(SASRec):
        def forward(self, feed_dict):
            result = SASRecBase.forward(self, feed_dict)
            if self.training:
                # 框架将同一用户向量复制到各个候选位置，取第一份即可。
                last = result["u_v"][:, 0]
                result["all_logits"] = last @ self.i_embeddings.weight[1:].T
                result["target"] = feed_dict["target_item"] - 1
            return result

        def loss(self, result):
            return torch.nn.functional.cross_entropy(result["all_logits"], result["target"])

    classes = {"GRU4Rec": GRU4Rec, "SASRec": SASRec, "SASRec-CE": SASRecCE}
    if min(args.epochs, args.epoch_budget) < 1 or args.patience < 0:
        p.error("epochs 和 epoch-budget 必须为正，patience 不能为负")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    records, stats = [], {}
    for dataset in args.datasets:
        cfg = SimpleNamespace(dataset=dataset, path=str(args.framework / "data"), sep="\t", device=device,
                              buffer=0, model_path="", test_all=0, num_neg=1, dropout=.1, emb_size=16,
                              hidden_size=16, history_max=16, num_layers=1, num_heads=2, cutoff=4,
                              alpha=.5, objective="bpr", batch_size=256, epochs=args.epochs,
                              epoch_budget=args.epoch_budget, patience=args.patience)
        reader = SeqReader(cfg)
        arrays = {phase: make_arrays(reader, phase, cfg.history_max) for phase in ["train", "dev", "test"]}
        negatives = arrays["test"]["item_id"][:, 1:].numpy()
        sorted_neg = np.sort(negatives, axis=1)
        repeated = np.any(np.diff(sorted_neg, axis=1) == 0, axis=1)
        stats[dataset] = dict(users=reader.all_df.user_id.nunique(), items=reader.all_df.item_id.nunique(),
                              raw={k:len(v) for k,v in reader.data_df.items()},
                              eligible={k:len(v["lengths"]) for k,v in arrays.items()},
                              mean_test_window=arrays["test"]["lengths"].double().mean().item(),
                              test_users=len(set(arrays["test"]["user_id"])),
                              candidates=arrays["test"]["item_id"].shape[1],
                              repeated_negatives=int(repeated.sum()))
        (out / "data_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        for seed in args.seeds:
            for label in args.models:
                cls = classes.get(label, BSARec)
                records.append(fit_one(cls, label, reader, arrays, cfg, seed, BaseRunner.evaluate_method, out, device))
                pd.DataFrame(records).to_csv(out / "runs.csv", index=False)
    env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               pandas=pd.__version__, device=str(device), threads=torch.get_num_threads(),
               epochs=args.epochs, patience=args.patience, budget=args.epoch_budget, seeds=args.seeds,
               models=args.models, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

