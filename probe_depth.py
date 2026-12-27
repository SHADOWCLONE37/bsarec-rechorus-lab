"""比较编码深度，保留初始化与验证集选中时的频域系数。"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.functional import normalize

from run_experiments import fit_one, make_arrays, ROOT


def pair_cosine(hidden, lengths):
    """每条历史内部所有不同位置对的平均余弦相似度。"""
    z = normalize(hidden.double(), dim=-1)
    i, j = torch.triu_indices(z.size(1), z.size(1), offset=1, device=z.device)
    valid = j[None, :] < lengths[:, None]  # 右侧补零且 i < j
    similarities = (z @ z.transpose(1, 2))[:, i, j]
    return (similarities * valid).sum(1)[lengths >= 2] / valid.sum(1)[lengths >= 2]


def beta_values(model):
    if not hasattr(model, "blocks") or not model.blocks[0].alpha:
        return []
    return [block.sqrt_beta.detach().square().cpu().tolist() for block in model.blocks]


class LayerProbe:
    def before_training(self, model):
        self.results = {"initial_beta": beta_values(model)}

    def before_test(self, model, lengths):
        self.results["selected_beta"] = beta_values(model)
        self.lengths = lengths
        self.offset = 0
        self.handles = []
        layers = model.blocks if hasattr(model, "blocks") else model.transformer_block
        self.scores = [[] for _ in range(len(layers) + 1)]
        for level, block in enumerate(layers, start=1):
            self.handles.append(block.register_forward_hook(self.measure(level)))

    def measure(self, level):
        def hook(module, args, output):
            if level == 1:
                end = self.offset + len(output)
                self.batch_lengths = self.lengths[self.offset:end].to(output.device)
                self.offset = end
                self.scores[0].append(pair_cosine(args[0], self.batch_lengths).cpu())
            self.scores[level].append(pair_cosine(output, self.batch_lengths).cpu())
        return hook

    def after_test(self):
        for handle in self.handles:
            handle.remove()
        assert self.offset == len(self.lengths)
        values = torch.stack([torch.cat(parts) for parts in self.scores])
        assert values.shape[1] == int((self.lengths >= 2).sum())
        assert torch.isfinite(values).all()
        self.results.update(events=values.shape[1], cosine=values.mean(1).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "depth")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework.resolve() / "src"))
    from helpers.SeqReader import SeqReader
    from helpers.BaseRunner import BaseRunner
    from models.sequential.SASRec import SASRec
    from BSARec import BSARec

    torch.set_num_threads(4)
    device = torch.device("cpu")
    for dataset in ["Grocery_and_Gourmet_Food", "MovieLens_1M"]:
        cfg = SimpleNamespace(dataset=dataset, path=str(args.framework / "data"), sep="\t",
                              device=device, buffer=0, model_path="", test_all=0, num_neg=1,
                              dropout=.1, emb_size=16, hidden_size=16, history_max=16,
                              num_heads=2, cutoff=4, batch_size=256, epochs=30,
                              epoch_budget=24576, patience=4)
        reader = SeqReader(cfg)
        arrays = {part: make_arrays(reader, part, cfg.history_max)
                  for part in ["train", "dev", "test"]}
        for seed in args.seeds:
            # 单层模型复跑用于比较两个数据集的 β。电影历史较长，用于深度实验。
            movie = dataset == "MovieLens_1M"
            for depth in (range(1, 5) if movie else [1]):
                cfg.num_layers = depth
                out = args.output / f"layers_{depth}"
                out.mkdir(parents=True, exist_ok=True)
                models = [("BSARec", BSARec)]
                if movie:
                    models.append(("SASRec", SASRec))
                    if depth == 4:
                        models.append(("BSARec-alpha0", BSARec))
                for label, cls in models:
                    print(f"depth={depth}, {dataset}, {seed}, {label}", flush=True)
                    fit_one(cls, label, reader, arrays, cfg, seed, BaseRunner.evaluate_method,
                            out, device, probe=LayerProbe())


if __name__ == "__main__":
    main()
