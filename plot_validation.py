"""从逐轮 JSON 画出不同训练预算下能选到的最佳验证分数。"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def best_so_far(folder, dataset, model, seed, budget):
    path = folder / f"{dataset}-{model}-{seed}.json"
    curve = json.loads(path.read_text(encoding="utf-8"))["curve"]
    scores = [r["NDCG@10"] for r in curve]
    best = np.maximum.accumulate(scores)
    # 早停以后仍使用原来选中的权重。
    return np.pad(best, (0, budget - len(best)), mode="edge")


def plot_stop(folder, extra):
    name = "MovieLens_1M-SASRec-CE-43.json"
    original = json.loads((folder / name).read_text(encoding="utf-8"))
    repeat = json.loads((extra / name).read_text(encoding="utf-8"))
    scores = [r["NDCG@10"] for r in repeat["curve"]]
    stop = len(original["curve"])
    np.testing.assert_allclose(scores[:stop], [r["NDCG@10"] for r in original["curve"]])

    fig, ax = plt.subplots(figsize=(6.2, 1.8))
    epochs = np.arange(1, len(scores) + 1)
    ax.plot(epochs[:stop], scores[:stop], "ko-", lw=1.4, ms=4)
    ax.plot(epochs[stop-1:], scores[stop-1:], "o--", color=".3", mfc="white", ms=3, lw=1)
    ax.axvline(stop, color=".45", linestyle=":", lw=1)
    ax.set_xticks([1, stop, 12, 18, 24, 30])
    ax.set_xlabel("Epoch", fontsize=10, labelpad=2)
    ax.set_ylabel("Validation NDCG@10", fontsize=9)
    ax.grid(axis="y", color=".86", lw=.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.savefig(folder / "summary" / "early_stop.png", dpi=400, bbox_inches="tight", pad_inches=.04)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("extended"))
    parser.add_argument("--sensitivity", type=Path, help="补充实验的日志目录")
    args = parser.parse_args()
    folder = args.input
    cfg = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    budget = cfg["epochs"]
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    datasets = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
    styles = [("GRU4Rec", "--s", "0.45"), ("SASRec", "-.^", "0.25"), ("BSARec", "-o", "black")]

    for ax, dataset, title in zip(axes, datasets, ["Amazon Grocery", "MovieLens-1M"]):
        for model, style, color in styles:
            runs = [best_so_far(folder, dataset, model, seed, budget) for seed in cfg["seeds"]]
            ax.plot(range(1, budget + 1), np.mean(runs, axis=0), style, label=model,
                    color=color, lw=1.2, ms=4, markevery=4,
                    markerfacecolor="white" if model != "BSARec" else color)
        ax.set_xticks([1, 6, 12, 18, 24, 30])
        ax.axvline(6, color=".55", linestyle=":", lw=.9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="0.87", lw=.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9, length=3)
        ax.set_xlabel("Epoch budget", fontsize=10, labelpad=2)

    axes[0].set_ylabel("Best validation NDCG@10", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=10, borderaxespad=0)
    fig.subplots_adjust(left=.11, right=.98, top=.88, bottom=.31, wspace=.37)
    (folder / "summary").mkdir(exist_ok=True)
    fig.savefig(folder / "summary" / "validation.png", dpi=400, bbox_inches="tight", pad_inches=.04)
    if args.sensitivity:
        plot_stop(folder, args.sensitivity)


if __name__ == "__main__":
    main()
