"""用各轮验证分数画报告中的学习曲线。"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Serif"
fig, axes = plt.subplots(1, 2, figsize=(7, 2.65))
datasets = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
styles = [("GRU4Rec", "--s", "0.45"), ("SASRec", "-.^", "0.25"), ("BSARec", "-o", "black")]

for ax, dataset, title in zip(axes, datasets, ["Amazon Grocery", "MovieLens-1M"]):
    for model, style, color in styles:
        curves = []
        for seed in (17, 29):
            file = root / "results" / f"{dataset}-{model}-{seed}.json"
            run = json.loads(file.read_text(encoding="utf-8"))
            curves.append([row["NDCG@10"] for row in run["curve"]])
        avg = np.mean(curves, axis=0)
        epochs = range(1, len(avg) + 1)
        ax.plot(epochs, avg, style, label=model, color=color, lw=1.3, ms=4.5,
                markerfacecolor="white" if model != "BSARec" else color)
    ax.set_xticks(epochs)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", color="0.85", lw=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9, length=3)
    ax.set_xlabel("Epoch", fontsize=10, labelpad=1)

axes[0].set_ylabel("NDCG@10", fontsize=10)
axes[0].set_yticks(np.arange(0.18, 0.241, 0.01))
axes[1].set_yticks(np.arange(0.26, 0.281, 0.005))
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
           frameon=False, fontsize=10, borderaxespad=0)
fig.subplots_adjust(left=.10, right=.98, top=.88, bottom=.30, wspace=.31)
(root / "summary").mkdir(exist_ok=True)
fig.savefig(root / "summary" / "validation.png", dpi=400, bbox_inches="tight", pad_inches=.04)
