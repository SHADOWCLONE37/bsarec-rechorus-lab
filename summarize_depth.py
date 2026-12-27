"""把深度实验的 JSON 整理成图 4、表 7 和逐次记录。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MOVIE = "MovieLens_1M"
FOOD = "Grocery_and_Gourmet_Food"


def read_probes(folder):
    observations, coefficients = [], []
    for path in sorted(folder.glob("layers_*/*.json")):
        depth = int(path.parent.name.split("_")[-1])
        log = json.loads(path.read_text(encoding="utf-8"))
        run, probe = log["summary"], log["probe"]
        dataset, model, seed = run["dataset"], run["model"], run["seed"]
        assert len(probe["cosine"]) == depth + 1
        assert max(log["curve"], key=lambda x: x["NDCG@10"])["epoch"] == run["best_epoch"]
        if depth == 1:
            # 复跑时只增加前向钩子，核对验证曲线和测试分数是否与主实验一致。
            ref = json.loads((ROOT / "extended" / path.name).read_text(encoding="utf-8"))
            for key in ("HR@5", "HR@10", "NDCG@5", "NDCG@10"):
                np.testing.assert_allclose(run[key], ref["summary"][key], atol=1e-7)
            np.testing.assert_allclose([r["NDCG@10"] for r in log["curve"]],
                                       [r["NDCG@10"] for r in ref["curve"]], atol=1e-7)
        for layer, score in enumerate(probe["cosine"]):
            observations.append(dict(dataset=dataset, model=model, seed=seed, depth=depth,
                                     layer=layer, cosine=score, events=probe["events"],
                                     best_epoch=run["best_epoch"], ndcg10=run["NDCG@10"]))
        if model == "BSARec":
            for stage in ["initial_beta", "selected_beta"]:
                assert np.shape(probe[stage]) == (depth, 16)
                assert np.isfinite(probe[stage]).all() and np.min(probe[stage]) >= 0
            for level, values in enumerate(probe["selected_beta"]):
                for channel, beta in enumerate(values):
                    start = probe["initial_beta"][level][channel]
                    coefficients.append(dict(dataset=dataset, seed=seed, depth=depth,
                                             layer=level+1, channel=channel, initial=start,
                                             beta=beta, change=beta-start))
    return pd.DataFrame(observations), pd.DataFrame(coefficients)


def plot_curves(movie, dest):
    # 左图每个点来自独立训练的模型。右图追踪同一组四层模型内部的变化。
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.85), sharey=True)
    final = movie[movie.layer == movie.depth]
    four = movie[movie.depth == 4]
    styles = [("SASRec", "SASRec", "--s", ".25"),
              ("BSARec", "BSARec", "-o", "black"),
              ("BSARec-alpha0", "BSARec (α = 0)", ":^", ".48")]
    for ax, data, key, title in zip(axes, [final, four], ["depth", "layer"],
                                     ["(a) Final layer", "(b) Four-layer models"]):
        for model, label, style, color in styles:
            if model == "BSARec-alpha0" and key == "depth":
                continue
            avg = data[data.model == model].groupby(key).cosine.mean()
            ax.plot(avg.index, avg, style, label=label, lw=1.45, color=color, ms=5,
                    markerfacecolor="black" if model == "BSARec" else "white")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([1, 2, 3, 4] if key == "depth" else [0, 1, 2, 3, 4])
        ax.set_xlabel("Encoder depth" if key == "depth" else "Layer index", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", color=".86", lw=.6)
    axes[0].set_ylabel("Mean cosine similarity", fontsize=10)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=10, borderaxespad=0)
    fig.subplots_adjust(left=.1, right=.98, top=.87, bottom=.32, wspace=.13)
    fig.savefig(dest / "cosine.png", dpi=400, bbox_inches="tight", pad_inches=.05)


def main():
    folder = ROOT / "depth"
    observations, coeff = read_probes(folder)
    movie = observations[observations.dataset == MOVIE]
    final = movie[movie.depth == movie.layer]
    expected = {(d, m, s) for d in range(1, 5) for m in ["SASRec", "BSARec"]
                for s in [17, 29, 43]}
    expected.update((4, "BSARec-alpha0", seed) for seed in [17, 29, 43])
    assert len(final) == 27 and set(zip(final.depth, final.model, final.seed)) == expected
    assert movie.events.eq(2876).all()
    assert observations.cosine.between(-1, 1).all()
    single = coeff[coeff.depth == 1]
    assert single.groupby("dataset").size().to_dict() == {FOOD: 48, MOVIE: 48}
    observations.to_csv(folder / "cosine_by_layer.csv", index=False)
    coeff.to_csv(folder / "beta_by_channel.csv", index=False)
    curves = final.groupby(["depth", "model"])[["cosine", "ndcg10"]].mean()
    curves.to_csv(folder / "depth_means.csv")
    rows = []
    for dataset, group in single.groupby("dataset"):
        for stage in ["initial", "beta"]:
            b = group[stage]
            rows.append(dict(dataset=dataset, stage=stage, count=len(b), mean=b.mean(),
                             median=b.median(), minimum=b.min(), maximum=b.max(),
                             above_one=(b > 1).sum(), decreased=(b < group.initial).sum(),
                             mean_abs_change=(b-group.initial).abs().mean()))
    beta_stats = pd.DataFrame(rows)
    beta_stats.to_csv(folder / "beta_summary.csv", index=False)
    plot_curves(movie, folder)
    print(curves.round(5))
    print(movie[movie.depth == 4].groupby(["model", "layer"]).cosine.mean().unstack().round(5))
    print(beta_stats.to_string(index=False))


if __name__ == "__main__":
    main()
