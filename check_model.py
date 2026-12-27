"""用小批量人造数据核对固定窗口、频域权重和交叉熵标签。"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from run_experiments import make_arrays
from probe_depth import pair_cosine


def check_cosine():
    # 三个有效向量的两两余弦分别为 0、-1、0。单条历史、对角线和右侧填充值都不参与。
    x = torch.tensor([[[1., 0.], [0., 1.], [-1., 0.], [6., 8.]],
                      [[0., 1.], [1., 1.], [1., 1.], [1., 1.]],
                      [[0., 2.], [0., 1.], [0., -1.], [1., 0.]]])
    scores = pair_cosine(x, torch.tensor([3, 1, 2]))
    torch.testing.assert_close(scores, torch.tensor([-1 / 3, 1.], dtype=torch.double))


def padding_energy(length):
    # 有效位置均为 1。只改变右侧零填充的长度，计算高频部分占总能量的比例。
    x = (np.arange(16) < length).astype(float)
    spectrum = np.fft.rfft(x, norm="ortho")
    spectrum[3:] = 0
    high = x - np.fft.irfft(spectrum, n=16, norm="ortho")
    return (high @ high) / (x @ x)


def check_frequency(block_class):
    # 16 个位置上各完成 1 次和 8 次振荡。c=4 只保留前者和常数项。
    t = torch.arange(16, dtype=torch.float64)
    low = 2 + torch.cos(2 * torch.pi * t / 16)
    high = .5 * (-1.) ** t
    x = (low + high).view(1, 16, 1).repeat(1, 1, 3)
    block = block_class(3, 1, 0., 4, .5).double().eval()
    beta = torch.tensor([0., 1., 2.], dtype=x.dtype)
    # 在残差相加后、层归一化之前读数，扣除原输入得到频域分支的输出。
    inputs = []
    handle = block.frequency_norm.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0]))
    with torch.no_grad():
        block.sqrt_beta.copy_(beta.sqrt())
        block(x, torch.ones(1, 16, dtype=torch.bool), torch.ones(16, 16, dtype=torch.bool).triu(1))
    handle.remove()
    expected = low[:, None] + high[:, None] * beta
    torch.testing.assert_close((inputs[0] - x)[0], expected, atol=1e-12, rtol=0)
    print("Frequency branch (beta = 0, 1, 2): OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework.resolve() / "src"))
    from BSARec import BSARec, BSABlock

    torch.set_num_threads(1)
    torch.manual_seed(17)
    check_cosine()
    check_frequency(BSABlock)
    for length in (4, 8, 16):
        print(f"L={length}, high-frequency energy: {padding_energy(length):.2%}")
    assert padding_energy(16) < 1e-12
    # 用户的第 1 条记录没有历史。预测第 4 条时只保留最近的两条记录。
    frame = pd.DataFrame({"user_id": [1] * 4, "position": range(4), "item_id": [8, 6, 4, 2]})
    reader = SimpleNamespace(data_df={"train": frame}, user_his={1: list(zip(frame.item_id, range(4)))})
    data = make_arrays(reader, "train", 2)
    np.testing.assert_array_equal(data["history_items"], [[8, 0], [8, 6], [6, 4]])

    block = BSABlock(8, 2, 0., 4, .5, length_weight=True).eval()
    x = torch.randn(3, 16, 8)
    mask = torch.arange(16)[None, :] < torch.tensor([4, 8, 16])[:, None]
    causal = torch.ones(16, 16, dtype=torch.bool).triu(1)
    x = x * mask.unsqueeze(-1)
    dynamic = block(x, mask, causal)
    # 动态版的每条样本应等于分别以 0.125、0.25、0.5 为固定权重的计算结果。
    block.length_weight = False
    for i, alpha in enumerate((.125, .25, .5)):
        block.alpha = alpha
        torch.testing.assert_close(dynamic[i], block(x, mask, causal)[i])

    cfg = SimpleNamespace(model_path="", device=torch.device("cpu"), buffer=0, num_neg=1,
                          dropout=0., test_all=0, history_max=16, emb_size=8, num_heads=2,
                          num_layers=1, alpha=.5, length_weight=True, cutoff=4, objective="ce")
    model = BSARec(cfg, SimpleNamespace(n_users=3, n_items=12))
    feed = dict(history_items=torch.tensor([[3, 1]]), lengths=torch.tensor([2]),
                item_id=torch.tensor([[5, 7]]), target_item=torch.tensor([7]))
    result = model(feed)
    torch.testing.assert_close(result["prediction"], result["all_logits"][:, [4, 6]])
    assert result["target"].item() == 6
    model.loss(result).backward()
    grad = model.blocks[0].sqrt_beta.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    model.eval()
    feed["history_items"] = torch.tensor([[3, 1, 0, 0, 0]])
    torch.testing.assert_close(result["prediction"], model(feed)["prediction"])
    print("History, length weights, logits, gradients and padding: OK")


if __name__ == "__main__":
    main()
