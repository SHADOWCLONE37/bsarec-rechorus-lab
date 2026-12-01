# BSARec 的 ReChorus 复现

本项目比较 BSARec、框架内置 SASRec 与 GRU4Rec 在 Amazon Grocery and Gourmet Food 和 MovieLens-1M 上的下一物品排序。主实验统一使用 BPR 和 100 个评估候选。补充对照分别关闭频域分支、将训练损失换成原论文的全物品交叉熵。公开仓库提供逐轮验证指标、逐次测试指标和汇总结果。

## 测试结果

下表为两个训练种子下 NDCG@10 的算术平均，使用验证集选出的轮次。前三列为统一 BPR 对照，后两列分别检验频域分支和训练目标。

| 数据集 | GRU4Rec | SASRec | BSARec | BSARec，α=0 | BSARec，全库 CE |
|---|---:|---:|---:|---:|---:|
| Grocery | 0.1710 | 0.1987 | 0.1851 | 0.1848 | 0.2322 |
| MovieLens-1M | 0.2687 | 0.2711 | 0.2737 | 0.2712 | 0.2910 |

完整模型与 α=0 的配对差值在食品数据上为 +0.0003，按用户重采样的 95% 区间包含零。电影数据上的差值为 +0.0025，区间为 [+0.0002, +0.0048]。全库 CE 仅用于训练，评估候选始终相同。

## 环境和数据

复现环境为 Python 3.11、PyTorch 2.9.1、CPU 四线程。在项目根目录执行下列命令。Windows PowerShell 可用 `.\.venv\Scripts\Activate.ps1` 激活项目虚拟环境，后续的 `python` 应指向该环境。CPU 版 PyTorch 也可运行。

```shell
python -m pip install -r requirements.txt
git clone https://github.com/THUwangcy/ReChorus.git
git -C ReChorus checkout c164ec4303cc20ddcfbd1b57de366a481811d1e5
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o ml-1m.zip
python prepare_movie.py ml-1m.zip ReChorus/data/MovieLens_1M
```

Windows PowerShell 的下载命令可使用 `curl.exe`。Grocery 使用框架随附的三个 TSV 文件。电影数据读取 GroupLens 官方归档，校验 SHA-256 后保留四、五星评分，迭代保留至少五次正交互的用户和物品。依照框架 Top-K notebook，按总时间跨度的 80% 和 90% 分界，并在验证和测试时保留训练已见的用户与物品。本实现用 UTC 日期、连续整数 ID 和固定随机数生成器；候选从每个用户未产生正反馈的保留物品中无放回抽取。使用上游原始数据时请遵循各自的使用条件。

## 运行实验

```shell
python run_experiments.py --framework ReChorus
python run_experiments.py --framework ReChorus --models BSARec-CE --output results_ce
python analyze.py
```

第一条运行 16 次，第二条运行 4 次。脚本以 ReChorus 的 SeqReader 构造历史，直接实例化上游基线，复用 SequentialModel 的 BPR 与 BaseRunner 的评估函数，再用统一的批训练循环控制每组实验的数据和更新次数。每轮无放回抽取 24,576 个有历史的训练目标，共 6 轮。两个种子为 17 和 29；同一数据及种子下，各模型看到相同目标、顺序和 BPR 负样本。验证和测试使用各自的全部可评事件。验证 NDCG@10 最高的轮次用于最终测试，同分取最早轮次。可以通过 `--datasets`、`--models`、`--seeds`、`--epoch-budget` 和 `--epochs` 调整规模；非默认配置请另指定 `--output`。

- `BSARec.py` 实现固定窗口上的频域重标定、因果注意力、双支融合与候选打分。截断参数 c=4 对应实数 FFT 的前三个频点。α=0 时关闭频域支路。
- `results/runs.csv`、`results_ce/runs.csv` 保存每次运行的种子、最佳轮次、参数量和测试分数；同目录 JSON 保存逐轮损失和验证曲线。耗时含验证与测试，受同机并行负载影响。
- `summary/means.csv` 给出两种子的算术平均值。`summary/paired_ndcg10.csv` 给出同一事件上先平均种子差值、再按用户聚类重采样 2,000 次所得的百分位区间。区间仅描述当前两组已训练模型在测试用户上的抽样波动。
- 训练时生成的 NPZ 保存测试名次、匿名用户 ID 与截断历史长度，供本机重新分析。公开仓库只收录汇总结果和运行记录，重跑实验可生成 NPZ。两个数据源中每个候选集均含一个相关物品，指标不宜直接与原论文全库排名的表格对照。

## 使用 ReChorus 原生训练入口

也可以将本项目的 `BSARec.py` 复制到 `ReChorus/src/models/sequential/`，从 ReChorus 的 `src` 目录运行以下命令。原生入口每轮遍历全部训练事件，使用上游运行器的采样与保存机制，所需其他依赖参见框架说明。报告中的等预算对照请使用上面的实验脚本。

```shell
python main.py --model_name BSARec --dataset Grocery_and_Gourmet_Food --path ../data --history_max 16 --cutoff 4 --alpha 0.5 --objective ce --num_workers 0 --epoch 6 --main_metric NDCG@10
```

## 来源

模型源于 Shin、Choi、Wi、Park，AAAI 2024。本文仓库独立实现频域分支并适配 ReChorus。论文和框架原作者保有相应成果的署名。

- [BSARec 论文](https://doi.org/10.1609/aaai.v38i8.28747)
- [作者实现](https://github.com/yehjin-shin/BSARec)
- [ReChorus 固定版本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)
- [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

