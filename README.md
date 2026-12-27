# 在 ReChorus 上复现 BSARec

我们在 Amazon Grocery 和 MovieLens-1M 上比较 GRU4Rec、SASRec 和 BSARec。复现时发现，短历史补零产生的边界也会留下高频成分，于是试着把 BSARec 的频域权重从固定的 0.5 改成 `0.5 × 有效长度 / 16`。另做两组固定权重对照，并给 SASRec 和 BSARec 都换用全物品交叉熵（CE）。

## 实验结果

下表是三个随机种子的测试集 NDCG@10 均值。各次训练按验证集选轮次，评估时始终用 1 个正例和 99 个负例。

| 模型 | 损失 | Grocery | MovieLens-1M |
|---|---|---:|---:|
| GRU4Rec | BPR | 0.1737 | 0.2661 |
| SASRec | BPR | 0.2702 | 0.2693 |
| BSARec（α=0.5） | BPR | 0.2583 | 0.2717 |
| BSARec（关闭频域分支） | BPR | 0.2595 | 0.2700 |
| BSARec（α=0.25） | BPR | 0.2587 | 0.2698 |
| BSARec（按长度加权） | BPR | 0.2588 | 0.2713 |
| SASRec | CE | 0.3185 | 0.3501 |
| BSARec（α=0.5） | CE | 0.3194 | 0.3913 |

MovieLens 上的 SASRec（CE）有一次在第 6 轮触发早停。固定种子 43、关闭早停后，该次测试分数从 0.2715 提高到 0.3911。上表保留原始结果，补跑过程见第 4 步。

[每次训练结果](extended/runs.csv) · [各项指标均值](extended/summary/means.csv) · [按历史长度分组](extended/summary/lengths.csv) · [不同种子的分差](extended/summary/seed_deltas.csv)

![三种模型在不同训练轮数上限下的最佳验证分数](extended/summary/validation.png)

## 复现实验

核对主实验可直接跳到第 2 步，重建深度曲线和 β 统计见第 5 步。

### 1. 准备环境和数据

以下命令在本仓库根目录执行。实验使用 Python 3.11，PyTorch 在 CPU 上运行，每个训练进程使用 4 个线程。Windows PowerShell 下可把 `curl` 写成 `curl.exe`。

```sh
python -m pip install -r requirements.txt
git clone https://github.com/THUwangcy/ReChorus.git
git -C ReChorus checkout c164ec4303cc20ddcfbd1b57de366a481811d1e5
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o ml-1m.zip
python prepare_movie.py ml-1m.zip ReChorus/data/MovieLens_1M
```

Grocery 沿用框架给出的评论顺序和候选，包括重复的负例。电影数据取自 [GroupLens](https://grouplens.org/datasets/movielens/1m/)。脚本保留四、五星评分，反复筛去正反馈不足 5 条的用户和电影，按时间跨度的 80% 和 90% 划分数据，验证和测试的负例从用户未给过高分的电影中无放回抽取。

### 2. 快速检查

只想核对报告时，在代码目录下安装 NumPy 和 pandas，运行下面一条命令即可。无需下载数据、克隆 ReChorus 或重新训练。

```sh
python check_results.py
```

- [历史长度计数](extended/summary/history_counts.csv) 用来核对 Grocery 训练、验证和测试样本的平均频域权重。
- [各组名次计数](extended/summary/rank_counts.csv) 记录每个模型、种子和长度组在第 1～10 名及前十以外的样本数。脚本据此复算 48 次实验的 HR、NDCG，并核对[分种子结果](extended/summary/length_seeds.csv)。Grocery 有效历史最短为 4，所以脚本中的 1–7 组对应报告表 4、表 5 的 4–7 组。
- [重采样记录](extended/summary/grocery_bootstrap.csv) 的每列保存 2,000 个用户重采样均值，分别为 BPR 和 CE 下 BSARec 相对 SASRec 的分差。脚本复算报告中的两个百分位区间。重新执行用户抽样需先按第 3 步生成本地排名。

准备好框架和数据后，可以按报告第 3.4 节检查频域分解。测试信号由常数、一个周期的余弦波和交替变化的高频分量叠加而成。脚本将 β 分别设为 0、1、2，逐项核对滤波结果，并检查梯度、历史截取、填充和标签。第二条命令单独试跑一轮。

```sh
python check_model.py --framework ReChorus
python run_experiments.py --framework ReChorus --datasets Grocery_and_Gourmet_Food --models BSARec-length --seeds 17 --epochs 1 --output trial
```

### 3. 训练与统计

```sh
python run_experiments.py --framework ReChorus
python analyze.py --framework ReChorus
python plot_validation.py --sensitivity sensitivity
python check_results.py
```

以上命令更新 `extended/`。两个数据集各跑 8 种配置，随机种子为 17、29、43，共 48 次训练。每轮抽取 24,576 个训练目标，按 256 条一批更新 96 次。上限 30 轮，验证 NDCG@10 连续 4 轮未提高就停止，同分取较早的轮次。不同模型按种子复用相同的抽样顺序。

- `BSARec.py` 继承框架的 SequentialModel。参数 `--length_weight` 打开按长度加权，`--alpha` 指定填满窗口时的权重。
- `run_experiments.py` 调用框架的 SeqReader、两种基线、BPR 损失及评价函数。SASRec 的 CE 版本直接取框架输出的用户向量，与全部物品向量做内积，和 BSARec 一样排除编号 0 的填充项。
- `analyze.py` 需要训练时保存的逐条排名文件（NPZ），这些文件只保存在本地。分差先按测试事件对种子取平均，再以用户为单位重采样 2,000 次。结果保存在 [配对区间](extended/summary/paired_ndcg10.csv) 中。Grocery 还按最后两条评论是否同日做了[分组统计](extended/summary/review_dates.csv)。
- `plot_validation.py` 只依赖 JSON 记录。图中每个点表示截至该轮已得到的最佳验证分数，达到早停条件后继续沿用选中的模型。

### 4. 检查早停的影响

MovieLens 上 SASRec 的交叉熵版本在种子 43 下第 6 轮就停止了。我们只关闭这次训练的早停，保留原来的 30 轮上限。补跑结果单独放在 [sensitivity](sensitivity/)，不并入主表。上一节的画图命令可以直接读取随仓库提供的补跑记录。要重跑这组实验，可执行以下命令。

```sh
python run_experiments.py --framework ReChorus --datasets MovieLens_1M --models SASRec-CE --seeds 43 --patience 0 --output sensitivity
python plot_validation.py --sensitivity sensitivity
```

![种子 43 在第六轮触发早停，虚线为补跑记录](extended/summary/early_stop.png)

最初的六轮实验保留在 [results](results/)、[results_ce](results_ce/) 和 [summary](summary/)，只使用了种子 17、29。对应代码见 [六轮实验版本](https://github.com/SHADOWCLONE37/bsarec-rechorus-lab/tree/02d5e3c7b446bc0bf1aa6286b369b41026071103)。

### 5. 编码深度与频域系数

[图 4](depth/cosine.png) 和 [表 7 的统计](depth/beta_summary.csv) 可以从随附的 30 份实验日志直接重建。只需 NumPy、pandas、matplotlib。在代码目录运行下面的命令。

```sh
python summarize_depth.py
```

- 在 MovieLens-1M 上，SASRec 与 BSARec 分别训练 1～4 层的模型。四层时再单独关闭 BSARec 的频域分支。各组都用 BPR，选轮方式、种子和训练预算与主实验相同。另在 Grocery 上复跑三个单层 BSARec，用来比较 β。共 30 次运行，其中 9 次复跑了主实验的单层配置。汇总脚本会比对这 9 份验证曲线和测试指标。
- [独立模型的末层均值](depth/depth_means.csv) 对应图 4 左图。右图使用 [各层输出记录](depth/cosine_by_layer.csv) 中 depth 为 4 的行，layer 为 0 表示第一个编码块的输入。先在每条历史内计算有效位置对的平均余弦相似度，再对历史等权平均。跳过长度小于 2 的历史，排除填充位和对角线。
- [逐维 β](depth/beta_by_channel.csv) 保留训练前和验证集选中的模型参数平方值。表 7 只统计 depth 为 1 的行，每个数据集有 3 个种子、每个种子 16 维。β 大于 1 表示放大该维的高频部分，和 β 相对于初始值增加是两回事。

若要从头训练，先按第 1 步准备数据，然后运行以下两条命令。训练脚本会更新 `depth/layers_1` 至 `depth/layers_4` 下的日志。也可用 `--seeds 17` 单独复跑一个种子。

```sh
python probe_depth.py --framework ReChorus
python summarize_depth.py
```

## 使用 ReChorus 原生入口

也可以把 `BSARec.py` 复制到 `ReChorus/src/models/sequential/`，按 [框架说明](https://github.com/THUwangcy/ReChorus) 安装完整依赖，在 `ReChorus/src` 下执行以下命令。

```sh
python main.py --model_name BSARec --dataset Grocery_and_Gourmet_Food --path ../data --history_max 16 --cutoff 4 --alpha 0.5 --length_weight --objective bpr --num_workers 0 --epoch 6 --main_metric NDCG@10
```

原生入口每轮遍历全部训练样本。复现主实验请使用第 3 步的训练脚本，深度和频域系数实验见第 5 步。

模型参考 Shin 等的 [BSARec 论文](https://doi.org/10.1609/aaai.v38i8.28747) 和[作者实现](https://github.com/yehjin-shin/BSARec)。
