# 在 ReChorus 上复现 BSARec

我们用 ReChorus 自带的 GRU4Rec、SASRec 作对照，在 Amazon Grocery 和 MovieLens-1M 上预测用户下一次交互的物品。BSARec 另做了两组实验，一组关掉频域分支，另一组把单负例 BPR 换成全物品交叉熵（CE）。

测试集 NDCG@10 如下。每项取随机种子 17 和 29 的平均值，每次评估从 100 个候选中排序。

| 数据集 | GRU4Rec | SASRec | BSARec | BSARec (α=0) | BSARec (CE) |
|---|---:|---:|---:|---:|---:|
| Grocery | 0.1710 | 0.1987 | 0.1851 | 0.1848 | 0.2322 |
| MovieLens-1M | 0.2687 | 0.2711 | 0.2737 | 0.2712 | 0.2910 |

## 1. 准备数据

以下命令在本目录运行。实验使用 Python 3.11、PyTorch 2.9.1 和 CPU 四线程。Windows PowerShell 下可把 `curl` 写成 `curl.exe`。

```sh
python -m pip install -r requirements.txt
git clone https://github.com/THUwangcy/ReChorus.git
git -C ReChorus checkout c164ec4303cc20ddcfbd1b57de366a481811d1e5
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o ml-1m.zip
python prepare_movie.py ml-1m.zip ReChorus/data/MovieLens_1M
```

Grocery 直接用框架里的评论数据。电影数据从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载，脚本按框架示例保留四、五星评分，反复筛去正反馈少于 5 条的用户和电影，按时间跨度的 80% 和 90% 划分数据。每条验证和测试记录配 99 个负例。

## 2. 训练与统计

```sh
python run_experiments.py --framework ReChorus
python run_experiments.py --framework ReChorus --models BSARec-CE --output results_ce
python analyze.py --framework ReChorus
```

前两条命令分别训练 16 次和 4 次，会更新对应目录的结果。想先试跑一次，可以单独指定输出目录。

```sh
python run_experiments.py --framework ReChorus --datasets MovieLens_1M --models BSARec --seeds 17 --epochs 1 --output trial
```

`BSARec.py` 继承了框架的 SequentialModel。训练脚本用 SeqReader 读取历史，调用框架的两个基线和 BaseRunner 的评价函数。每轮随机取 24,576 条训练样本，分成 96 批。固定种子后，各模型每轮拿到的样本顺序相同，BPR 的负例也相同。每次训练共 6 轮，取验证集 NDCG@10 最高的一轮做测试。

- `results/` 和 `results_ce/` 下的 JSON 记录每轮验证分数，`runs.csv` 记录各次测试结果和最佳轮次。
- `summary/means.csv` 是各模型的平均分。`summary/review_dates.csv` 按食品数据中最后两条评论是否同日分组，列出各组的平均 NDCG@10。
- `summary/paired_ndcg10.csv` 以 BSARec 减去对照模型，先对种子取平均，再按用户重采样 2,000 次。运行分析脚本需要前两步生成的逐条排名文件（NPZ）。提交包中保留了汇总表和每次训练的日志。

报告中的验证曲线可以直接从 JSON 重画。安装 matplotlib 后运行 `python plot_validation.py`，图片保存在 `summary/validation.png`。

## 3. 用框架原生入口运行

把 `BSARec.py` 复制到 `ReChorus/src/models/sequential/`，按 [ReChorus](https://github.com/THUwangcy/ReChorus) 的说明安装框架依赖，在 `ReChorus/src` 下执行以下命令。

```sh
python main.py --model_name BSARec --dataset Grocery_and_Gourmet_Food --path ../data --history_max 16 --cutoff 4 --alpha 0.5 --objective ce --num_workers 0 --epoch 6 --main_metric NDCG@10
```

原生入口每轮遍历全部训练样本。复现报告中的表格请用第 2 节的脚本。

模型结构参考 Shin 等人的 [BSARec 论文](https://doi.org/10.1609/aaai.v38i8.28747) 和[作者代码](https://github.com/yehjin-shin/BSARec)。
