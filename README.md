# BSARec 在 ReChorus 上的复现

机器学习课程大作业。按 [BSARec 论文](https://arxiv.org/pdf/2312.10325)和[作者代码](https://github.com/yehjin-shin/BSARec)实现双分支编码器，在 Grocery 和 MovieLens-1M 上与 ReChorus 自带的 GRU4Rec、SASRec 比较。

[BSARec.py](BSARec.py) 里加了一个 `--length_weight` 开关。打开后，`BSABlock.forward` 按每条历史的有效长度计算频域权重。窗口为 16、α 为 0.5 时，4 条记录对应 0.125，16 条记录对应 0.5。

## 测试结果

下表为种子 17、29、43 的 NDCG@10 均值。每次将 1 个正例和 99 个负例一起排序。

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

Grocery 上，按长度加权与固定 α = 0.25 只差 0.0001。MovieLens 上，SASRec（CE）在种子 43 下第 6 轮触发早停。关掉早停后，该次得分从 0.2715 升到 0.3911。表中沿用原记录，[补跑结果](sensitivity/runs.csv)单独保存。

| 实验 | 记录 |
|---|---|
| 单层模型与损失函数 | [48 次训练](extended/runs.csv)、[四项指标均值](extended/summary/means.csv)、[配对区间](extended/summary/paired_ndcg10.csv) |
| 长度加权 | [分组均值](extended/summary/lengths.csv)、[各组逐种子得分](extended/summary/length_seeds.csv) |
| 编码深度 | [1～4 层得分与相似度](depth/depth_means.csv)、[逐层输出](depth/cosine_by_layer.csv)、[相似度曲线](depth/cosine.png) |
| 高频系数 β | [逐维记录](depth/beta_by_channel.csv)、[训练前后统计](depth/beta_summary.csv) |

报告中的分差用未舍入的均值计算。表 7 的 α = 0 对照只跑了单层和四层，数据分别取自 `extended/runs.csv` 和 `depth/depth_means.csv`。

## 结果复核

复核用到的日志和汇总表已随仓库提交。运行目录为仓库根目录，依赖 NumPy、pandas 和 matplotlib。

```sh
python check_results.py
python plot_validation.py --sensitivity sensitivity
python summarize_depth.py
```

- `check_results.py` 用[名次计数](extended/summary/rank_counts.csv)复算 HR 和 NDCG，用[重采样均值](extended/summary/grocery_bootstrap.csv)核对区间。Grocery 的测试历史最短为 4 条，文件里的 1–7 组对应报告的 4–7 组。
- `plot_validation.py` 重画图 2 和图 3。图 2 取截至每轮的最高验证分数，图 3 对照种子 43 早停前后的记录。
- `summarize_depth.py` 从 30 份日志生成图 4、各层得分和 β 统计，并将 9 次单层复跑的验证曲线、测试分数与主实验逐一比对。

## 环境与数据

Python 3.11，PyTorch 2.9.1，CPU 每进程 4 个线程。PowerShell 下下载命令用 `curl.exe`。

```sh
python -m pip install -r requirements.txt
git clone https://github.com/THUwangcy/ReChorus.git
git -C ReChorus checkout c164ec4303cc20ddcfbd1b57de366a481811d1e5
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o ml-1m.zip
python prepare_movie.py ml-1m.zip ReChorus/data/MovieLens_1M
python check_model.py --framework ReChorus
```

两个数据集都列在 [ReChorus 数据说明](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data)中。Grocery 直接读取框架附带的文件，保留原有候选中的重复负例。MovieLens-1M 从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载。预处理按框架的 Top-K 示例保留四、五星评分，反复筛去正反馈不足 5 条的用户和电影，按总时间跨度的 80% 和 90% 切分，验证和测试负例无放回抽取。

`check_model.py` 用人工序列检查频带分解、梯度、历史截取、填充、交叉熵标签和余弦相似度。

## 训练

主实验使用 8 种配置、2 个数据集、3 个种子。每轮抽取 24,576 条样本，每批 256 条，最多训练 30 轮。验证集 NDCG@10 连续 4 轮未提高即停止，同分取较早的一轮。

```sh
python run_experiments.py --framework ReChorus
python analyze.py --framework ReChorus
```

默认输出到 `extended/`，会更新原有结果。`analyze.py` 读取训练生成的本地 NPZ 文件，按用户重采样 2,000 次。逐条排名未上传。

单轮试跑，输出到 `trial/`。

```sh
python run_experiments.py --framework ReChorus --datasets Grocery_and_Gourmet_Food --models BSARec-length --seeds 17 --epochs 1 --output trial
```

早停补跑与深度实验分别写入 `sensitivity/` 和 `depth/`。

```sh
python run_experiments.py --framework ReChorus --datasets MovieLens_1M --models SASRec-CE --seeds 43 --patience 0 --output sensitivity
python probe_depth.py --framework ReChorus
python summarize_depth.py
```

深度实验采用 BPR。图 4 左图比较独立训练的模型，右图取四层模型的各层输出，第 0 层为编码器输入。相似度先在每条历史内对有效位置对取平均，再对历史和种子取平均。

最初的六轮实验仅用种子 17 和 29，记录见 [BPR](results/)、[CE](results_ce/) 和[汇总表](summary/)。[对应代码版本](https://github.com/SHADOWCLONE37/bsarec-rechorus-lab/tree/02d5e3c7b446bc0bf1aa6286b369b41026071103)。

## ReChorus 原生入口

将 `BSARec.py` 复制到 `ReChorus/src/models/sequential/`，按[框架说明](https://github.com/THUwangcy/ReChorus)安装依赖。在 `ReChorus/src` 目录运行该示例，原生入口每轮遍历全部训练样本。

```sh
python main.py --model_name BSARec --dataset Grocery_and_Gourmet_Food --path ../data --history_max 16 --cutoff 4 --alpha 0.5 --length_weight --objective bpr --num_workers 0 --epoch 6 --main_metric NDCG@10
```
