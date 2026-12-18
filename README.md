# 基于神经网络与支持向量机的手写数字识别对比研究

本项目比较固定参数的 RBF 核支持向量机与单隐层多层感知机，研究训练量对识别效果的影响，并检查两种模型的错误是否出现在相同图片上。

## 复现实验

在本目录打开终端。原实验使用 macOS arm64、Python 3.13.9 和 scikit-learn 1.7.2。依赖版本见 `requirements.txt`。数据随 scikit-learn 提供，运行时不必联网下载数据或使用 GPU。

在这台电脑上，可以直接使用已有的 Anaconda 环境。以下命令将新结果写入 `rerun`，保留报告对应的 `results`。

```sh
/opt/anaconda3/bin/python3 experiment.py --out rerun
/opt/anaconda3/bin/python3 figures.py --out rerun
```

在其他电脑上可使用 Python 3.13 新建环境。以下为 macOS 或 Linux 命令。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --out rerun
python figures.py --out rerun
```

只想重新绘制已有结果时，运行 `python figures.py --out results`。程序会核对样本编号、标签、混淆矩阵、宏平均 F1 和每折正确数。找不到受支持的中文字体时，图表自动使用英文标签。

## 实验如何设计

1. 每张图按行展开成 64 维向量，除以固定上限 16。按标签分层，用随机种子 42 留出 360 张图作测试，剩下 1,437 张用于训练。
2. 在训练集中用种子 2026 进行分层五折验证。每次从其余四折分层抽一半，再从这一半抽一半。每档内两个模型使用相同图片，验证集固定。训练比例均相对于该折可用的训练样本计算。
3. 最终在 1,437 张图上交替拟合两个模型，各重复五次。按每次 fit 的耗时取中位数。重复训练使用相同参数和种子，只用来计时。最后一次拟合的模型用于留出集评估。
4. 同一图片上，两个模型答案不同则记为需复核。若答案相同但偏离真实标签，则计入一致误判。折外分析只使用每折训练比例为 100% 的记录，避免把同一图重复统计。

## 如何核对报告

| 文件 | 内容 |
| --- | --- |
| `results/summary.json` | 软件环境、划分信息、各训练规模的五折均值与样本标准差、测试成绩和混淆矩阵 |
| `results/folds.csv` | 5 折 × 3 档训练量 × 2 个模型，共 30 行。图 2 的数据来源 |
| `results/timing.csv` | 两种模型各 5 次的拟合耗时，单位为毫秒 |
| `results/test_predictions.csv` | 每张测试图的原始编号、标签及两种预测。对应表 2、图 3 和图 4 |
| `results/validation_predictions.csv` | 训练集内每张图的三档折外预测，共 4,311 行 |
| `results/review.csv` | 表 3 的复核量、采纳量及错误统计 |
| `results/figures/` | 四幅报告插图的高清 PNG |

在 360 张测试图上，SVM 认对 357 张，MLP 认对 355 张。两者都认对 354 张，仅 SVM 认对 3 张，仅 MLP 认对 1 张，共同认错 2 张。因此净差距是 2 张，发生过错误的图片共有 6 张。编号 129、1553 都是真实标签为 8、两个模型都预测为 1 的图片。编号从 0 开始，可用 `load_digits().images[129]` 查看原始矩阵。

在原机器上独立重跑一次后，逐折指标及两份逐图预测文件与首次运行逐字节相同。训练用时会随机器负载变化。跨平台、跨版本运行时，数值计算差异也可能影响训练结果。若改动参数，请另存新结果，不要沿用旧报告数据。

## 数据与实现来源

- E. Alpaydin 与 C. Kaynak，1998，[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，UCI Machine Learning Repository，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图 1、图 4 从像素矩阵选取样本后重绘并标注。
- scikit-learn 1.7.2 的 [load_digits](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html) 是 UCI 原测试集的副本。本实验在该副本内重新分层划分，未按书写者分组。
- 模型使用 scikit-learn 的 [SVC](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html) 和 [MLPClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPClassifier.html)，图表由 Matplotlib 绘制。
- 使用 OpenAI Codex 辅助设计实验、编写和运行代码、核对结果、绘图和起草报告。
