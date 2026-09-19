# 实验一：新闻文本分类

代码仓库：https://github.com/lbxx-yyxzz/data-Project1

本项目使用 TF-IDF 表示文本，对比多项式朴素贝叶斯、线性 SVM 和逻辑回归的多组超参数。数据按标签分层划分为训练集和验证集，使用验证集 macro-F1 选择最优方案（accuracy 用于同分破平局），然后用全部有标签数据重新训练并生成测试集预测。

## 环境

Python 3.10 或更高版本，依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 运行

在项目目录执行完整参数对比：

```bash
python draft_main.py
```

快速检查数据和代码流程（每类模型只跑一组参数）：

```bash
python draft_main.py --quick --output-dir outputs_quick --predictions predictions_quick.csv
```

可用 `python draft_main.py --help` 查看数据路径、输出路径、随机种子和验证集比例等参数。

## 输出

- `predictions.csv`：最优模型对无标签测试集的预测，单列、无表头，可用于提交。
- `outputs/validation_results.csv`：所有模型/参数的 accuracy、macro-F1 和耗时，已按验证结果降序排列。
- `outputs/best_confusion_matrix.csv`：最优方案在验证集上的混淆矩阵。
- `outputs/best_classification_report.json`：各类别 precision、recall 和 F1，可用于分类性能分析。
- `outputs/experiment_config.json`：数据划分、随机种子、TF-IDF 配置和最优模型，便于复现。

## 实验规范

- 默认随机种子为 42，且按标签分层划分 80% 训练集和 20% 验证集。
- TF-IDF 的词表和 IDF 只在训练子集上拟合，验证集和测试集不参与调参，避免数据泄漏。
- 最优方案确定后，才使用全量有标签数据重新拟合 TF-IDF 和模型。
- 实验报告不超过 2 页，并在开头放置代码仓库链接。报告需要概括问题/假设、数据划分、模型原理、参数对比、图表、错误分析、结论和局限性。
- 最终压缩包解压后应直接包含实验报告 PDF 和 `prediction.csv`，不再嵌套文件夹。
