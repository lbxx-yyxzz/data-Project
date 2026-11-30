# 实验三 图像分类

本目录包含 CIFAR-10 分类实验的训练、绘图和误分类分析代码。`train.py` 中的三个卷积块构成 CNN；基线与改进实验使用相同的模型、随机种子和训练/验证划分。改进实验只在训练图像上加入随机裁剪与水平翻转，并训练更久。验证集和测试集不使用随机增强。

## 环境与数据

- Python 3.13.3；实验时使用的包版本见 `requirements.txt`。
- 在本目录运行 `python3 -m pip install -r requirements.txt` 安装依赖。PyTorch 的安装也可按[官方说明](https://pytorch.org/get-started/locally/)选择适合本机的命令。
- 首次运行 `train.py` 会把 CIFAR-10 下载到本目录的 `data/`。代码使用 [PaddlePaddle 所用的公开镜像](https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/dataset/cifar.py)，`torchvision` 仍会按原始数据集的 MD5 校验文件。
- 如果本机已有 torchvision 格式的数据，可在运行前设置 `CIFAR10_DATA_DIR` 为该数据目录的绝对路径。

`data/`、训练生成的 `results/`、模型权重、缓存和虚拟环境已列入 `.gitignore`，不要上传到 GitHub。官方训练集 50,000 张，程序以种子 42 固定划分为训练集 45,000 张和验证集 5,000 张；测试集 10,000 张只在选定最佳验证模型后评估。

## 复现实验

在 `project3/` 目录的终端运行：

```bash
python train.py --quick-check
python train.py --epochs 5
python plot_results.py
python analyze_errors.py

python train.py --augment --epochs 10 --output results/augmented
python plot_results.py --results results/augmented
python analyze_errors.py --results results/augmented
```

`--quick-check` 仅使用每组一个批次检查代码流程，不产生正式结果。训练过程每轮打印 loss 和 accuracy，并保存验证准确率最高的模型。`results/` 中的 CSV、SVG、PNG 和 `.pt` 文件均由脚本生成；曲线、混淆矩阵和误分类图片可用于撰写报告。

本次实验记录：基线 5 轮最佳验证准确率 73.58%，测试准确率 73.55%；增强实验 10 轮最佳验证准确率 75.92%，测试准确率 75.91%。由于训练轮数不同，最终测试差值不能只归因于数据增强；相同的第 5 轮验证准确率分别为 72.52% 和 74.10%。

## 文件

| 文件 | 用途 |
| --- | --- |
| `train.py` | 数据划分、CNN、训练、验证与测试评估 |
| `plot_results.py` | 根据 CSV 绘制 loss、accuracy 曲线与混淆矩阵 |
| `analyze_errors.py` | 从测试集选取误分类样本并生成图片 |
| `requirements.txt` | 记录实验使用的 Python 包版本 |
| `.gitignore` | 排除数据集、模型权重与生成结果 |
