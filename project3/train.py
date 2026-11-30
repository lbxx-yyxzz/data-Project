"""CIFAR-10 图像分类：数据划分、CNN 训练和测试评估。"""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CIFAR10_DATA_DIR", ROOT / "data")).expanduser()
OUTPUT_DIR = ROOT / "results"
CIFAR10_MIRROR = "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz"


class SimpleCNN(nn.Module):
    """三个卷积块提取图像特征，最后映射到 10 个类别。"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def make_loaders(batch_size, seed, quick_check, augment):
    # 使用 PaddlePaddle 公开的同一 CIFAR-10 压缩包镜像；torchvision 会核验 MD5。
    datasets.CIFAR10.url = CIFAR10_MIRROR
    # 验证集和测试集不使用随机增强，确保评估结果稳定。
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ]) if augment else transform
    train_all = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_transform)
    val_all = datasets.CIFAR10(DATA_DIR, train=True, download=False, transform=transform)
    test = datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=transform)

    # 固定随机种子：每次运行都得到相同的 45,000 / 5,000 划分。
    indices = torch.randperm(len(train_all), generator=torch.Generator().manual_seed(seed))
    train_indices, val_indices = indices[:45000].tolist(), indices[45000:].tolist()
    if quick_check:
        train_indices = train_indices[:batch_size]
        val_indices = val_indices[:batch_size]
        test = Subset(test, range(batch_size))
    train = Subset(train_all, train_indices)
    val = Subset(val_all, val_indices)

    def loader(dataset, shuffle):
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    return loader(train, True), loader(val, False), loader(test, False), train_all.classes


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total_count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total_count += len(labels)
    return total_loss / total_count, total_correct / total_count


def test_model(model, loader, classes, device, output_dir):
    model.eval()
    confusion = np.zeros((10, 10), dtype=int)
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu().numpy()
            for actual, predicted in zip(labels.numpy(), predictions):
                confusion[actual, predicted] += 1
    total = confusion.sum()
    print(f"测试集总准确率: {confusion.trace() / total:.2%}")
    for name, correct, count in zip(classes, confusion.diagonal(), confusion.sum(axis=1)):
        print(f"  {name:>10}: {correct / count:.2%} ({correct}/{count})")
    with (output_dir / "confusion_matrix.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *classes])
        for name, row in zip(classes, confusion):
            writer.writerow([name, *row])
    print(f"混淆矩阵已保存: {output_dir / 'confusion_matrix.csv'}")


def main():
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 CNN")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="训练集随机裁剪和水平翻转")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="结果保存目录")
    parser.add_argument("--quick-check", action="store_true", help="每组只跑一个批次，检查流程")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs 和 batch-size 必须为正整数")
    if args.quick_check:
        args.epochs = 1

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"设备: {device}; 数据目录: {DATA_DIR}")
    train_loader, val_loader, test_loader, classes = make_loaders(
        args.batch_size, args.seed, args.quick_check, args.augment
    )
    print(f"训练/验证/测试: {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")

    model = SimpleCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    if not args.quick_check:
        args.output.mkdir(parents=True, exist_ok=True)
        history = (args.output / "history.csv").open("w", newline="")
        writer = csv.writer(history)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
    best_accuracy = -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
            print(
                f"第 {epoch}/{args.epochs} 轮 | "
                f"训练 loss={train_loss:.4f}, acc={train_accuracy:.2%} | "
                f"验证 loss={val_loss:.4f}, acc={val_accuracy:.2%}",
                flush=True,
            )
            if not args.quick_check:
                writer.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy])
                history.flush()
                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    torch.save(model.state_dict(), args.output / "best_model.pt")
    finally:
        if not args.quick_check:
            history.close()

    if args.quick_check:
        print("快速检查通过。正式训练时运行: python train.py --epochs 5")
        return

    # 测试集只在模型选择完成后使用，不参与调参。
    model.load_state_dict(torch.load(args.output / "best_model.pt", map_location=device, weights_only=True))
    test_model(model, test_loader, classes, device, args.output)
    print(f"训练记录已保存: {args.output / 'history.csv'}")


if __name__ == "__main__":
    main()
