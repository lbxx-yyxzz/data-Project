"""找出测试集误分类图片，生成便于写报告的样本图。"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import DATA_DIR, OUTPUT_DIR, SimpleCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test = datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=transform)
    loader = DataLoader(test, batch_size=128, shuffle=False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(args.results / "best_model.pt", map_location=device, weights_only=True))
    model.eval()

    # 每个真实类别最多取 2 张，避免只展示前几个类别的错误。
    examples = []
    per_class = [0] * 10
    with torch.no_grad():
        for start, (images, labels) in enumerate(loader):
            predictions = model(images.to(device)).argmax(1).cpu().tolist()
            for offset, (actual, predicted) in enumerate(zip(labels.tolist(), predictions)):
                if actual != predicted and per_class[actual] < 2:
                    examples.append((start * 128 + offset, actual, predicted))
                    per_class[actual] += 1
            if all(count == 2 for count in per_class):
                break

    columns, tile_width, tile_height = 5, 160, 170
    rows = (len(examples) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    with (args.results / "error_examples.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["test_index", "actual", "predicted"])
        for position, (index, actual, predicted) in enumerate(examples):
            x = (position % columns) * tile_width
            y = (position // columns) * tile_height
            original = Image.fromarray(test.data[index]).resize((128, 128), Image.Resampling.NEAREST)
            sheet.paste(original, (x + 16, y + 4))
            draw.text((x + 8, y + 136), f"True: {test.classes[actual]}", fill="black")
            draw.text((x + 8, y + 152), f"Pred: {test.classes[predicted]}", fill="#b91c1c")
            writer.writerow([index, test.classes[actual], test.classes[predicted]])
    sheet.save(args.results / "error_examples.png")
    print(f"已保存 {len(examples)} 张误分类样本：{args.results / 'error_examples.png'}")


if __name__ == "__main__":
    main()
