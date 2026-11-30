"""把训练记录和混淆矩阵绘制为 SVG，无需额外安装绘图库。"""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape


RESULTS = Path(__file__).resolve().parent / "results"


def line_chart(rows, left_key, right_key, title, filename, percent=False):
    width, height = 700, 400
    left, top, chart_width, chart_height = 75, 65, 550, 270
    values = [float(row[key]) for row in rows for key in (left_key, right_key)]
    minimum = 0 if percent else min(0, min(values))
    maximum = 1 if percent else max(values) * 1.05
    if maximum == minimum:
        maximum = minimum + 1

    def points(key):
        result = []
        for index, row in enumerate(rows):
            x = left + chart_width * index / max(1, len(rows) - 1)
            y = top + chart_height * (1 - (float(row[key]) - minimum) / (maximum - minimum))
            result.append(f"{x:.1f},{y:.1f}")
        return " ".join(result)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="35" font-family="Arial" font-size="22">{escape(title)}</text>',
    ]
    for tick in range(5):
        y = top + chart_height * tick / 4
        value = maximum - (maximum - minimum) * tick / 4
        label = f"{value:.0%}" if percent else f"{value:.2f}"
        parts.extend([
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_width}" y2="{y:.1f}" stroke="#dddddd"/>',
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{label}</text>',
        ])
    for index, row in enumerate(rows):
        x = left + chart_width * index / max(1, len(rows) - 1)
        parts.append(f'<text x="{x:.1f}" y="{top + chart_height + 25}" text-anchor="middle" font-family="Arial" font-size="13">{row["epoch"]}</text>')
    for key, color, label in ((left_key, "#2563eb", "Train"), (right_key, "#e8792e", "Validation")):
        parts.append(f'<polyline points="{points(key)}" fill="none" stroke="{color}" stroke-width="3"/>')
        legend_x = left + (0 if key == left_key else 150)
        parts.append(f'<line x1="{legend_x}" y1="{height - 25}" x2="{legend_x + 30}" y2="{height - 25}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 38}" y="{height - 20}" font-family="Arial" font-size="14">{label}</text>')
    parts.append('</svg>')
    (RESULTS / filename).write_text("\n".join(parts), encoding="utf-8")


def confusion_chart(classes, matrix):
    width, height, cell, left, top = 760, 610, 48, 145, 105
    max_count = max(max(row) for row in matrix)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="145" y="40" font-family="Arial" font-size="22">CIFAR-10 Confusion Matrix</text>',
        '<text x="145" y="70" font-family="Arial" font-size="14">Rows: actual class; columns: predicted class</text>',
    ]
    for index, name in enumerate(classes):
        x = left + index * cell + cell / 2
        y = top + index * cell + cell / 2
        parts.append(f'<text x="{x}" y="{top - 12}" text-anchor="middle" font-family="Arial" font-size="10">{escape(name)}</text>')
        parts.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="12">{escape(name)}</text>')
        for column, count in enumerate(matrix[index]):
            intensity = count / max_count if max_count else 0
            blue = int(255 - 165 * intensity)
            fill = f"rgb({blue},{blue + int(12 * intensity)},{255})"
            x0, y0 = left + column * cell, top + index * cell
            parts.append(f'<rect x="{x0}" y="{y0}" width="{cell}" height="{cell}" fill="{fill}" stroke="white"/>')
            parts.append(f'<text x="{x0 + cell/2}" y="{y0 + cell/2 + 5}" text-anchor="middle" font-family="Arial" font-size="13">{count}</text>')
    parts.append('</svg>')
    (RESULTS / "confusion_matrix.svg").write_text("\n".join(parts), encoding="utf-8")


def main():
    global RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    RESULTS = args.results
    with (RESULTS / "history.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("history.csv 没有训练记录")
    line_chart(rows, "train_loss", "val_loss", "Loss by Epoch", "loss.svg")
    line_chart(rows, "train_accuracy", "val_accuracy", "Accuracy by Epoch", "accuracy.svg", percent=True)
    with (RESULTS / "confusion_matrix.csv").open(newline="") as file:
        table = list(csv.reader(file))
    confusion_chart(table[0][1:], [[int(value) for value in row[1:]] for row in table[1:]])
    print(f"图表已保存到 {RESULTS}: loss.svg、accuracy.svg、confusion_matrix.svg")


if __name__ == "__main__":
    main()
