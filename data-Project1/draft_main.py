"""实验一：基于 TF-IDF 的新闻文本分类。

流程：分层划分训练/验证集 -> 仅在训练子集拟合 TF-IDF ->
对比多个模型和参数 -> 用验证集 macro-F1 选型 -> 全量训练 -> 测试集预测。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

RANDOM_SEED = 42
VALID_SIZE = 0.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TF-IDF 新闻文本分类实验")
    parser.add_argument("--train", type=Path, default=Path("train_data.csv"))
    parser.add_argument("--test", type=Path, default=Path("test_data_unlabeled.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--predictions", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--valid-size", type=float, default=VALID_SIZE)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="只运行每个模型的一组基线参数，用于快速检查流程",
    )
    return parser.parse_args()


def load_data(train_path: Path, test_path: Path) -> tuple[list[str], np.ndarray, list[str]]:
    """读取并校验训练集与无标签测试集。"""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    required_train = {"text", "target"}
    if not required_train.issubset(train_df.columns):
        raise ValueError(f"训练集必须包含列: {sorted(required_train)}")
    if "text" not in test_df.columns:
        raise ValueError("测试集必须包含 text 列")
    if train_df[["text", "target"]].isna().any().any() or test_df["text"].isna().any():
        raise ValueError("数据中存在缺失文本或标签，请先明确缺失值处理策略")

    return (
        train_df["text"].astype(str).tolist(),
        train_df["target"].to_numpy(),
        test_df["text"].astype(str).tolist(),
    )


def build_experiments(seed: int, quick: bool) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    """定义对照实验；所有参数候选都在验证前明确列出。"""
    experiments = [
        ("MultinomialNB", MultinomialNB(), {"alpha": [0.1, 0.5, 1.0]}),
        (
            "LinearSVM",
            LinearSVC(random_state=seed, max_iter=5000),
            {"C": [0.1, 0.5, 1.0, 2.0]},
        ),
        (
            "LogisticRegression",
            LogisticRegression(random_state=seed, max_iter=2000, solver="lbfgs"),
            {"C": [0.1, 0.5, 1.0, 2.0]},
        ),
    ]
    if quick:
        return [(name, model, {key: [values[0]] for key, values in grid.items()})
                for name, model, grid in experiments]
    return experiments


def evaluate_candidates(
    x_train_tfidf: Any,
    y_train: np.ndarray,
    x_valid_tfidf: Any,
    y_valid: np.ndarray,
    experiments: list[tuple[str, Any, dict[str, list[Any]]]],
) -> tuple[pd.DataFrame, Any, dict[str, Any], np.ndarray]:
    """公平对比所有候选，主指标为 macro-F1，次指标为 accuracy。"""
    rows: list[dict[str, Any]] = []
    best: tuple[float, float, Any, dict[str, Any], np.ndarray] | None = None

    for model_name, estimator, param_grid in experiments:
        for params in ParameterGrid(param_grid):
            model = clone(estimator).set_params(**params)
            start = time.perf_counter()
            model.fit(x_train_tfidf, y_train)
            pred = model.predict(x_valid_tfidf)
            elapsed = time.perf_counter() - start
            macro_f1 = f1_score(y_valid, pred, average="macro")
            accuracy = accuracy_score(y_valid, pred)
            rows.append(
                {
                    "model": model_name,
                    "params": json.dumps(params, ensure_ascii=False, sort_keys=True),
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "fit_predict_seconds": elapsed,
                }
            )
            print(
                f"{model_name:20s} {params!s:18s} "
                f"accuracy={accuracy:.4f} macro_f1={macro_f1:.4f} time={elapsed:.2f}s"
            )
            score = (macro_f1, accuracy)
            if best is None or score > best[:2]:
                best = (macro_f1, accuracy, model, {"model": model_name, **params}, pred)

    assert best is not None
    results = pd.DataFrame(rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False, ignore_index=True
    )
    return results, best[2], best[3], best[4]


def main() -> None:
    args = parse_args()
    if not 0.0 < args.valid_size < 1.0:
        raise ValueError("--valid-size 必须介于 0 和 1 之间")

    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    texts, labels, test_texts = load_data(args.train, args.test)
    x_train, x_valid, y_train, y_valid = train_test_split(
        texts,
        labels,
        test_size=args.valid_size,
        random_state=args.seed,
        stratify=labels,
    )
    print(
        f"数据加载完成：训练 {len(x_train)}，验证 {len(x_valid)}，"
        f"无标签测试 {len(test_texts)}，随机种子 {args.seed}"
    )

    # 仅用训练子集学习词表和 IDF，避免验证集泄漏。
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
        max_df=0.95,
        min_df=2,
        max_features=30_000,
        ngram_range=(1, 2),
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_valid_tfidf = vectorizer.transform(x_valid)

    results, best_model, best_config, best_valid_pred = evaluate_candidates(
        x_train_tfidf,
        y_train,
        x_valid_tfidf,
        y_valid,
        build_experiments(args.seed, args.quick),
    )
    results.to_csv(args.output_dir / "validation_results.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y_valid, best_valid_pred),
        index=[f"true_{label}" for label in np.unique(labels)],
        columns=[f"pred_{label}" for label in np.unique(labels)],
    ).to_csv(args.output_dir / "best_confusion_matrix.csv")
    with (args.output_dir / "best_classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(
            classification_report(y_valid, best_valid_pred, output_dict=True),
            f,
            ensure_ascii=False,
            indent=2,
        )
    with (args.output_dir / "experiment_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "random_seed": args.seed,
                "valid_size": args.valid_size,
                "split": "stratified",
                "selection_metric": "macro_f1 (accuracy as tie-breaker)",
                "best_model": best_config,
                "tfidf": vectorizer.get_params(),
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    print(f"\n最优验证配置: {best_config}")
    print(results.head().to_string(index=False))

    # 方案锁定后才使用全部有标签数据重新拟合，测试集不参与选型。
    final_vectorizer = clone(vectorizer)
    x_all_tfidf = final_vectorizer.fit_transform(texts)
    x_test_tfidf = final_vectorizer.transform(test_texts)
    final_model = clone(best_model)
    final_model.fit(x_all_tfidf, labels)
    test_predictions = final_model.predict(x_test_tfidf)
    pd.DataFrame(test_predictions).to_csv(args.predictions, index=False, header=False)
    print(f"已生成 {args.predictions}，共 {len(test_predictions)} 行（无表头）。")


if __name__ == "__main__":
    main()
