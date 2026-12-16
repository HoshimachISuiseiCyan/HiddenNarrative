"""在最终分类器保存的人工测试集上重新计算指标。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import save_metrics
from src.models.vote_classifier import evaluate_vote_classifier, load_vote_classifier, output_directory
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        metrics = evaluate_vote_classifier(load_vote_classifier(config))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    save_metrics(metrics, output_directory(config) / "metrics.json")
    print(f"人工测试集 {metrics['test_sample_count']} 条，准确率 {metrics['accuracy']:.4f}，F1 {metrics['f1']:.4f}")
    print(f"混淆矩阵（行是真实标签，列是预测标签）{metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
