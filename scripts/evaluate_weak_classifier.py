"""评估无人工标注版，在共享人工测试集上计算指标。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.weak_classifier import evaluate_weak_classifier
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    try:
        result = evaluate_weak_classifier(load_config(args.config))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    metrics = result["metrics"]
    print(f"人工测试来源 {result['origin']}，共 {metrics['test_sample_count']:,} 条")
    print(f"准确率 {metrics['accuracy']:.2%}，精确率 {metrics['precision']:.2%}，"
          f"召回率 {metrics['recall']:.2%}，F1 {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
