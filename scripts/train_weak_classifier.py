"""复用已有帖子五票训练无人工标注版分类器。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.weak_text_classifier import checkpoint_path, train_weak_classifier
from src.utils import load_config, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--input", help="已有逐帖投票 CSV。默认使用共享投票快照的训练部分。")
    args = parser.parse_args()
    config = load_config(args.config)
    input_path = resolve_project_path(args.input) if args.input else None
    try:
        bundle = train_weak_classifier(config, input_path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    report = bundle["report"]
    print(f"来源：{bundle['origin']}")
    print(f"弱标签训练集 {report['training_count']} 条，非风险 {report['train_safe']} 条，风险 {report['train_risk']} 条")
    print(f"模型已保存：{checkpoint_path(config)}")


if __name__ == "__main__":
    main()
