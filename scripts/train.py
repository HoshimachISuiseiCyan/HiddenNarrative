"""训练最终分类器。五张离散票作为输入，人工标签作为目标。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.vote_classifier import output_directory, train_vote_classifier
from src.utils import load_config, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--manual", nargs="?", const="", help="改用自有人工标注 CSV，可指定路径。")
    args = parser.parse_args()
    config = load_config(args.config)
    manual = None
    if args.manual is not None:
        manual = resolve_project_path(args.manual or config["data"]["manual_labeled_path"])
    try:
        bundle = train_vote_classifier(config, manual)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    metrics = bundle["metrics"]
    print(f"人工标签来源：{bundle['data_origin']}")
    print(f"训练 {metrics['train_sample_count']} 条，测试 {metrics['test_sample_count']} 条，F1 {metrics['f1']:.4f}")
    csv_name = bundle["posts_csv"]
    if csv_name != "posts.csv":
        print("原 posts.csv 当前无法替换，已把本次数据保存到新文件。")
    print(f"训练和测试用到的正文、投票、标签及来源：{output_directory(config) / csv_name}")


if __name__ == "__main__":
    main()
