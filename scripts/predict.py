"""对新帖生成五张票，再输出最终分类器判断。"""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labeling.learned_functions import function_versions, load_functions, vote_posts
from src.models.vote_classifier import load_vote_classifier, predict_votes
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="帖子正文。")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("请提供非空的帖子正文。")
    try:
        bundle = load_vote_classifier(load_config(args.config))
        functions = load_functions()
        if function_versions(functions) != bundle["function_versions"]:
            raise ValueError("标注函数已重训，请先运行 python scripts/train.py 刷新最终分类器。")
        voted = vote_posts(pd.DataFrame({"text": [args.text]}), functions)
        print(int(predict_votes(bundle, voted)[0]))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
