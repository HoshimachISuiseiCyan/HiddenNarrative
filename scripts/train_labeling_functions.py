"""独立训练一个标注函数，或依次训练全部五个。"""

import argparse
import joblib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labeling.functions.common import train_function
from src.labeling.learned_functions import FUNCTIONS
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--function", choices=["all", *FUNCTIONS], default="all")
    parser.add_argument("--if-missing", action="store_true", help="保留带训练数据记录的模型，只补齐缺少或旧版的模型。")
    args = parser.parse_args()
    functions = FUNCTIONS.values() if args.function == "all" else [FUNCTIONS[args.function]]
    seed = load_config()["random_seed"]
    for spec in functions:
        if args.if_missing and spec.checkpoint.is_file() and joblib.load(spec.checkpoint).get("version"):
            continue
        print(f"正在训练 {spec.title} …", flush=True)
        report = train_function(spec, seed)
        print(f"{spec.title} · 训练 {report['train_n']} 条 · 测试 {report['test_n']} 条 · F1 {report['f1']:.4f}")
        print(f"结果目录：{spec.directory}")


if __name__ == "__main__":
    main()
