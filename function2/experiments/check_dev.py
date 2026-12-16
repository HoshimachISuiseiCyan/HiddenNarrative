"""在同一验证集比较两轮已保存的分类头。报告弱标签指标。"""
from argparse import ArgumentParser
from pathlib import Path
import sys

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detector import DATA, HEAD, Encoder, metrics, score_parts, signature
from prepare_data import read_split


def main():
    parser = ArgumentParser(description="验证集评分，可传入一个或多个分类头路径")
    parser.add_argument("models", nargs="*", type=Path)
    parser.add_argument("--try-attack", nargs="+", type=float, default=[], help="固定改写门槛，仅在验证集试算攻击门槛")
    args = parser.parse_args()
    if any(not 0 <= a <= 1 for a in args.try_attack):
        parser.error("门槛应在 0 到 1 之间")
    models = args.models or [HEAD]
    dev = read_split("dev")
    encoder = Encoder()
    harmless = dev.kind.ne("原写") & dev.label.eq(0)
    print(f"验证集 {len(dev)} 条，弱标签为无害的改写 {int(harmless.sum())} 条")
    for path in models:
        bundle = joblib.load(path)
        h, d, _ = score_parts(encoder, bundle, dev.text.tolist(), cache=True)
        a, b = bundle["cutoffs"]
        for a in dict.fromkeys([a, *args.try_attack]):
            pred = (h >= a) & (d >= b)
            m = metrics(dev.label, pred)
            print(f"{path.name} [{bundle['version'][:8]}]  攻击门槛 {a:.3f}  改写门槛 {b:.3f}")
            print(f"  F1 {m['f1']:.3f}  精确率 {m['precision']:.3f}  召回率 {m['recall']:.3f}"
                  f"  无害改写误报 {int(pred[harmless].sum())}/{int(harmless.sum())}")
        if signature(DATA / "dev.csv") != bundle["dev_hash"]:
            print("  注意：当前验证集和该版本选阈值时使用的数据不同。")


if __name__ == "__main__":
    main()

