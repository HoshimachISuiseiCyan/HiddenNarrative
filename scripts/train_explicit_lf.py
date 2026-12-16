"""单独训练 lf_explicit，保存模型、数据规模与独立测试结果。"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_posts_csv
from src.labeling.explicit_model import fit_explicit_model
from src.labeling.explicit_training import (
    evaluate_explicit, load_explicit_splits, score_posts, select_threshold, train_with_pseudo_labels,
)
from src.utils import load_config, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--unlabeled", help="可选：用这个未标注 CSV 尝试一轮伪标签训练")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config["labeling"]["explicit"]
    seed = config["random_seed"]
    train, dev, test = load_explicit_splits(resolve_project_path(settings["cold_dir"]),
                                            resolve_project_path(settings["toxi_dir"]), seed)
    print(f"已准备训练 {len(train)} 条、验证 {len(dev)} 条、测试 {len(test)} 条。开始训练…", flush=True)
    model = fit_explicit_model(train["text"], train["label"], seed)
    pseudo_info = None
    if args.unlabeled:
        raw = load_posts_csv(resolve_project_path(args.unlabeled))
        manual_path = resolve_project_path(config["data"]["manual_labeled_path"])
        # 过滤整个项目的人工数据，避免伪标签训练间接接触项目的人工测试集。
        manual = load_posts_csv(manual_path) if manual_path.is_file() else None
        model, pseudo_info = train_with_pseudo_labels(model, train, dev, test, raw, manual, seed)
    threshold = select_threshold(dev["label"], score_posts(model, dev["text"]))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    report = {
        "run_id": run_id, "random_seed": seed, "sklearn_version": sklearn.__version__,
        "threshold": threshold, "datasets": {"cold": settings["cold_dir"], "toxi_v2": settings["toxi_dir"]},
        "training_counts": train.groupby("source").size().to_dict(),
        "validation": evaluate_explicit(model, dev, threshold),
        "test": evaluate_explicit(model, test, threshold),
        "self_training": pseudo_info,
        "evaluation_unit": "post (abstention = not flagged); no gold spans",
    }
    checkpoint = resolve_project_path(settings["checkpoint_path"])
    report_path = resolve_project_path(settings["reports_dir"]) / f"{run_id}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # 临时文件写完后再替换，避免训练中断时留下半写入的模型。
    with TemporaryDirectory(dir=checkpoint.parent) as directory:
        temporary_path = Path(directory) / checkpoint.name
        joblib.dump({"lf_name": "lf_explicit", "version": 2, "model": model,
                     "threshold": threshold, "report": report}, temporary_path, compress=3)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(checkpoint)
    print(f"风险词模型：{checkpoint}\n独立评估报告：{report_path}\n投票阈值：{threshold:.4f}")
    for source, metrics in report["test"].items():
        print(f"{source} 测试集（{metrics['n']} 条）：Precision={metrics['precision']:.4f}，"
              f"Recall={metrics['recall']:.4f}，F1={metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
