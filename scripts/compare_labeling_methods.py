"""训练各词典函数的独立分数模型，并在同一人工测试集上比较两种方法。"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_posts_csv
from src.evaluation.lf_comparison import compare_labeling_methods
from src.labeling.configured_functions import load_configured_function
from src.labeling.labeling_functions import DICTIONARY_KEYS
from src.labeling.risk_scoring import score_settings
from src.utils import load_config, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--manual", help="覆盖配置中的人工标注文件")
    args = parser.parse_args()
    config = load_config(args.config)
    manual = resolve_project_path(args.manual or config["data"]["manual_labeled_path"])
    posts = load_posts_csv(manual, require_label=True)
    functions = {name: load_configured_function(config, name) for name in DICTIONARY_KEYS}
    threshold, directory = score_settings(config)
    report, predictions, calibrations = compare_labeling_methods(
        posts, functions, test_size=config["training"]["test_size"], seed=config["random_seed"],
        threshold=threshold, min_votes=config["labeling"]["min_votes"],
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    run_dir = directory / run_id
    run_dir.mkdir(parents=True)
    report.update(run_id=run_id, manual_file=str(manual))
    predictions.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = json.dumps({"run_id": run_id, "demo_data": report["demo_data"], "functions": calibrations},
                         ensure_ascii=False, indent=2)
    (run_dir / "scoring.json").write_text(payload, encoding="utf-8")
    tmp = directory / f"{run_id}.tmp"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(directory / "active.json")
    print(f"对比报告和逐帖结果已保存至 {run_dir}")
    if report["demo_data"]:
        print("本次包含 demo_only 样本，结果仅供流程验证。")
    print(f"测试集 {report['test_n']} 条，融合 F1：硬投票 {report['combined']['hard']['f1']:.3f}，"
          f"风险分数 {report['combined']['score']['f1']:.3f}")


if __name__ == "__main__":
    main()
