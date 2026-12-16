"""单独测试风险词函数，输出投票、模型分数和候选片段。"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labeling.explicit_model import ExplicitRiskLF
from src.utils import load_config, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--text", required=True, help="待检查的帖子正文")
    args = parser.parse_args()
    settings = load_config(args.config)["labeling"]["explicit"]
    checkpoint = resolve_project_path(settings["checkpoint_path"])
    if not checkpoint.is_file():
        parser.error("风险词模型尚未训练，请先运行 python scripts/train_explicit_lf.py。")
    result = ExplicitRiskLF.load(checkpoint).explain(args.text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
