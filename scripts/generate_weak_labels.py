"""训练好的五个函数按正文批量投票，并融合成三值弱标签。"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_posts_csv
from src.labeling.fusion.majority import aggregate_labels
from src.labeling.label_aggregator import calculate_labeling_statistics
from src.labeling.local_llm import local_functions
from src.labeling.learned_functions import FUNCTIONS, function_versions, load_functions, vote_posts
from src.utils import load_config, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="待标注 CSV，默认取配置中的 raw_posts_path。")
    parser.add_argument("--output", help="输出 CSV，默认取配置中的 weak_labeled_path。")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--method", choices=["hard"], default="hard", help="当前版本使用离散投票。")
    parser.add_argument("--backend", choices=["learned", "local-llm"], default="learned", help="函数推理引擎。")
    args = parser.parse_args()

    config = load_config(args.config)
    data = config["data"]
    input_path = resolve_project_path(args.input or data["raw_posts_path"])
    default_output = "data/processed/local_llm_votes.csv" if args.backend == "local-llm" else data["weak_labeled_path"]
    output_path = resolve_project_path(args.output or default_output)
    try:
        raw = load_posts_csv(input_path)
        engine = local_functions(config) if args.backend == "local-llm" else nullcontext(load_functions())
        with engine as functions:
            posts = vote_posts(raw, functions)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    function_names = list(FUNCTIONS)
    labeled = aggregate_labels(posts, function_names, config["labeling"]["min_votes"])
    statistics = calculate_labeling_statistics(labeled, function_names)
    statistics.update(method="local_llm_hard" if args.backend == "local-llm" else "learned_hard", function_versions=function_versions(functions))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(output_path, index=False, encoding="utf-8-sig")
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary_path.write_text(json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"弱标签 CSV 已保存：{output_path}")
    print(f"统计结果已保存：{summary_path}")
    print(f"有效弱标签数量：{statistics['weak_labels']['generated_count']}")


if __name__ == "__main__":
    main()
