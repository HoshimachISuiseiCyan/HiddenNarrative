"""批量投票统计与旧代码的融合导入入口。"""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from .fusion.majority import aggregate_labels, aggregate_majority_vote
from .labeling_functions import ABSTAIN, RISK, SAFE


def calculate_labeling_statistics(voted_posts: pd.DataFrame, function_names: list[str]) -> dict[str, object]:
    """统计覆盖率、各类投票数、两两重叠量与融合标签分布。"""
    total_rows = len(voted_posts)
    if total_rows == 0:
        raise ValueError("无法统计空数据。")

    function_stats: dict[str, dict[str, float | int]] = {}
    for name in function_names:
        votes = voted_posts[name]
        valid_count = int(votes.isin([RISK, SAFE]).sum())
        function_stats[name] = {
            "coverage_count": valid_count,
            "coverage_rate": round(valid_count / total_rows, 4),
            "risk_votes": int((votes == RISK).sum()),
            "safe_votes": int((votes == SAFE).sum()),
        }

    overlap: dict[str, int] = {}
    for left_name, right_name in combinations(function_names, 2):
        both_voted = voted_posts[[left_name, right_name]].isin([RISK, SAFE]).all(axis=1)
        overlap[f"{left_name}__{right_name}"] = int(both_voted.sum())

    weak_labels = voted_posts["weak_label"] if "weak_label" in voted_posts.columns else pd.Series(dtype="int8")
    return {
        "total_posts": total_rows,
        "functions": function_stats,
        "overlap_counts": overlap,
        "weak_labels": {
            "generated_count": int(weak_labels.isin([RISK, SAFE]).sum()),
            "abstain_count": int((weak_labels == ABSTAIN).sum()),
            "risk_count": int((weak_labels == RISK).sum()),
            "safe_count": int((weak_labels == SAFE).sum()),
        },
    }
