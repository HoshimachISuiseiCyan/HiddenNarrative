"""使用五个函数的离散票生成弱标签。"""

import pandas as pd

from ..labeling_functions import ABSTAIN, RISK, SAFE


def aggregate_majority_vote(votes: pd.Series, min_votes: int = 1) -> int:
    """只计有效票。平票、无票或票数不足时弃权。"""
    valid = votes[votes.isin([RISK, SAFE])]
    if len(valid) < min_votes:
        return ABSTAIN
    risk_count = int(valid.eq(RISK).sum())
    safe_count = len(valid) - risk_count
    if risk_count == safe_count:
        return ABSTAIN
    return RISK if risk_count > safe_count else SAFE


def aggregate_labels(voted_posts: pd.DataFrame, function_names: list[str], min_votes: int = 1) -> pd.DataFrame:
    """给含各函数投票的表添加一列 weak_label。"""
    if min_votes < 1:
        raise ValueError("min_votes 必须大于或等于 1。")
    missing = [name for name in function_names if name not in voted_posts.columns]
    if missing:
        raise ValueError(f"缺少标注函数投票列：{', '.join(missing)}")
    result = voted_posts.copy()
    result["weak_label"] = result[function_names].apply(
        aggregate_majority_vote, axis=1, min_votes=min_votes
    ).astype("int8")
    return result
