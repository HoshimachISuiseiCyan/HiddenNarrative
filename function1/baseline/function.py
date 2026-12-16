"""直接侮辱初版。用一般冒犯的正文标注近似直接侮辱。"""

import json
from pathlib import Path

import pandas as pd

from src.labeling.labeling_functions import RISK
from src.utils import resolve_project_path

from src.labeling.functions.common import FunctionSpec


def prepare_data(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """沿用 ToxiCN-MM 官方划分，有害正例必须单靠正文成立。"""
    directory = resolve_project_path("数据集/ToxiCN_MM-main/data")
    splits = []
    for split in ("train", "test"):
        path = directory / f"{split}_data_discription_2.0.json"
        rows = pd.DataFrame(json.loads(path.read_text(encoding="utf-8-sig")))
        positive = rows["label"].eq(1) & rows["text_modal"].eq(1) & rows["type"].eq(3)
        usable = positive | rows["label"].eq(0)
        splits.append(rows.loc[usable, ["text"]].assign(label=positive[usable].astype(int), source="ToxiCN-MM"))
    return splits[0], splits[1]


SPEC = FunctionSpec(
    "lf_direct_insult", "直接侮辱", "用 ToxiCN-MM 的正文一般冒犯标签近似直接侮辱。",
    Path(__file__).parent, RISK, prepare_data,
)
