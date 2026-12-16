"""变体攻击初版。用配对原文和改写训练。"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.labeling.explicit_training import text_key
from src.labeling.labeling_functions import RISK

from src.labeling.functions.common import FunctionSpec


def prepare_data(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """原文和全部变体一起划分，保留原文及无害改写作为反例。"""
    root = Path(__file__).resolve().parents[1] / "data" / "source" / "ToxiCloakCN"
    originals = pd.read_csv(root / "base_data.tsv", sep="\t", keep_default_na=False)
    groups = originals["content"].map(text_key)
    parts = [pd.DataFrame({"text": originals["content"], "label": 0, "pair_id": groups,
                           "source": "ToxiCloakCN/base"})]
    variants = [
        ("Only_Keywords/homo_keyword.csv", ",", "text", "label"),
        ("Only_Keywords/emoji_keyword.csv", ",", "text", "label"),
        ("Full_Perturbation/homo_full.tsv", "\t", "content", "toxic"),
        ("Full_Perturbation/emoji_full.tsv", "\t", "content", "toxic"),
    ]
    for file, separator, text_column, label_column in variants:
        rows = pd.read_csv(root / file, sep=separator, keep_default_na=False)
        if not rows[label_column].equals(originals["toxic"]):
            raise ValueError(f"变体文件与原文的标签顺序不一致：{file}")
        changed = rows[text_column].map(text_key).ne(groups)
        parts.append(pd.DataFrame({"text": rows.loc[changed, text_column], "label": rows.loc[changed, label_column],
                                   "pair_id": groups[changed], "source": f"ToxiCloakCN/{Path(file).stem}"}))

    pairs = pd.DataFrame({"pair_id": groups, "toxic": originals["toxic"]}).groupby("pair_id")["toxic"].max()
    pairs = pairs[pairs.index != ""]
    train_groups, test_groups = train_test_split(
        pairs.index.to_numpy(), test_size=0.25, random_state=seed, stratify=pairs.to_numpy()
    )
    examples = pd.concat(parts, ignore_index=True)
    return examples[examples["pair_id"].isin(train_groups)], examples[examples["pair_id"].isin(test_groups)]


SPEC = FunctionSpec(
    "lf_variant_attack", "变体攻击", "从 ToxiCloakCN 学习谐音、表情等改写中的攻击线索。",
    Path(__file__).parent, RISK, prepare_data,
)
