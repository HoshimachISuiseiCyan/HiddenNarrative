"""数据读取与基础预处理模块测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import DataValidationError, load_posts_csv, preprocess_posts


class DataModuleTests(unittest.TestCase):
    def _write_csv(self, frame: pd.DataFrame) -> Path:
        temporary_file = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        temporary_file.close()
        path = Path(temporary_file.name)
        frame.to_csv(path, index=False, encoding="utf-8")
        self.addCleanup(path.unlink)
        return path

    def test_load_optional_context_and_preserve_symbols(self) -> None:
        path = self._write_csv(pd.DataFrame({"id": ["p1"], "text": ["  xswl 😂  abcd  "]}))
        posts = load_posts_csv(path)
        self.assertEqual(posts.loc[0, "text"], "xswl 😂 abcd")
        self.assertEqual(posts.loc[0, "context"], "")
        self.assertTrue(pd.isna(posts.loc[0, "label"]))

    def test_invalid_labeled_rows_are_dropped(self) -> None:
        path = self._write_csv(
            pd.DataFrame({"id": ["p1", "p2"], "text": ["正常内容", "无效标签"], "label": [0, 3]})
        )
        with self.assertWarns(UserWarning):
            posts = load_posts_csv(path, require_label=True)
        self.assertEqual(posts["id"].tolist(), ["p1"])
        self.assertEqual(posts["label"].tolist(), [0])

    def test_existing_label_column_is_always_validated(self) -> None:
        path = self._write_csv(
            pd.DataFrame({"id": ["p1", "p2"], "text": ["可用", "标签错误"], "label": [1, "unknown"]})
        )
        with self.assertWarns(UserWarning):
            posts = load_posts_csv(path)
        self.assertEqual(posts["id"].tolist(), ["p1"])

    def test_empty_label_column_is_allowed_for_weak_label_files(self) -> None:
        path = self._write_csv(pd.DataFrame({"id": ["p1"], "text": ["待弱标注文本"], "label": [None]}))
        posts = load_posts_csv(path)
        self.assertEqual(posts["id"].tolist(), ["p1"])
        self.assertTrue(pd.isna(posts.loc[0, "label"]))

    def test_missing_required_column_has_clear_error(self) -> None:
        path = self._write_csv(pd.DataFrame({"id": ["p1"], "context": ["上下文"]}))
        with self.assertRaisesRegex(DataValidationError, "text"):
            load_posts_csv(path)

    def test_preprocess_does_not_change_input(self) -> None:
        source = pd.DataFrame({"text": ["  保留#符号  "]})
        result = preprocess_posts(source)
        self.assertEqual(source.loc[0, "text"], "  保留#符号  ")
        self.assertEqual(result.loc[0, "text"], "保留#符号")


if __name__ == "__main__":
    unittest.main()
