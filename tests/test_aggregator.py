"""多数投票融合和统计功能测试。"""

from __future__ import annotations

import unittest

import pandas as pd

from src.labeling.label_aggregator import aggregate_labels, calculate_labeling_statistics


class AggregatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.names = ["lf_a", "lf_b", "lf_c"]
        self.votes = pd.DataFrame(
            {
                "lf_a": [1, 0, 1, -1],
                "lf_b": [1, 1, 0, -1],
                "lf_c": [-1, 0, -1, -1],
            }
        )

    def test_majority_and_tie_handling(self) -> None:
        result = aggregate_labels(self.votes, self.names, min_votes=1)
        self.assertEqual(result["weak_label"].tolist(), [1, 0, -1, -1])

    def test_minimum_valid_votes(self) -> None:
        result = aggregate_labels(self.votes, self.names, min_votes=3)
        self.assertEqual(result["weak_label"].tolist(), [-1, 0, -1, -1])

    def test_statistics_contains_required_counts(self) -> None:
        labeled = aggregate_labels(self.votes, self.names)
        stats = calculate_labeling_statistics(labeled, self.names)
        self.assertEqual(stats["functions"]["lf_a"]["coverage_count"], 3)
        self.assertEqual(stats["weak_labels"]["risk_count"], 1)
        self.assertIn("lf_a__lf_b", stats["overlap_counts"])


if __name__ == "__main__":
    unittest.main()
