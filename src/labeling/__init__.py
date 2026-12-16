"""弱监督标注函数、注册器与标签融合模块。"""

from .label_aggregator import aggregate_labels, calculate_labeling_statistics
from .labeling_manager import LabelingManager, build_default_manager

__all__ = ["LabelingManager", "aggregate_labels", "build_default_manager", "calculate_labeling_statistics"]
