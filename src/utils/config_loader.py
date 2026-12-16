"""集中读取项目配置与词典，避免业务代码写死路径或关键词。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """根据本文件位置计算项目根目录，避免依赖当前命令行所在目录。"""
    return Path(__file__).resolve().parents[2]


def resolve_project_path(path_value: str | Path) -> Path:
    """把配置中的相对路径转换为项目根目录下的绝对路径。"""
    path = Path(path_value)
    return path if path.is_absolute() else get_project_root() / path


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置，并给出可理解的异常信息。"""
    path = resolve_project_path(config_path or "config/config.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{path}")
    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ValueError(f"配置文件格式错误：{path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"配置文件必须是键值结构：{path}")
    return config


def load_term_dictionary(path_value: str | Path) -> list[str]:
    """读取“一行一个词”的 UTF-8 词典，忽略空行和注释行。"""
    path = resolve_project_path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"找不到词典文件：{path}")
    with path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip() and not line.lstrip().startswith("#")]
