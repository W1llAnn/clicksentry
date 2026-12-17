"""Конфигурация проекта: YAML-профили + переопределения из CLI.

Секреты в конфигурации не хранятся — в ней указаны только *имена* переменных
окружения, из которых слой хранения их читает во время запуска.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Конфиг {path} должен быть словарём на верхнем уровне")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Рекурсивно накладывает override на base (словари сливаются, остальное заменяется)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_value(raw: str) -> Any:
    """Значение из CLI ('true', '10', 'null', '[a, b]') → Python-объект."""
    return yaml.safe_load(raw)


class Config:
    """Доступ к конфигурации по точечным путям: cfg.get('spark.shuffle_partitions')."""
    def __init__(self, data: dict[str, Any], source: str | None = None):
        self._data = data
        self.source = source

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return copy.deepcopy(node)

    def section(self, path: str) -> dict[str, Any]:
        value = self.get(path)
        if not isinstance(value, dict):
            raise KeyError(f"Секция конфигурации '{path}' не найдена или не является словарём")
        return copy.deepcopy(value)

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def without_secrets(self) -> dict[str, Any]:
        """Снимок конфигурации для логов и артефактов (секреты в него и так не попадают)."""
        return self.as_dict()

    def __repr__(self) -> str:
        return f"Config(source={self.source!r})"


def load_config(
    profile: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    env_file: Path | None = None,
    missing_env: str = "raise",
) -> Config:
    """Собирает конфиг: default.yaml → профиль → значения из --set.

    :param profile: имя профиля в configs/ (например 'datasphere') или путь к YAML.
    :param overrides: точечные переопределения, например {'storage.backend': 's3'}.
    :param env_file: файл с секретами; по умолчанию .env в корне репозитория (в git не попадает).
    :param missing_env: 'raise' — ошибка, если переменная из ${VAR} не задана; 'keep' — оставить
        как текст (для инструментов, которым значение не нужно: схемы, --dry-run).
    """
    load_dotenv(env_file or REPO_ROOT / ".env", override=False)

    data = _read_yaml(DEFAULT_CONFIG)
    source = DEFAULT_CONFIG.name
    if profile is not None:
        path = Path(profile)
        if not path.is_file():
            path = CONFIG_DIR / f"{profile}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Профиль конфигурации не найден: {profile} (ожидался configs/{profile}.yaml)")
        data = deep_merge(data, _read_yaml(path))
        source = path.name

    for dotted, value in (overrides or {}).items():
        _set_path(data, dotted, value)
    return Config(_expand_env(data, missing_env), source)


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(node: Any, missing_env: str = "raise") -> Any:
    """Подставляет значения ${VAR} из переменных окружения (для несекретных настроек — например, имени бакета).

    Сами секреты так в конфиг не попадают: для них в конфиге хранятся только имена переменных.
    """

    def substitute(match: "re.Match[str]") -> str:
        value = os.environ.get(match.group(1))
        if value is None:
            if missing_env == "keep":
                return match.group(0)
            raise RuntimeError(f"В конфигурации используется {match.group(0)}, но переменная окружения не задана")
        return value

    if isinstance(node, dict):
        return {key: _expand_env(value, missing_env) for key, value in node.items()}
    if isinstance(node, list):
        return [_expand_env(value, missing_env) for value in node]
    if isinstance(node, str) and "${" in node:
        return _ENV_REFERENCE.sub(substitute, node)
    return node


def _set_path(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value
