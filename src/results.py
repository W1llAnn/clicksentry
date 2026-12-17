"""Артефакты прогона для отчёта: метрики, замеры, картинки.

Лежат в ``results/`` внутри репозитория (небольшие файлы, коммитятся вместе с кодом),
тогда как сами данные и модели — в хранилище (локальный каталог или Object Storage).
"""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import Config, REPO_ROOT

RUN_INFO = "run_info.json"


def results_dir(cfg: Config) -> Path:
    path = Path(str(cfg.get("results_dir", "results")))
    return path if path.is_absolute() else REPO_ROOT / path


def figures_dir(cfg: Config) -> Path:
    path = results_dir(cfg) / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(cfg: Config, name: str, data: Any) -> Path:
    results_dir(cfg).mkdir(parents=True, exist_ok=True)
    path = results_dir(cfg) / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def save_csv(cfg: Config, name: str, df) -> Path:
    results_dir(cfg).mkdir(parents=True, exist_ok=True)
    path = results_dir(cfg) / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def load_json(cfg: Config, name: str, default: Any = None) -> Any:
    path = results_dir(cfg) / name
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_json_or_fail(cfg: Config, name: str) -> Any:
    path = results_dir(cfg) / name
    if not path.is_file():
        raise FileNotFoundError(f"Не найден {path}: сначала выполните предыдущие шаги пайплайна")
    return json.loads(path.read_text(encoding="utf-8"))


EXPERIMENTS = "experiments.csv"
EXPERIMENT_COLUMNS = [
    "finished_at",
    "profile",
    "model",
    "period",
    "roc_auc",
    "pr_auc",
    "logloss",
    "brier_score",
    "best_f1",
    "train_rows",
    "train_sec",
    "params",
]


def record_experiment(
    cfg: Config,
    model: str,
    metrics: dict[str, Any],
    training: dict[str, Any],
    params: dict[str, Any],
    period: str = "test",
) -> None:
    """Дописывает строку в results/experiments.csv — журнал запусков обучения (трекинг экспериментов).

    Файл только дополняется: метрики прошлых запусков не затираются, изменения гиперпараметров
    можно сравнивать по строкам. ``params`` — то, что менялось между запусками; ``period`` — на каких
    данных посчитаны метрики (тест, «новые данные» и т. д.).
    """
    row = {
        "finished_at": now_iso(),
        "profile": cfg.source,
        "model": model,
        "period": period,
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "logloss": metrics.get("logloss"),
        "brier_score": metrics.get("brier_score"),
        "best_f1": (metrics.get("best_f1") or {}).get("f1"),
        "train_rows": training.get("train_rows"),
        "train_sec": training.get("train_sec"),
        "params": json.dumps(params, ensure_ascii=False, sort_keys=True, default=str),
    }
    path = results_dir(cfg) / EXPERIMENTS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLUMNS)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def load_experiments(cfg: Config) -> list[dict[str, str]]:
    """Строки журнала экспериментов в порядке добавления (пусто, если журнал ещё не заведён)."""
    path = results_dir(cfg) / EXPERIMENTS
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("model")]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_step(cfg: Config, step: str, info: dict[str, Any], duration_sec: float | None = None) -> dict[str, Any]:
    """Дописывает сведения о шаге в results/run_info.json (файл обновляется после каждого шага)."""
    run = load_json(cfg, RUN_INFO, default=None) or {"created_at": now_iso(), "steps": {}}
    record = dict(info)
    if duration_sec is not None:
        record["duration_sec"] = round(duration_sec, 1)
    record["finished_at"] = now_iso()
    run["steps"][step] = record
    run["updated_at"] = now_iso()
    save_json(cfg, RUN_INFO, run)
    return run


def run_step(cfg: Config, step: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Выполняет шаг, замеряет время и фиксирует результат в run_info.json."""
    print(f"[{step}] старт", flush=True)
    started = time.perf_counter()
    try:
        info = fn() or {}
    except Exception:
        print(f"[{step}] упал за {time.perf_counter() - started:.1f} с", flush=True)
        raise
    duration = time.perf_counter() - started
    record_step(cfg, step, info, duration)
    print(f"[{step}] готово за {duration:.1f} с", flush=True)
    return info


def environment_info(spark=None) -> dict[str, Any]:
    """Сведения о вычислительном узле: подтверждают, что используется один узел."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": _cpu_count(),
    }
    try:
        import pyspark

        info["pyspark"] = pyspark.__version__
    except ImportError:
        pass
    if spark is not None:
        jvm = spark.sparkContext._jvm
        info["spark"] = spark.version
        info["java"] = jvm.System.getProperty("java.version")
        info["spark_master"] = spark.sparkContext.master
        info["default_parallelism"] = spark.sparkContext.defaultParallelism
    return info


def _cpu_count() -> int | None:
    try:
        import os

        return len(os.sched_getaffinity(0))
    except AttributeError:
        return __import__("os").cpu_count()


def human_size(num_bytes: float) -> str:
    value = float(num_bytes)
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if value < 1024 or unit == "ТБ":
            return f"{value:.0f} {unit}" if unit == "Б" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} ТБ"
