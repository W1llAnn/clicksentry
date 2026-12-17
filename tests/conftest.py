"""Общие фикстуры тестов: Spark-сессия, изолированное хранилище, синтетические данные."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


ROWS = 30_000


def small_overrides(tmp_path: Path) -> dict:
    """Компактный пайплайн в временном каталоге: мало партиций, без UI, быстрое обучение."""
    return {
        "storage.root": str(tmp_path / "data"),
        "results_dir": str(tmp_path / "results"),
        "ingestion.work_dir": str(tmp_path / "work"),
        "spark.master": "local[2]",
        "spark.shuffle_partitions": 4,
        "spark.ui": False,
        "spark.driver_memory": "2g",
        "spark.auto_broadcast_threshold": "64MB",
        # каждая широковещательная таблица признаков держит страницу памяти целиком; на куче 2 ГБ это впритык
        "spark.page_size": "1m",
        "etl.write_partitions": 4,
        "etl.validate_sample_rows": 5000,
        "etl.compression_benchmark.sample_rows": 5000,
        "lgbm.num_boost_round": 40,
        "lgbm.early_stopping": 10,
        "lgbm.eval_sample_rows": 5000,
        "baseline.max_iter": 5,
        "baseline.predict_sample_rows": 5000,
        "evaluate.max_rows": 8000,
        "evaluate.curve_rows": 5000,
        "clickhouse.enabled": False,
        "clickhouse.top_ip_n": 50,
    }


@pytest.fixture(scope="session")
def spark():
    from src.config import load_config
    from src.spark import get_spark, stop_spark

    overrides = small_overrides(Path("/tmp/nonexistent-ok"))
    cfg = load_config(overrides=overrides)
    session = get_spark(cfg)
    yield session
    stop_spark()


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def make_cfg(tmp_path: Path, extra: dict | None = None):
    """Конфиг с хранилищем и результатами во временном каталоге; extra — точечные переопределения."""
    from src.config import load_config

    return load_config(overrides={**small_overrides(tmp_path), **(extra or {})})


@pytest.fixture
def store(cfg):
    from src.storage import Store

    return Store(cfg)


__all__ = ["ROWS", "make_cfg"]
