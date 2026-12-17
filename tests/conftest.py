"""Общие фикстуры тестов: Spark-сессия, изолированное хранилище, синтетические данные."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.synthetic import generate_clicks  # noqa: E402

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


@pytest.fixture
def synthetic_zip(cfg, store) -> Path:
    """Архив train.csv.zip с синтетическими кликами в зоне raw — как после шага ingest_kaggle."""
    from src.synthetic import write_zip

    file_name = str(cfg.get("ingestion.file"))
    frame = generate_clicks(ROWS, seed=7)
    target = store.local_path("raw", file_name)
    write_zip(frame, target)
    return target


@pytest.fixture
def synthetic_frame():
    return generate_clicks(ROWS, seed=11)


def _to_spark(spark, frame):
    """pandas-кадр с колонками RAW_COLUMNS → DataFrame Spark в порядке и типах CLICKS_SCHEMA."""
    from src.etl.io import with_partition_columns
    from src.schemas import CLICKS_SCHEMA

    pdf = frame.astype(
        {"ip": "int64", "app": "int32", "device": "int32", "os": "int32", "channel": "int32", "is_attributed": "int8"}
    )[[field.name for field in CLICKS_SCHEMA.fields]]
    return with_partition_columns(spark.createDataFrame(pdf, schema=CLICKS_SCHEMA))


def _times(frame):
    for column in ("click_time", "attributed_time"):
        if column not in frame:
            frame[column] = None
        frame[column] = pd.to_datetime(frame[column])
    return frame


def make_clicks(spark, frame):
    """pandas-кадр synthetic.generate_clicks → DataFrame Spark со схемой bronze (click_date, hour добавлены)."""
    import pandas as pd

    return _to_spark(spark, _times(frame.copy()).drop(columns=["click_date", "hour"], errors="ignore"))


def clicks_from_rows(spark, rows: list[dict]):
    """Явные строки кликов (время строками 'YYYY-MM-DD HH:MM:SS') → DataFrame как после clean_dedup."""
    import pandas as pd

    return _to_spark(spark, _times(pd.DataFrame(rows)))


def zip_from_csv_lines(lines: list[str], target: Path) -> Path:
    """Строки CSV (заголовок + данные) → архив train.csv.zip."""
    from src.synthetic import write_zip

    write_zip("\n".join(lines) + "\n", target)
    return target


__all__ = ["ROWS", "clicks_from_rows", "make_cfg", "make_clicks", "zip_from_csv_lines"]
