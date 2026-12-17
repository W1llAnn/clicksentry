"""Валидация схемы и качества исходного CSV перед загрузкой в Parquet."""
from __future__ import annotations

from pathlib import Path

from pyspark.sql import functions as F

from ..config import Config
from ..ingestion.kaggle import materialize_csv
from ..results import save_json
from ..schemas import COLUMN_DESCRIPTIONS, ID_COLUMNS, RAW_COLUMNS, TARGET
from ..spark import get_spark
from ..storage import Store
from .io import read_clicks_csv

KEY_COLUMNS = [c for c in RAW_COLUMNS if c != "attributed_time"]  # attributed_time пусто по смыслу данных


class DataQualityError(RuntimeError):
    """Данные не прошли проверку: пайплайн останавливается, чтобы не строить признаки на битых строках."""


def read_header(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8") as f:
        return f.readline().rstrip("\r\n").split(",")


def run_validate(cfg: Config, store: Store) -> dict:
    """Шаг validate_schema: заголовок, разбор типов по явной схеме, пропуски и диапазоны на выборке.

    Единичные битые строки допустимы (их уберёт clean_dedup), но если доля проблем в начале файла
    превышает etl.max_bad_rows_ratio — значит схема или формат прочитались неверно, и дальше идти нельзя.
    """
    spark = get_spark(cfg)
    csv_path = materialize_csv(cfg, store)

    header = read_header(csv_path)
    if header != RAW_COLUMNS:
        raise DataQualityError(f"Заголовок CSV {header} отличается от ожидаемого {RAW_COLUMNS}")

    sample_rows = int(cfg.get("etl.validate_sample_rows", 200_000))
    sample = read_clicks_csv(spark, csv_path).limit(sample_rows)
    has_null = F.col("click_time").isNull()
    for column in ID_COLUMNS:
        has_null = has_null | F.col(column).isNull()
    negative_ids = F.lit(False)
    for column in ID_COLUMNS:
        negative_ids = negative_ids | (F.col(column) < 0)
    bad_target = ~F.col(TARGET).isin(0, 1)
    stats = sample.agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.when(has_null, 1).otherwise(0)).alias("rows_with_nulls"),
        F.sum(F.when(negative_ids, 1).otherwise(0)).alias("negative_ids"),
        F.sum(F.when(bad_target, 1).otherwise(0)).alias("bad_target"),
        F.sum(F.when(has_null | negative_ids | bad_target, 1).otherwise(0)).alias("bad_rows"),
        F.sum(F.when(F.col(TARGET) == 1, 1).otherwise(0)).alias("positives"),
        F.min("click_time").alias("time_min"),
        F.max("click_time").alias("time_max"),
    ).first()
    if stats is None or not stats["rows"]:
        raise DataQualityError(f"{csv_path} не содержит данных")

    rows = int(stats["rows"])
    bad_rows = int(stats["bad_rows"] or 0)
    max_bad_ratio = float(cfg.get("etl.max_bad_rows_ratio", 0.01))
    if bad_rows / rows > max_bad_ratio:
        raise DataQualityError(
            f"В первых {rows} строках {bad_rows} проблемных ({bad_rows / rows:.2%}) — больше порога {max_bad_ratio:.0%}. "
            f"Пропуски: {stats['rows_with_nulls']}, отрицательные id: {stats['negative_ids']}, "
            f"target вне {{0, 1}}: {stats['bad_target']}. Проверьте формат файла и настройки схемы."
        )

    info = {
        "csv_path": str(csv_path),
        "csv_bytes": csv_path.stat().st_size,
        "header_ok": True,
        "schema": {f.name: COLUMN_DESCRIPTIONS.get(f.name, "") for f in sample.schema.fields},
        "spark_types": {f.name: f.dataType.simpleString() for f in sample.schema.fields},
        "sample_rows": rows,
        "sample_bad_rows": bad_rows,
        "positive_rate_sample": round(int(stats["positives"] or 0) / rows, 6),
        "click_time_min": str(stats["time_min"]),
        "click_time_max": str(stats["time_max"]),
    }
    save_json(cfg, "validation.json", info)
    print(
        f"validate: заголовок и схема в порядке; выборка {rows} строк, проблемных {bad_rows}; "
        f"период {info['click_time_min']} … {info['click_time_max']}"
    )
    return info
