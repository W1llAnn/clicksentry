"""Схемы витрин ClickHouse (MergeTree) и их расчёт в Spark.

Для каждой витрины порядок колонок в Spark совпадает с порядком колонок в DDL — тест
tests/test_marts.py проверяет это соответствие, поэтому загрузка insert_df идёт без сюрпризов.
"""
from __future__ import annotations

import re

# name: DDL колонок и ключей таблицы MergeTree
TABLES: dict[str, str] = {
    "hourly": """
        (click_date Date, hour UInt8, clicks UInt64, downloads UInt64, download_rate Float64)
        ENGINE = MergeTree
        PARTITION BY toYYYYMM(click_date)
        ORDER BY (click_date, hour)
    """,
    "funnel": """
        (click_date Date, hour UInt8, clicks UInt64, uniq_ip UInt64, uniq_app UInt64, downloads UInt64)
        ENGINE = MergeTree
        PARTITION BY toYYYYMM(click_date)
        ORDER BY (click_date, hour)
    """,
    "channel": """
        (channel UInt32, clicks UInt64, downloads UInt64, uniq_app UInt64, download_rate Float64)
        ENGINE = MergeTree
        ORDER BY channel
    """,
    "device_os": """
        (device UInt32, os UInt32, clicks UInt64, downloads UInt64, download_rate Float64)
        ENGINE = MergeTree
        ORDER BY (device, os)
    """,
    "top_ip": """
        (ip UInt64, clicks UInt64, downloads UInt64, uniq_app UInt64, uniq_channel UInt64,
         download_rate Float64, first_click DateTime, last_click DateTime)
        ENGINE = MergeTree
        ORDER BY (clicks, ip)
    """,
    "predictions": """
        (row_id Int64, click_time DateTime, click_date Date, hour UInt8, ip UInt64, app UInt32,
         device UInt32, os UInt32, channel UInt32, is_attributed UInt8,
         score_lgbm Float32, score_baseline Float32, is_fraud UInt8, period String,
         score_lgbm_finetuned Nullable(Float32))
        ENGINE = MergeTree
        PARTITION BY toYYYYMMDD(click_time)
        ORDER BY (click_time, ip)
    """,
}

# тип колонки в ClickHouse → dtype pandas, которого ждёт insert_df (для Nullable оставляем NaN)
NUMPY_TYPES = {
    "UInt8": "uint8",
    "UInt32": "uint32",
    "UInt64": "uint64",
    "Int64": "int64",
    "Float32": "float32",
    "Float64": "float64",
    "Date": "datetime64[ns]",
    "DateTime": "datetime64[ns]",
}


def mart_columns(name: str) -> list[str]:
    """Имена колонок витрины в порядке DDL."""
    return re.findall(r"([a-z_]+)\s+[A-Z]", TABLES[name].split("ENGINE")[0])


def mart_dtypes(name: str) -> dict[str, str]:
    """dtype pandas для числовых колонок витрины — по типам DDL (insert_df к ним строг)."""
    types = dict(re.findall(r"([a-z_]+)\s+(?:Nullable\()?([A-Za-z0-9]+)", TABLES[name].split("ENGINE")[0]))
    return {column: NUMPY_TYPES[ch_type] for column, ch_type in types.items() if ch_type in NUMPY_TYPES}


def _rate(frame):
    from pyspark.sql import functions as F

    return frame.withColumn("download_rate", F.col("downloads") / F.col("clicks"))


def hourly(clicks):
    from pyspark.sql import functions as F

    frame = clicks.groupBy("click_date", "hour").agg(
        F.count(F.lit(1)).alias("clicks"),
        F.sum("is_attributed").cast("long").alias("downloads"),
    )
    return _rate(frame).select(*mart_columns("hourly"))


def funnel(clicks):
    from pyspark.sql import functions as F

    return clicks.groupBy("click_date", "hour").agg(
        F.count(F.lit(1)).alias("clicks"),
        F.approx_count_distinct("ip", 0.01).cast("long").alias("uniq_ip"),
        F.countDistinct("app").cast("long").alias("uniq_app"),
        F.sum("is_attributed").cast("long").alias("downloads"),
    ).select(*mart_columns("funnel"))


def channel(clicks):
    from pyspark.sql import functions as F

    frame = clicks.groupBy("channel").agg(
        F.count(F.lit(1)).alias("clicks"),
        F.sum("is_attributed").cast("long").alias("downloads"),
        F.countDistinct("app").cast("long").alias("uniq_app"),
    )
    return _rate(frame).select(*mart_columns("channel"))


def device_os(clicks):
    from pyspark.sql import functions as F

    frame = clicks.groupBy("device", "os").agg(
        F.count(F.lit(1)).alias("clicks"),
        F.sum("is_attributed").cast("long").alias("downloads"),
    )
    return _rate(frame).select(*mart_columns("device_os"))


def top_ip(clicks, n: int):
    """IP с наибольшим числом кликов — кандидаты в кликфармы и боты."""
    from pyspark.sql import functions as F

    aggregated = clicks.groupBy("ip").agg(
        F.count(F.lit(1)).alias("clicks"),
        F.sum("is_attributed").cast("long").alias("downloads"),
        F.countDistinct("app").cast("long").alias("uniq_app"),
        F.countDistinct("channel").cast("long").alias("uniq_channel"),
        F.min("click_time").alias("first_click"),
        F.max("click_time").alias("last_click"),
    )
    return _rate(aggregated).orderBy(F.col("clicks").desc()).limit(n).select(*mart_columns("top_ip"))


def predictions(features, scores: dict, fraud_threshold: float, finetuned=None):
    """Предсказания моделей на тесте и «новых данных»: период, признак «отсечён как фрод».

    ``finetuned`` — скоры дотюненной модели (есть только у строк new_check); остальным строкам — null.
    """
    from pyspark.sql import functions as F

    lgbm = scores["lgbm"].select("row_id", "period", F.col("score").cast("float").alias("score_lgbm"), "is_attributed")
    baseline = scores["baseline"].select("row_id", F.col("score").cast("float").alias("score_baseline"))
    mart = (
        features.select("row_id", "click_time", "click_date", "hour", "ip", "app", "device", "os", "channel")
        .join(F.broadcast(lgbm), "row_id")
        .join(F.broadcast(baseline), "row_id")
        .withColumn("is_fraud", (F.col("score_lgbm") < F.lit(float(fraud_threshold))).cast("byte"))
    )
    if finetuned is not None:
        mart = mart.join(F.broadcast(finetuned.select("row_id", F.col("score").cast("float").alias("score_lgbm_finetuned"))), "row_id", "left")
    else:
        mart = mart.withColumn("score_lgbm_finetuned", F.lit(None).cast("float"))
    return mart.select(*mart_columns("predictions"))
