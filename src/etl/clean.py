"""Шаги to_parquet и clean_dedup: bronze (CSV → Parquet) и очищенные клики."""
from __future__ import annotations

import time
from pathlib import Path

from pyspark.sql import Column, DataFrame, functions as F
from pyspark.sql.types import Row
from pyspark.storagelevel import StorageLevel

from ..config import Config
from ..ingestion.kaggle import materialize_csv
from ..results import human_size, save_json
from ..schemas import COLUMN_DESCRIPTIONS, ID_COLUMNS, PARTITION_COLUMNS
from ..spark import get_spark
from ..storage import Store
from .io import read_clicks_csv, read_clicks_parquet, with_partition_columns, write_partitioned_parquet
from .validate import DataQualityError

CACHE_LEVELS = {
    "MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
    "MEMORY_ONLY": StorageLevel.MEMORY_ONLY,
    "DISK_ONLY": StorageLevel.DISK_ONLY,
}


def cache_level(name: str) -> StorageLevel:
    if name not in CACHE_LEVELS:
        raise ValueError(f"Неизвестный cache_level={name!r}: ожидается один из {sorted(CACHE_LEVELS)}")
    return CACHE_LEVELS[name]


def data_files(store: Store, zone: str) -> list[tuple[str, int]]:
    """Файлы данных зоны: без служебных _SUCCESS и контрольных сумм Hadoop."""
    return [(p, size) for p, size in store.list_files(zone) if not Path(p).name.startswith(("_", "."))]


def _rows_by_partition(df: DataFrame) -> dict[str, int]:
    counts = df.groupBy(*PARTITION_COLUMNS).count().collect()
    return {f"click_date={r['click_date']}/hour={r['hour']}": r["count"] for r in counts}


def partition_profile(store: Store, zone: str, df: DataFrame) -> list[dict]:
    """Строки и байты по каждой партиции click_date/hour."""
    sizes: dict[str, int] = {}
    for path, size in data_files(store, zone):
        parent = Path(path).parent.as_posix()
        sizes[parent] = sizes.get(parent, 0) + size
    return [
        {"partition": name, "rows": rows, "bytes": sizes.get(name, 0)}
        for name, rows in sorted(_rows_by_partition(df).items())
    ]


def run_to_parquet(cfg: Config, store: Store) -> dict:
    """Шаг to_parquet: CSV → Parquet+Snappy с партициями click_date/hour (зона bronze)."""
    spark = get_spark(cfg)
    csv_path = materialize_csv(cfg, store)
    compression = str(cfg.get("etl.compression"))

    df = with_partition_columns(read_clicks_csv(spark, csv_path))
    write_partitioned_parquet(df, store.spark_path("bronze"), compression, int(cfg.get("etl.write_partitions")))

    bronze = read_clicks_parquet(spark, store.spark_path("bronze"))
    files = data_files(store, "bronze")
    csv_bytes = csv_path.stat().st_size
    parquet_bytes = sum(size for _, size in files)
    info = {
        "source_file": csv_path.name,
        "csv_bytes": csv_bytes,
        "parquet_bytes": parquet_bytes,
        "compression_ratio": round(csv_bytes / parquet_bytes, 2) if parquet_bytes else None,
        "rows": bronze.count(),
        "compression": compression,
        "partition_columns": PARTITION_COLUMNS,
        "files": len(files),
        "partitions": partition_profile(store, "bronze", bronze),
        "schema": {name: COLUMN_DESCRIPTIONS.get(name, "") for name in bronze.columns},
    }
    print(
        f"to_parquet: {info['rows']:,} строк, CSV {human_size(csv_bytes)} → Parquet/{compression} "
        f"{human_size(parquet_bytes)} (сжатие ×{info['compression_ratio']}), "
        f"{len(info['partitions'])} партиций, {len(files)} файлов"
    )
    # данные теперь в Parquet; распакованный CSV дальше не нужен и только занимает диск (7.5 ГБ на полных данных)
    if str(cfg.get("ingestion.file")).endswith(".zip") and not cfg.get("ingestion.keep_extracted_csv", False):
        csv_path.unlink(missing_ok=True)
        print("to_parquet: распакованный CSV удалён, архив остался в raw/ (ingestion.keep_extracted_csv=false)")
    return info


def _valid_condition() -> Column:
    """Строка пригодна для модели: все ключи и время клика разобрались, id неотрицательные, target равен 0 или 1."""
    condition = F.col("click_time").isNotNull() & F.col("is_attributed").isin(0, 1)
    for column in ID_COLUMNS:
        condition = condition & F.col(column).isNotNull() & (F.col(column) >= 0)
    return condition


def _quality_stats(bronze: DataFrame, repeat: bool) -> tuple[Row, float, float | None]:
    """Агрегаты качества за один проход по bronze; при кеше проход повторяется для замера ускорения."""

    def measure() -> tuple[Row, float]:
        null_ids = F.lit(False)
        negative_ids = F.lit(False)
        for column in ID_COLUMNS:
            null_ids = null_ids | F.col(column).isNull()
            negative_ids = negative_ids | (F.col(column) < 0)
        started = time.perf_counter()
        row = bronze.agg(
            F.count(F.lit(1)).alias("rows_in"),
            F.sum(F.when(_valid_condition(), 1).otherwise(0)).alias("rows_valid"),
            F.sum(F.when(F.col("click_time").isNull(), 1).otherwise(0)).alias("null_click_time"),
            F.sum(F.when(null_ids, 1).otherwise(0)).alias("null_ids"),
            F.sum(F.when(negative_ids, 1).otherwise(0)).alias("negative_ids"),
            F.sum(F.when(~F.col("is_attributed").isin(0, 1), 1).otherwise(0)).alias("bad_target"),
            F.sum(F.when(F.col("attributed_time") < F.col("click_time"), 1).otherwise(0)).alias(
                "attributed_before_click"
            ),
        ).first()
        return row, time.perf_counter() - started

    row, cold_sec = measure()
    warm_sec = measure()[1] if repeat else None
    return row, cold_sec, warm_sec


def run_clean(cfg: Config, store: Store) -> dict:
    """Шаг clean_dedup: выбрасываем битые строки, снимаем противоречия по времени, убираем дубликаты."""
    spark = get_spark(cfg)
    bronze = read_clicks_parquet(spark, store.spark_path("bronze"))
    use_cache = bool(cfg.get("etl.cache", True))
    level = str(cfg.get("etl.cache_level", "MEMORY_AND_DISK"))
    if use_cache:
        bronze.persist(cache_level(level))

    stats, cold_sec, warm_sec = _quality_stats(bronze, repeat=use_cache)
    rows_in = int(stats["rows_in"])
    rows_valid = int(stats["rows_valid"] or 0)
    rows_bad = rows_in - rows_valid
    max_bad_ratio = float(cfg.get("etl.max_bad_rows_ratio", 0.01))
    if rows_bad / max(rows_in, 1) > max_bad_ratio:
        raise DataQualityError(
            f"Битых строк {rows_bad} из {rows_in} ({rows_bad / rows_in:.2%}) — больше порога {max_bad_ratio:.0%}"
        )

    keys = [str(k) for k in cfg.get("etl.dedup_keys", [])]
    cleaned = (
        bronze.where(_valid_condition())
        # attributed_time раньше click_time — противоречие: время установки обнуляем
        .withColumn(
            "attributed_time",
            F.when(F.col("attributed_time") < F.col("click_time"), F.lit(None).cast("timestamp"))
            .otherwise(F.col("attributed_time")),
        )
        # дубликат оставляем один; если метки расходятся, сохраняем позитив
        .groupBy(*keys)
        .agg(F.max("is_attributed").alias("is_attributed"), F.min("attributed_time").alias("attributed_time"))
    )
    write_partitioned_parquet(
        with_partition_columns(cleaned),
        store.spark_path("clicks"),
        str(cfg.get("etl.compression")),
        int(cfg.get("etl.write_partitions")),
    )
    clicks = read_clicks_parquet(spark, store.spark_path("clicks"))
    rows_out = clicks.count()
    positives = int(clicks.agg(F.sum("is_attributed").alias("p")).first()["p"] or 0)
    partitions = partition_profile(store, "clicks", clicks)
    if use_cache:
        bronze.unpersist()

    files = data_files(store, "clicks")
    info = {
        "rows_in": rows_in,
        "rows_bad": rows_bad,
        "bad_rows_ratio": round(rows_bad / rows_in, 6) if rows_in else None,
        "null_click_time": int(stats["null_click_time"] or 0),
        "null_ids": int(stats["null_ids"] or 0),
        "negative_ids": int(stats["negative_ids"] or 0),
        "bad_target": int(stats["bad_target"] or 0),
        "attributed_before_click": int(stats["attributed_before_click"] or 0),
        "rows_out": rows_out,
        "duplicates_removed": rows_valid - rows_out,
        "dedup_keys": keys,
        "positives": positives,
        "positive_rate": round(positives / rows_out, 6) if rows_out else None,
        "parquet_bytes": sum(size for _, size in files),
        "files": len(files),
        "partitions": partitions,
        "cache": {
            "enabled": use_cache,
            "level": level,
            "cold_scan_sec": round(cold_sec, 1),
            "warm_scan_sec": round(warm_sec, 1) if warm_sec is not None else None,
            "speedup": round(cold_sec / warm_sec, 2) if warm_sec else None,
        },
    }
    save_json(cfg, "data_quality.json", {k: v for k, v in info.items() if k != "partitions"})
    print(
        f"clean: {rows_in:,} → {rows_out:,} строк (битых {rows_bad:,}, дублей убрано "
        f"{info['duplicates_removed']:,}), позитивов {positives:,}; "
        f"кеширование ускорило повторный проход ×{info['cache']['speedup']}"
    )
    return info
