"""Шаг bench_compression: сравнение кодеков Parquet на выборке данных.

Отвечает на вопрос «зачем менять CSV на Parquet и какой кодек брать»: для одного и того же
куска данных меряем размер файла и время записи/чтения у CSV и у Parquet с разными кодеками.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from pyspark.sql import functions as F

from ..config import Config
from ..results import save_json
from ..schemas import CLICKS_SCHEMA
from ..spark import get_spark, path_to_uri
from ..storage import Store
from .io import read_clicks_parquet


def _dir_bytes(path: str) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file() and not p.name.startswith(("_", ".")))


def _scan_time(df) -> float:
    """Время полного прохода с агрегатом — так формат оценивается на реальной нагрузке, а не на голом copy."""
    started = time.perf_counter()
    df.agg(F.count(F.lit(1)), F.sum("is_attributed"), F.countDistinct("ip")).first()
    return time.perf_counter() - started


def run_bench_compression(cfg: Config, store: Store) -> dict:
    bench = cfg.section("etl.compression_benchmark")
    sample_rows = int(bench.get("sample_rows", 5_000_000))
    codecs = [str(c) for c in bench.get("codecs", ["none", "snappy", "gzip", "zstd"])]
    spark = get_spark(cfg)

    work = store.work_path(cfg, "bench")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    sample = read_clicks_parquet(spark, store.spark_path("bronze")).drop("click_date", "hour").limit(sample_rows)
    sample = sample.cache()
    rows = sample.count()

    results = []
    csv_dir = work / "csv"
    started = time.perf_counter()
    sample.write.mode("overwrite").option("header", True).csv(path_to_uri(csv_dir))
    csv_row = {
        "format": "csv",
        "codec": "-",
        "bytes": _dir_bytes(csv_dir),
        "write_sec": round(time.perf_counter() - started, 1),
        "read_sec": None,
        "rows": rows,
    }
    csv_row["read_sec"] = round(
        _scan_time(spark.read.option("header", True).schema(CLICKS_SCHEMA).csv(path_to_uri(csv_dir))), 1
    )
    results.append(csv_row)

    for codec in codecs:
        target = work / f"parquet-{codec}"
        started = time.perf_counter()
        sample.write.mode("overwrite").option("compression", codec).parquet(path_to_uri(target))
        write_sec = time.perf_counter() - started
        row = {
            "format": "parquet",
            "codec": codec,
            "bytes": _dir_bytes(target),
            "write_sec": round(write_sec, 1),
            "read_sec": round(_scan_time(spark.read.parquet(path_to_uri(target))), 1),
            "rows": rows,
        }
        row["ratio_vs_csv"] = round(csv_row["bytes"] / row["bytes"], 2) if row["bytes"] else None
        results.append(row)

    csv_row["ratio_vs_csv"] = 1.0
    sample.unpersist()
    shutil.rmtree(work, ignore_errors=True)
    info = {"sample_rows": rows, "results": results}
    save_json(cfg, "compression_benchmark.json", info)
    print("bench_compression:")
    for row in results:
        print(
            f"  {row['format']:7} {row['codec']:12} {row['bytes'] / 2**20:9.1f} МБ  "
            f"запись {row['write_sec']:6.1f} с  чтение {row['read_sec']:6.1f} с  ×{row['ratio_vs_csv']}"
        )
    return info
