"""ETL: чтение CSV по явной схеме, Parquet с партициями, валидация, чистка и дедупликация."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src.etl.clean import data_files, run_clean, run_to_parquet
from src.etl.compression_benchmark import run_bench_compression
from src.etl.io import read_clicks_parquet, read_clicks_csv, with_partition_columns, write_partitioned_parquet
from src.etl.validate import DataQualityError, run_validate
from src.schemas import CLICKS_SCHEMA, RAW_COLUMNS
from tests.conftest import ROWS, make_cfg, make_clicks, zip_from_csv_lines

HEADER = ",".join(RAW_COLUMNS)

# ip=2 — дубль с расходящимися метками; ip=3 — установка раньше клика; ip=4 — нет времени клика
CRAFTED = [
    HEADER,
    "1,10,1,1,100,2017-11-07 04:00:00,,0",
    "2,10,1,1,100,2017-11-07 04:00:01,,0",
    "2,10,1,1,100,2017-11-07 04:00:01,2017-11-07 04:01:01,1",
    "3,11,2,2,101,2017-11-07 04:05:00,2017-11-07 04:00:00,1",
    "4,11,2,2,101,,,1",
    "5,12,1,3,102,2017-11-08 05:00:00,,0",
]


def test_csv_is_read_with_explicit_schema(spark, tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("\n".join(CRAFTED) + "\n", encoding="utf-8")
    df = read_clicks_csv(spark, csv)
    shape = lambda schema: [(f.name, f.dataType) for f in schema.fields]  # noqa: E731  (CSV-ридер помечает все поля nullable)
    assert shape(df.schema) == shape(CLICKS_SCHEMA), "типы колонок заданы явно, без inferSchema"
    rows = df.orderBy("ip", "is_attributed").collect()
    assert len(rows) == 6
    assert rows[0]["click_time"] == rows[0]["click_time"], "время клика разобралось"
    assert rows[0]["attributed_time"] is None, "пустое поле → null"
    assert rows[4]["ip"] == 4 and rows[4]["click_time"] is None, "битое значение → null в PERMISSIVE-режиме"
    assert rows[1]["is_attributed"] == 0 and rows[2]["is_attributed"] == 1


def test_partition_columns(spark, tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("\n".join(CRAFTED) + "\n", encoding="utf-8")
    row = with_partition_columns(read_clicks_csv(spark, csv)).where("ip = 5").first()
    assert row["click_date"] == date(2017, 11, 8) and row["hour"] == 5


def test_partitioned_write_gives_one_file_per_partition(spark, cfg, store, synthetic_frame):
    frame = synthetic_frame.drop_duplicates(subset=["ip", "app", "device", "os", "channel", "click_time"])
    write_partitioned_parquet(make_clicks(spark, frame), store.spark_path("clicks"), "snappy", 4)

    parents: dict[str, int] = {}
    for path, _ in data_files(store, "clicks"):
        if path.endswith(".parquet"):
            parents[str(Path(path).parent)] = parents.get(str(Path(path).parent), 0) + 1
    assert parents and all(count == 1 for count in parents.values()), parents
    assert all("click_date=" in parent and "hour=" in parent for parent in parents)

    back = read_clicks_parquet(spark, store.spark_path("clicks"))
    assert back.count() == len(frame)
    types = dict(back.dtypes)
    assert types["click_date"] == "date" and types["hour"] == "int"
    assert back.select("click_date").distinct().count() == 4


def test_to_parquet_reports_compression_and_partitions(spark, cfg, store, synthetic_zip):
    info = run_to_parquet(cfg, store)
    assert info["rows"] == ROWS * 101 // 100  # 30 000 кликов + 1 % дублей
    assert info["compression"] == "snappy"
    assert info["compression_ratio"] > 1.5 and info["parquet_bytes"] < info["csv_bytes"]
    assert len(info["partitions"]) == 10 + 24 + 24 + 16, "часы с кликами: 6 ноября с 14:32, полные сутки, 9 ноября до 16:00"
    assert sum(p["rows"] for p in info["partitions"]) == info["rows"]
    assert set(info["schema"]) == set(RAW_COLUMNS) | {"click_date", "hour"}


def test_to_parquet_removes_extracted_csv_unless_asked_to_keep(spark, cfg, store, synthetic_zip):
    from src.config import Config
    from src.ingestion.kaggle import materialize_csv

    run_to_parquet(cfg, store)
    assert not store.work_path(cfg, "train.csv").exists(), "после конвертации распакованный CSV не нужен — только занимает диск"
    assert store.exists("raw", "train.csv.zip"), "архив в raw остаётся"

    keep = Config({**cfg.as_dict(), "ingestion": {**cfg.section("ingestion"), "keep_extracted_csv": True}}, cfg.source)
    assert materialize_csv(keep, store).is_file(), "CSV извлекается из архива повторно, когда снова нужен"
    run_to_parquet(keep, store)
    assert store.work_path(cfg, "train.csv").exists()


def test_validate_passes_on_wellformed_data(spark, cfg, store, synthetic_zip):
    info = run_validate(cfg, store)
    assert info["header_ok"] and info["sample_bad_rows"] == 0
    assert info["sample_rows"] == cfg.get("etl.validate_sample_rows")
    assert 0 < info["positive_rate_sample"] < 0.2


def test_validate_rejects_wrong_header(spark, cfg, store):
    zip_from_csv_lines(["ip,app,something", "1,2,x"], store.local_path("raw", str(cfg.get("ingestion.file"))))
    with pytest.raises(DataQualityError, match="Заголовок"):
        run_validate(cfg, store)


def test_clean_dedups_and_fixes_contradictions(spark, tmp_path):
    cfg = make_cfg(tmp_path, {"etl.max_bad_rows_ratio": 0.5})
    from src.storage import Store

    store = Store(cfg)
    zip_from_csv_lines(CRAFTED, store.local_path("raw", str(cfg.get("ingestion.file"))))
    run_validate(cfg, store)
    run_to_parquet(cfg, store)
    info = run_clean(cfg, store)

    assert (info["rows_in"], info["rows_bad"], info["rows_out"], info["duplicates_removed"]) == (6, 1, 4, 1)
    assert info["null_click_time"] == 1 and info["attributed_before_click"] == 1
    clicks = {r["ip"]: r for r in read_clicks_parquet(spark, store.spark_path("clicks")).collect()}
    assert sorted(clicks) == [1, 2, 3, 5]
    assert clicks[2]["is_attributed"] == 1, "при конфликте дублей остаётся позитив"
    assert str(clicks[2]["attributed_time"]) == "2017-11-07 04:01:01"
    assert clicks[3]["attributed_time"] is None and clicks[3]["is_attributed"] == 1


def test_clean_drops_negative_ids(spark, tmp_path):
    cfg = make_cfg(tmp_path, {"etl.max_bad_rows_ratio": 0.5})
    from src.storage import Store

    store = Store(cfg)
    zip_from_csv_lines(
        [HEADER, "-1,10,1,1,100,2017-11-07 04:00:00,,0", "1,10,1,1,100,2017-11-07 04:01:00,,1"],
        store.local_path("raw", str(cfg.get("ingestion.file"))),
    )
    run_to_parquet(cfg, store)
    info = run_clean(cfg, store)
    assert (info["rows_bad"], info["negative_ids"], info["rows_out"]) == (1, 1, 1)
    assert read_clicks_parquet(spark, store.spark_path("clicks")).count() == 1


def test_quality_gate_blocks_garbage(spark, tmp_path):
    cfg = make_cfg(tmp_path)  # порог 1 %
    from src.storage import Store

    store = Store(cfg)
    zip_from_csv_lines([HEADER] + [f"{i},1,1,1,1,,,0" for i in range(1, 21)], store.local_path("raw", str(cfg.get("ingestion.file"))))
    run_to_parquet(cfg, store)
    with pytest.raises(DataQualityError, match="Битых строк"):
        run_clean(cfg, store)


def test_compression_benchmark_compares_codecs(spark, cfg, store, synthetic_zip):
    run_to_parquet(cfg, store)
    info = run_bench_compression(cfg, store)
    results = {row["codec"]: row for row in info["results"]}
    assert set(results) == {"-", "none", "snappy", "gzip", "zstd"}
    assert info["sample_rows"] == cfg.get("etl.compression_benchmark.sample_rows")
    assert results["-"]["bytes"] > results["snappy"]["bytes"] > results["zstd"]["bytes"]
    assert results["zstd"]["ratio_vs_csv"] > 1 and all(row["read_sec"] is not None for row in info["results"])
    assert not store.work_path(cfg, "bench").exists(), "scratch-файлы benchmark'а удаляются"
