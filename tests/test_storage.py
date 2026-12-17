"""Слой хранения: пути для Spark и pyarrow, файлы, JSON, Parquet с hive-партициями."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest

from src.config import load_config
from src.spark import AWS_SDK_V1_BUNDLE, hadoop_version, path_to_uri, s3_jars
from src.storage import HIVE_PARTITIONING, MissingCredentials, Store

SAMPLE = pa.table({"ip": pa.array([1, 2], pa.int64()), "score": pa.array([0.25, 0.5], pa.float64())})


def test_local_store_paths(cfg, store):
    assert store.backend == "local" and not store.is_s3
    assert store.spark_path("raw", "train.csv.zip").startswith("file://")
    assert store.spark_path("raw", "train.csv.zip").endswith("/raw/train.csv.zip")
    assert store.local_path("models", "lgbm").as_posix().endswith("/models/lgbm")
    assert store.rel("models", "lgbm", "model.txt") == "models/lgbm/model.txt"
    assert store.work_path(cfg, "x.bin").as_posix().endswith("/work/x.bin")
    with pytest.raises(ValueError, match="local_path"):
        Store(load_config(overrides={"storage.backend": "s3", "storage.root": "s3a://b"})).local_path("raw")


def test_bytes_files_and_json_roundtrip(cfg, store, tmp_path):
    store.put_bytes(b"abc", "models", "x.bin")
    assert store.exists("models", "x.bin") and store.size_bytes("models", "x.bin") == 3
    assert store.list_files("models") == [("x.bin", 3)]

    local = tmp_path / "local.bin"
    local.write_bytes(b"hello")
    store.put_file(local, "raw", "train.csv.zip")
    assert store.exists("raw", "train.csv.zip") and store.size_bytes("raw") == 5

    downloaded = tmp_path / "copy" / "train.csv.zip"
    assert store.get_file("raw", "train.csv.zip", dest=downloaded) == downloaded
    assert downloaded.read_bytes() == b"hello"

    store.write_json({"rows": 10, "note": "привет"}, "models", "report", "metrics.json")
    assert store.read_json("models", "report", "metrics.json") == {"rows": 10, "note": "привет"}

    store.delete("models", "x.bin")
    assert not store.exists("models", "x.bin")
    assert store.exists("models", "report"), "удаление одного файла не трогает соседние"


def test_parquet_roundtrip_with_hive_partitions(store):
    store.write_parquet(SAMPLE, "models", "eval", "scores.parquet")
    assert store.read_parquet("models", "eval", "scores.parquet", partitioning=None).to_pydict() == {
        "ip": [1, 2],
        "score": [0.25, 0.5],
    }

    for day, rows in (("2017-11-07", [1, 2]), ("2017-11-08", [3])):
        table = pa.table({"ip": pa.array(rows, pa.int64()), "score": pa.array([0.1] * len(rows), pa.float64())})
        store.write_parquet(table, "features", f"click_date={day}", "hour=4", "part-0.parquet")
    dataset = store.read_parquet("features")
    assert dataset.column_names == ["ip", "score", "click_date", "hour"]
    assert dataset.column("hour").type == pa.int32() and dataset.column("click_date").type == pa.date32()
    assert len(dataset) == 3


def test_missing_dataset_is_reported(store):
    with pytest.raises(FileNotFoundError, match="сначала выполните предыдущие шаги"):
        store.read_parquet("models", "lgbm", "eval_scores", partitioning=None)


def test_s3_store_paths_and_credentials(monkeypatch):
    cfg = load_config(overrides={"storage.backend": "s3", "storage.root": "s3a://clicksentry-prod"})
    store = Store(cfg)
    assert store.is_s3 and store.bucket == "clicksentry-prod"
    assert store.spark_path("features") == "s3a://clicksentry-prod/features"
    with pytest.raises(MissingCredentials, match="YC_ACCESS_KEY_ID"):
        _ = store.fs  # ключей в окружении нет — обращаться к хранилище нельзя
    monkeypatch.setenv("YC_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("YC_SECRET_ACCESS_KEY", "not-a-real-secret")
    assert store.fs is not None, "с ключами файловая система создаётся"


def test_invalid_s3_root_is_rejected():
    with pytest.raises(ValueError, match="s3a://"):
        Store(load_config(overrides={"storage.backend": "s3", "storage.root": "data"}))
    with pytest.raises(ValueError, match="storage.backend"):
        Store(load_config(overrides={"storage.backend": "hdfs"}))


def test_s3_jars_follow_bundled_hadoop(cfg):
    version = tuple(int(part) for part in hadoop_version().split(".")[:3])
    expected = f"org.apache.hadoop:hadoop-aws:{hadoop_version()}"
    if version < (3, 4, 0):
        expected += f",{AWS_SDK_V1_BUNDLE}"  # старые hadoop-aws сами SDK не приносят
    assert s3_jars(cfg) == expected
    assert hadoop_version().count(".") == 2, "версия вида 3.5.0"


def test_ivy_cache_is_pinned_inside_project(monkeypatch, tmp_path):
    from src.spark import ivy_dir

    assert ivy_dir(load_config(overrides={"spark.ivy_dir": ""})) is None, "пустое значение — каталог Spark по умолчанию"
    monkeypatch.setattr("src.spark.REPO_ROOT", tmp_path)
    assert ivy_dir(load_config(overrides={"spark.ivy_dir": "data/work/ivy"})) == (tmp_path / "data" / "work" / "ivy").as_posix()
    assert (tmp_path / "data" / "work" / "ivy").is_dir(), "каталог создаётся до старта Spark"
    absolute = tmp_path / "big-disk" / "ivy"
    assert ivy_dir(load_config(overrides={"spark.ivy_dir": str(absolute)})) == absolute.as_posix() and absolute.is_dir()


def test_path_to_uri_quotes_non_ascii_paths():
    assert path_to_uri(Path("/tmp/x")) in ("file:///tmp/x", "file:///G:/tmp/x")
    uri = path_to_uri(Path("G:/data/автоматизация"))
    assert uri.startswith("file://") and "%D0%B0" in uri, "кириллица кодируется в percent-encoding для JVM"
