"""Конфигурация: слияние YAML-профилей, точечные переопределения, чтение секретов только из окружения."""
from __future__ import annotations

import pytest

from src.config import Config, deep_merge, load_config, parse_value


def test_deep_merge_merges_nested_dicts_and_replaces_scalars():
    base = {"a": {"x": 1, "y": 2}, "list": [1, 2]}
    merged = deep_merge(base, {"a": {"y": 3, "z": 4}, "list": [9]})
    assert merged == {"a": {"x": 1, "y": 3, "z": 4}, "list": [9]}
    assert base["a"]["y"] == 2, "исходный словарь не должен меняться"


def test_parse_value_understands_yaml_scalars():
    assert parse_value("true") is True
    assert parse_value("10") == 10
    assert parse_value("null") is None
    assert parse_value("[none, snappy]") == ["none", "snappy"]
    assert parse_value("s3a://bucket") == "s3a://bucket"


def test_config_dotted_access_and_defaults():
    cfg = Config({"spark": {"master": "local[*]"}, "n": 3})
    assert cfg.get("spark.master") == "local[*]"
    assert cfg.get("spark.missing", "fallback") == "fallback"
    assert cfg.get("n") == 3
    assert cfg.section("spark") == {"master": "local[*]"}
    with pytest.raises(KeyError):
        cfg.section("nope.deep")


def test_load_config_applies_dotted_overrides(tmp_path):
    cfg = load_config(overrides={"spark.shuffle_partitions": 8, "etl.compression_benchmark.codecs": ["zstd"]})
    assert cfg.get("spark.shuffle_partitions") == 8
    assert cfg.get("etl.compression_benchmark.codecs") == ["zstd"]
    assert cfg.get("etl.compression_benchmark.sample_rows") == 5_000_000, "нетронутые ключи остаются из default.yaml"
    assert cfg.source == "default.yaml"


def test_profile_overrides_default(tmp_path):
    profile = tmp_path / "tiny.yaml"
    profile.write_text("lgbm:\n  num_boost_round: 7\n", encoding="utf-8")
    cfg = load_config(profile, overrides={"spark.master": "local[1]"})
    assert cfg.get("lgbm.num_boost_round") == 7
    assert cfg.get("lgbm.learning_rate") is None and cfg.get("lgbm.params.learning_rate") == 0.1
    assert cfg.get("spark.master") == "local[1]"
    assert cfg.source == "tiny.yaml"


def test_shipped_profiles_exist(monkeypatch):
    monkeypatch.setenv("YC_BUCKET_NAME", "clicksentry-test-bucket")
    for name in ("local", "datasphere"):
        cfg = load_config(name)
        assert cfg.get("storage.backend") in ("local", "s3")
    cloud = load_config("datasphere")
    assert cloud.get("storage.backend") == "s3"
    assert cloud.get("storage.root") == "s3a://clicksentry-test-bucket", "имя бакета берётся из окружения"
    assert cloud.get("spark.ui") is False, "в облаке Spark UI выключен: в нём видны ключи доступа"
    assert load_config("local").get("storage.backend") == "local"
    assert load_config("local").get("clickhouse.enabled") is False


def test_missing_env_reference_is_reported(monkeypatch):
    monkeypatch.delenv("YC_BUCKET_NAME", raising=False)
    with pytest.raises(RuntimeError, match="YC_BUCKET_NAME"):
        load_config("datasphere")


def test_secrets_are_never_stored_in_config(monkeypatch):
    """В конфиге — только имена переменных окружения; значений ключей там быть не может."""
    monkeypatch.setenv("YC_BUCKET_NAME", "clicksentry-test-bucket")
    monkeypatch.setenv("YC_SECRET_ACCESS_KEY", "super-secret-value-123")
    cfg = load_config("datasphere")
    dumped = repr(cfg.as_dict())
    assert "super-secret-value-123" not in dumped
    assert cfg.get("storage.s3.access_key_env") == "YC_ACCESS_KEY_ID"
    assert cfg.get("storage.s3.secret_key_env") == "YC_SECRET_ACCESS_KEY"
