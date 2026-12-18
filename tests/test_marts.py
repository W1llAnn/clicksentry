"""Витрины: агрегаты Spark, соответствие колонок DDL ClickHouse, подключение без ключей в коде."""
from __future__ import annotations

from datetime import date

import pytest
from pyspark.sql import functions as F

from src.marts import spec
from src.marts.build import fraud_threshold
from src.marts.clickhouse import TABLES, _identifier, connection_params, table_name
from src.results import save_json
from tests.conftest import clicks_from_rows

MART_ROWS = [
    dict(ip=1, app=10, device=1, os=1, channel=100, click_time="2017-11-07 04:00:00", is_attributed=0),
    dict(ip=1, app=11, device=1, os=1, channel=100, click_time="2017-11-07 04:10:00", is_attributed=1),
    dict(ip=1, app=10, device=2, os=2, channel=101, click_time="2017-11-07 05:00:00", is_attributed=0),
    dict(ip=2, app=10, device=2, os=2, channel=101, click_time="2017-11-08 04:00:00", is_attributed=0),
]


def _clicks(spark):
    return clicks_from_rows(spark, MART_ROWS)


def _predictions(spark):
    features = _clicks(spark).select("ip", "app", "device", "os", "channel", "click_time", "click_date", "hour")
    features = features.withColumn("row_id", F.xxhash64("ip", "app", "device", "os", "channel", "click_time"))
    ids = [r["row_id"] for r in features.orderBy("click_time").collect()]
    scores = {
        "lgbm": spark.createDataFrame(
            [(ids[0], 0.01, 0, "test"), (ids[1], 0.90, 1, "new_check"), (ids[2], 0.02, 0, "test")],
            "row_id long, score double, is_attributed int, period string",
        ),
        "baseline": spark.createDataFrame([(ids[0], 0.3), (ids[1], 0.6), (ids[2], 0.2)], "row_id long, score double"),
    }
    return features, scores, ids


def _builders():
    return {
        "hourly": lambda c: spec.hourly(c),
        "funnel": lambda c: spec.funnel(c),
        "channel": lambda c: spec.channel(c),
        "device_os": lambda c: spec.device_os(c),
        "top_ip": lambda c: spec.top_ip(c, 10),
    }


@pytest.mark.parametrize("name", list(TABLES))
def test_ddl_matches_spark_columns_in_order(spark, name):
    """Порядок и состав колонок витрины в Spark совпадают с DDL — так insert_df раскладывает колонки по именам."""
    if name == "predictions":
        frame = spec.predictions(*_predictions(spark)[:2], fraud_threshold=0.05)
    else:
        frame = _builders()[name](_clicks(spark))
    assert frame.columns == spec.mart_columns(name)
    assert "ENGINE = MergeTree" in TABLES[name]


def test_hourly_and_funnel_aggregate_per_hour(spark):
    hourly = spec.hourly(_clicks(spark)).orderBy("click_date", "hour").collect()
    assert [(r["clicks"], r["downloads"]) for r in hourly] == [(2, 1), (1, 0), (1, 0)]
    assert hourly[0]["download_rate"] == pytest.approx(0.5)
    funnel = spec.funnel(_clicks(spark)).orderBy("click_date", "hour").collect()
    assert funnel[0]["uniq_ip"] == 1 and funnel[0]["uniq_app"] == 2


def test_channel_and_device_os(spark):
    channel = {r["channel"]: r for r in spec.channel(_clicks(spark)).collect()}
    assert channel[100]["clicks"] == 2 and channel[100]["downloads"] == 1 and channel[100]["uniq_app"] == 2
    assert channel[101]["download_rate"] == 0.0
    device_os = {(r["device"], r["os"]): r["clicks"] for r in spec.device_os(_clicks(spark)).collect()}
    assert device_os == {(1, 1): 2, (2, 2): 2}


def test_top_ip_is_sorted_and_limited(spark):
    top = spec.top_ip(_clicks(spark), 1).collect()
    assert len(top) == 1 and top[0]["ip"] == 1 and top[0]["clicks"] == 3
    assert top[0]["uniq_app"] == 2 and str(top[0]["first_click"]) == "2017-11-07 04:00:00"


def test_predictions_join_scores_and_flag_fraud(spark):
    features, scores, ids = _predictions(spark)
    scored = features.where(F.col("row_id").isin(ids[:3]))
    mart = spec.predictions(scored, scores, fraud_threshold=0.05).orderBy("click_time").collect()
    assert len(mart) == 3 and [r["is_fraud"] for r in mart] == [1, 0, 1], "скор LightGBM ниже порога → фрод"
    assert mart[1]["is_attributed"] == 1 and mart[0]["score_baseline"] == pytest.approx(0.3)
    assert {r["row_id"] for r in mart} == set(ids[:3])


def test_predictions_carry_period_and_finetuned_score_only_where_checked(spark):
    features, scores, ids = _predictions(spark)
    finetuned = spark.createDataFrame([(ids[1], 0.95)], "row_id long, score double")
    mart = {r["row_id"]: r for r in spec.predictions(features, scores, fraud_threshold=0.05, finetuned=finetuned).collect()}
    assert [mart[row_id]["period"] for row_id in ids[:3]] == ["test", "new_check", "test"]
    assert mart[ids[1]]["score_lgbm_finetuned"] == pytest.approx(0.95)
    assert mart[ids[0]]["score_lgbm_finetuned"] is None, "дотюненная модель проверена только на новых данных"
    assert ids[3] not in mart, "строки без предсказаний в витрину не попадают"


def test_mart_dtypes_follow_clickhouse_ddl():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "click_date": pd.Series([date(2017, 11, 7)], dtype=object),
            "hour": pd.Series([4], dtype="int32"),
            "clicks": pd.Series([5], dtype="int64"),
            "downloads": pd.Series([1], dtype="int64"),
            "download_rate": pd.Series([0.2], dtype="float64"),
        }
    )
    coerced = frame.astype(spec.mart_dtypes("hourly"))
    assert [str(coerced[c].dtype) for c in frame.columns] == ["datetime64[ns]", "uint8", "uint64", "uint64", "float64"]
    predictions = spec.mart_dtypes("predictions")
    assert predictions["score_lgbm_finetuned"] == "float32" and "period" not in predictions
    assert set(spec.mart_dtypes("top_ip")) == {"ip", "clicks", "downloads", "uniq_app", "uniq_channel", "download_rate", "first_click", "last_click"}


def test_fraud_threshold_comes_from_business_table(cfg):
    assert fraud_threshold(cfg) == 0.5, "без посчитанных метрик — порог по умолчанию"
    save_json(cfg, "metrics.json", {"business_cut": {"lgbm": [{"cut_share": 0.2, "score_threshold": 0.0042}]}})
    assert fraud_threshold(cfg) == pytest.approx(0.0042)


def test_clickhouse_connection_needs_env_and_uses_no_inline_secrets(cfg, monkeypatch):
    for name in ("CH_HOST", "CH_PORT", "CH_USER", "CH_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="CH_HOST"):
        connection_params(cfg)
    monkeypatch.setenv("CH_HOST", "rc1a-xxxx.mdb.yandexcloud.net")
    monkeypatch.setenv("CH_USER", "dashboard_ro")
    monkeypatch.setenv("CH_PASSWORD", "not-a-real-password")
    params = connection_params(cfg)
    assert params["port"] == 8443 and params["secure"] is True, "Managed ClickHouse — HTTPS на 8443"
    assert params["database"] == "clicksentry" and params["username"] == "dashboard_ro"
    assert table_name(cfg, "hourly") == "mart_hourly_clicks"


def test_bad_identifiers_are_rejected():
    assert _identifier("mart_top_ip") == "mart_top_ip"
    for bad in ("table; DROP TABLE x", "1table", "", "tab le"):
        with pytest.raises(ValueError):
            _identifier(bad)
