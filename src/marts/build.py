"""Шаги build_marts и refresh_dashboard: агрегаты в Spark, загрузка в ClickHouse, чек-лист DataLens."""
from __future__ import annotations

from pyspark.sql import functions as F

from ..config import Config
from ..etl.clean import cache_level
from ..etl.io import read_clicks_parquet
from ..results import load_json, save_json
from ..spark import get_spark
from ..storage import Store
from ..summary import finalize_run
from ..training.split import holdout_frame, read_features, time_split
from . import spec
from .clickhouse import load_marts, table_name

AGGREGATE_MARTS = ["hourly", "funnel", "channel", "device_os", "top_ip"]
DEFAULT_CUT_SHARE = 0.20


def run_build_marts(cfg: Config, store: Store) -> dict:
    """Шаг build_marts: пять витрин по очищенным кликам → Parquet в marts/ → ClickHouse (если включён)."""
    spark = get_spark(cfg)
    clicks = read_clicks_parquet(spark, store.spark_path("clicks"))
    level = str(cfg.get("etl.cache_level", "MEMORY_AND_DISK"))
    clicks.persist(cache_level(level))

    frames = {
        "hourly": spec.hourly(clicks),
        "funnel": spec.funnel(clicks),
        "channel": spec.channel(clicks),
        "device_os": spec.device_os(clicks),
        "top_ip": spec.top_ip(clicks, int(cfg.get("clickhouse.top_ip_n", 1000))),
    }
    info: dict[str, dict] = {}
    for name, frame in frames.items():
        frame.write.mode("overwrite").parquet(store.spark_path("marts", name))
        info[name] = {"rows": spark.read.parquet(store.spark_path("marts", name)).count(), "table": table_name(cfg, name)}
    clicks.unpersist()

    loaded = load_marts(cfg, store, AGGREGATE_MARTS)
    for name, status in loaded.items():
        info[name].update(status)
        note = f"→ {status['table']} ({status['rows']} строк)" if "table" in status else f"— ClickHouse пропущен: {status['skipped']}"
        print(f"build_marts [{name}]: {info[name]['rows']} строк {note}")
    save_json(cfg, "clickhouse_marts.json", {"marts": info})
    return {"marts": info}


def fraud_threshold(cfg: Config) -> float:
    """Порог скора, ниже которого клик считается фродом: отсекаем DEFAULT_CUT_SHARE трафика с наименьшим скором."""
    metrics = load_json(cfg, "metrics.json", default={}) or {}
    for row in metrics.get("business_cut", {}).get("lgbm", []):
        if abs(float(row["cut_share"]) - DEFAULT_CUT_SHARE) < 1e-6 and row.get("score_threshold") is not None:
            return float(row["score_threshold"])
    return 0.5


def run_refresh_dashboard(cfg: Config, store: Store) -> dict:
    """Шаг refresh_dashboard: витрина предсказаний на тесте и «новых данных» → ClickHouse; дашборд DataLens строится по ней."""
    spark = get_spark(cfg)
    limit_rows = int(cfg.get("baseline.predict_sample_rows", 2_000_000))
    features = read_features(spark, store)
    last_day = holdout_frame(features, time_split(features, cfg))  # предсказания есть только для последних суток
    # row_id — хеш, поэтому первые по нему строки дают равномерную (и воспроизводимую) подвыборку всех периодов
    scores = {
        "lgbm": spark.read.parquet(store.spark_path("models", "lgbm", "holdout_scores")).orderBy("row_id").limit(limit_rows),
        "baseline": spark.read.parquet(store.spark_path("models", "baseline", "holdout_scores")),
    }
    finetuned_path = store.spark_path("models", "lgbm", "finetuned", "holdout_scores")
    finetuned = spark.read.parquet(finetuned_path) if store.exists("models", "lgbm", "finetuned", "holdout_scores") else None
    threshold = fraud_threshold(cfg)
    mart = spec.predictions(last_day, scores, threshold, finetuned)
    mart.write.mode("overwrite").parquet(store.spark_path("marts", "predictions"))
    rows = spark.read.parquet(store.spark_path("marts", "predictions")).count()

    loaded = load_marts(cfg, store, ["predictions"])
    status = loaded["predictions"]
    info = {
        "predictions": {"rows": rows, "table": table_name(cfg, "predictions"), "fraud_threshold": threshold, **status}
    }
    note = f"→ {status['table']}" if "table" in status else f"— ClickHouse пропущен: {status['skipped']}"
    print(f"refresh_dashboard: витрина предсказаний {rows:,} строк, порог фрода {threshold:.6f} {note}")
    print("Дашборд DataLens: подключение → ClickHouse, чарты по docs/dashboard.md")
    # это последний шаг: обновляем сводку и график времени вместе с их копиями в models/report/
    finalize_run(cfg, store, pending={"refresh_dashboard": info})
    return info
