"""Генерация признаков: счётчики, уникальность, window-фичи по времени и target encoding.

Все признаки строятся декларативно на DataFrame — Spark сам строит из них DAG и выполняет
распределённо. Целевая переменная используется только в target encoding, и там — только по
прошлым суткам (расширяющееся окно), чтобы не было утечки в валидацию.
"""
from __future__ import annotations

import math
import time

from pyspark.sql import Column, DataFrame, functions as F
from pyspark.sql.window import Window

from ..config import Config
from ..etl.clean import cache_level, data_files
from ..etl.io import read_clicks_parquet, write_partitioned_parquet
from ..results import human_size, save_json
from ..schemas import ID_COLUMNS, PARTITION_COLUMNS, ROW_ID, TARGET, row_id_column
from ..spark import get_spark
from ..storage import Store

DIMENSIONS = ["app", "device", "os", "channel"]
TIME_FEATURES = ["hour", "minute", "second", "day", "dow", "sec_from_midnight", "hour_sin", "hour_cos"]

DESCRIPTIONS = {
    "hour": "час клика (партиция)",
    "minute": "минута клика",
    "second": "секунда клика",
    "day": "день месяца",
    "dow": "день недели (1 — воскресенье)",
    "sec_from_midnight": "секунд с начала суток",
    "hour_sin": "sin(2π·hour/24) — циклическое кодирование часа",
    "hour_cos": "cos(2π·hour/24) — циклическое кодирование часа",
    "n_ip": "всего кликов с IP за период",
    "n_ip_60s": "кликов с IP за предыдущие 60 с, включая текущий",
    "n_ip_600s": "кликов с IP за предыдущие 10 мин, включая текущий",
    "delta_prev_ip": "секунд с предыдущего клика этого же IP",
    "delta_next_ip": "секунд до следующего клика этого же IP",
    "nuniq_app_per_ip": "число разных приложений у IP (точно: первый клик пары IP × приложение)",
    "nuniq_channel_per_ip": "число разных каналов у IP (точно: первый клик пары IP × канал)",
    "nuniq_device_per_ip": "число разных устройств у IP (точно: первый клик пары IP × устройство)",
}


def _description(name: str) -> str:
    if name in DESCRIPTIONS:
        return DESCRIPTIONS[name]
    if name.startswith("te_"):
        return f"target encoding: доля установок по {' × '.join(name[3:].split('_'))}, посчитанная только по прошлым суткам"
    if name.startswith("nuniq_ip_per_"):
        return f"число разных IP у значения {name[len('nuniq_ip_per_'):]} (approx_count_distinct)"
    if name.startswith("n_ip_"):
        return f"кликов с IP в значении {name[len('n_ip_'):]} за период"
    if name.startswith("n_"):
        return f"всего кликов в значении {name[2:]} за период"
    if name in ID_COLUMNS:
        return "исходный идентификатор клика"
    return ""


def te_key_sets(cfg: Config) -> list[list[str]]:
    feats = cfg.section("features")
    singles = [[str(k)] for k in feats.get("te_keys", [])]
    pairs = [[str(k) for k in pair] for pair in feats.get("te_pairs", [])]
    return singles + pairs


def window_seconds(cfg: Config) -> list[int]:
    return [int(s) for s in cfg.section("features").get("window_seconds", [])]


def feature_groups(cfg: Config) -> dict[str, list[str]]:
    """Признаки по группам; порядок внутри групп — это порядок колонок в датасете."""
    return {
        "ids": list(ID_COLUMNS),
        "time": list(TIME_FEATURES),
        "counts": [f"n_{d}" for d in DIMENSIONS] + ["n_ip"] + [f"n_ip_{d}" for d in DIMENSIONS],
        "uniqueness": [f"nuniq_ip_per_{d}" for d in DIMENSIONS]
        + ["nuniq_app_per_ip", "nuniq_channel_per_ip", "nuniq_device_per_ip"],
        "window": ["delta_prev_ip", "delta_next_ip"] + [f"n_ip_{s}s" for s in window_seconds(cfg)],
        "target_encoding": ["te_" + "_".join(keys) for keys in te_key_sets(cfg)],
    }


def model_features(cfg: Config) -> list[str]:
    groups = feature_groups(cfg)
    return [name for group, names in groups.items() if group != "ids" for name in names] + list(ID_COLUMNS)


DATASET_FEATURE_ORDER = ("time", "counts", "uniqueness", "window", "target_encoding")


def dataset_columns(cfg: Config) -> list[str]:
    """Колонки датасета признаков в физическом порядке: данные, затем партиции click_date/hour.

    hour входит и в признаки времени, и в партионные колонки: в файлах его нет, при чтении
    Spark добавляет партионные колонки в конец — поэтому здесь они стоят последними.
    """
    groups = feature_groups(cfg)
    features = [name for group in DATASET_FEATURE_ORDER for name in groups[group]]
    data_columns = [name for name in features if name not in PARTITION_COLUMNS]
    return [ROW_ID, *ID_COLUMNS, "click_time", *data_columns, TARGET, *PARTITION_COLUMNS]


# ---------------------------------------------------------------------------------------------- трансформации
def with_time_features(df: DataFrame) -> DataFrame:
    hour_angle = 2 * math.pi * F.col("hour") / 24
    return (
        df.withColumn("minute", F.minute("click_time"))
        .withColumn("second", F.second("click_time"))
        .withColumn("day", F.dayofmonth("click_time"))
        .withColumn("dow", F.dayofweek("click_time"))
        .withColumn("sec_from_midnight", F.col("hour") * 3600 + F.col("minute") * 60 + F.col("second"))
        .withColumn("hour_sin", F.sin(hour_angle))
        .withColumn("hour_cos", F.cos(hour_angle))
    )


UNIQUE_PER_IP = ("app", "channel", "device")  # число разных значений у IP; для os считается только число кликов пары


def with_ip_window_features(
    df: DataFrame,
    windows: list[int],
    dims: list[str] = DIMENSIONS,
    unique: tuple[str, ...] = UNIQUE_PER_IP,
) -> DataFrame:
    """Window-функции по IP: всё, что считается внутри одного IP.

    Таблица перетасовывается по ip один раз: кластеризация по ip покрывает и окна с ключом (ip, dim) —
    для них нужна только своя сортировка (ip, dim, время), которая при нехватке памяти сливается на диск.
    На каждую сортировку — один оператор Window: Spark объединяет окна только с одинаковыми ключом и
    порядком и только если они объявлены одним вызовом, поэтому окна «вся группа» (общее число кликов,
    число кликов пары, число разных значений) идут в том же операторе, что и окна с рамкой по времени.
    Каждый оператор Window держит буфер группы, и на полном датасете, где группы больше порога буфера,
    девять вложенных буферов на задачу заняли весь пул памяти исполнения.

    Поэтому ни один из этих признаков не считается join'ом со справочником `groupBy(ip, …)`: в реальных
    данных это сотни тысяч — миллионы строк, справочник либо не влезает в broadcast-хэш на драйвере, либо
    заставляет каждую задачу держать большую хэш-карту агрегации. Число разных значений считается точно:
    у первого по времени клика пары (ip, dim) ставится флаг 1, сумма флагов по IP — число разных dim у IP.
    """
    ts = F.col("click_time").cast("long")

    def whole(window: Window) -> Window:
        """Те же ключ и порядок, но рамка — вся группа (ROWS: клики с одинаковым временем считаются отдельно)."""
        return window.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)

    # Разбиение по ip покрывает и пары (ip, dim) — но только если оно уже есть: иначе Spark добавит
    # по перетасовке на каждую пару. Обратное неверно: разбиенное по (ip, dim) не покрывает окна по ip
    df = df.repartition("ip")
    for dim in dims:
        pair = Window.partitionBy("ip", dim).orderBy(ts)
        columns = {f"n_ip_{dim}": F.count(F.lit(1)).over(whole(pair))}
        if dim in unique:
            columns[f"_first_{dim}"] = (F.row_number().over(pair) == 1).cast("long")
        df = df.withColumns(columns)

    by_ip = Window.partitionBy("ip").orderBy(ts)
    columns = {
        "delta_prev_ip": ts - F.lag(ts, 1).over(by_ip),
        "delta_next_ip": F.lead(ts, 1).over(by_ip) - ts,
        "n_ip": F.count(F.lit(1)).over(whole(by_ip)),
        **{f"n_ip_{seconds}s": F.count(F.lit(1)).over(by_ip.rangeBetween(-seconds, 0)) for seconds in windows},
        **{f"nuniq_{dim}_per_ip": F.sum(f"_first_{dim}").over(whole(by_ip)) for dim in dims if dim in unique},
    }
    return df.withColumns(columns).drop(*(f"_first_{dim}" for dim in dims if dim in unique))


def expanding_target_encoding(
    df: DataFrame, keys: list[str], target: str, smoothing: float, day_col: str = "click_date"
) -> DataFrame:
    """Target encoding по расширяющемуся окну времени.

    Для суток d среднее значение target считается только по суткам *раньше* d. В первые сутки
    истории нет — там значение null (LightGBM умеет его обрабатывать); у значения, которое раньше
    не встречалось, — глобальный prior. Сглаживание: (sum + m·prior) / (count + m), где prior —
    доля позитивов по всем прошлым суткам.
    """
    daily = df.groupBy(day_col, *keys).agg(F.sum(target).alias("_sum"), F.count(F.lit(1)).alias("_cnt"))
    totals = daily.groupBy(day_col).agg(F.sum("_sum").alias("_total_sum"), F.sum("_cnt").alias("_total_cnt"))
    prior_window = Window.orderBy(day_col).rowsBetween(Window.unboundedPreceding, -1)
    totals = totals.select(
        day_col,
        (F.sum("_total_sum").over(prior_window) / F.sum("_total_cnt").over(prior_window)).alias("_prior"),
    )

    history = Window.partitionBy(*keys).orderBy(day_col).rowsBetween(Window.unboundedPreceding, -1)
    name = "te_" + "_".join(keys)
    return (
        daily.withColumn("_cum_sum", F.coalesce(F.sum("_sum").over(history), F.lit(0.0)))
        .withColumn("_cum_cnt", F.coalesce(F.sum("_cnt").over(history), F.lit(0.0)))
        .join(F.broadcast(totals), day_col)
        .withColumn(name, (F.col("_cum_sum") + smoothing * F.col("_prior")) / (F.col("_cum_cnt") + smoothing))
        .select(day_col, *keys, name)
    )


def build_feature_dataset(clicks: DataFrame, cfg: Config) -> DataFrame:
    """Полный набор признаков из очищенных кликов (одно декларативное выражение → DAG Spark)."""
    feats = cfg.section("features")
    rsd = float(feats["approx_rsd"])
    smoothing = float(feats["te_smoothing"])
    base = clicks.select(*ID_COLUMNS, "click_time", "click_date", "hour", TARGET)

    # Справочники по значению измерения — сотни и тысячи строк: такие таблицы транслируются (broadcast)
    # на большой факт. Всё, в чём ключ содержит ip, считает with_ip_window_features в разбиении по ip:
    # справочник по IP — это сотни тысяч строк, и каждой задаче он стоил бы большой хэш-карты
    lookup: list[tuple[DataFrame, list[str]]] = []
    for dim in DIMENSIONS:
        lookup.append(
            (
                base.groupBy(dim).agg(
                    F.count(F.lit(1)).alias(f"n_{dim}"),
                    F.approx_count_distinct("ip", rsd).alias(f"nuniq_ip_per_{dim}"),
                ),
                [dim],
            )
        )
    for keys in te_key_sets(cfg):
        lookup.append((expanding_target_encoding(base, keys, TARGET, smoothing), ["click_date", *keys]))

    # Window-фичи делают shuffle всей таблицы — применяем их до joins, пока таблица узкая
    df = with_time_features(base)
    df = with_ip_window_features(df, window_seconds(cfg))
    for mapping, keys in lookup:
        df = df.join(F.broadcast(mapping), on=keys, how="left")
    return df.withColumn(ROW_ID, row_id_column()).select(*dataset_columns(cfg))


# ---------------------------------------------------------------------------------------------- шаг пайплайна
def run_features(cfg: Config, store: Store) -> dict:
    """Шаг build_features: клики из processed/clicks → датасет признаков в features/."""
    spark = get_spark(cfg)
    clicks = read_clicks_parquet(spark, store.spark_path("clicks"))
    use_cache = bool(cfg.get("etl.cache", True))
    level = str(cfg.get("etl.cache_level", "MEMORY_AND_DISK"))
    if use_cache:
        clicks.persist(cache_level(level))

    def scan() -> None:
        clicks.agg(F.approx_count_distinct("ip", 0.01), F.sum(TARGET)).first()

    started = time.perf_counter()
    scan()
    cold_sec = time.perf_counter() - started
    warm_sec = None
    if use_cache:
        started = time.perf_counter()
        scan()
        warm_sec = time.perf_counter() - started

    compression = str(cfg.get("features.compression", "zstd"))
    target = store.spark_path("features")
    write_partitioned_parquet(
        build_feature_dataset(clicks, cfg), target, compression, int(cfg.get("etl.write_partitions"))
    )
    if use_cache:
        clicks.unpersist()

    features = spark.read.parquet(target).withColumn("click_date", F.col("click_date").cast("date"))
    names = model_features(cfg)
    stats = features.agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum(TARGET).alias("positives"),
        *[
            F.round(F.avg(F.when(F.col(name).isNull(), 1.0).otherwise(0.0)), 5).alias(f"null_{name}")
            for name in names
        ],
        *[F.round(F.avg(name), 4).alias(f"mean_{name}") for name in names],
        *[F.min(name).cast("double").alias(f"min_{name}") for name in names],
        *[F.max(name).cast("double").alias(f"max_{name}") for name in names],
    ).first()
    by_day = features.groupBy("click_date").agg(
        F.count(F.lit(1)).alias("rows"), F.sum(TARGET).alias("positives")
    ).orderBy("click_date")
    files = data_files(store, "features")

    info = {
        "rows": int(stats["rows"]),
        "positives": int(stats["positives"] or 0),
        "positive_rate": round(int(stats["positives"] or 0) / int(stats["rows"]), 6) if stats["rows"] else None,
        "compression": compression,
        "parquet_bytes": sum(size for _, size in files),
        "files": len(files),
        "by_day": [{**{k: (str(v) if k == "click_date" else int(v)) for k, v in row.asDict().items()}} for row in by_day.collect()],
        "n_model_features": len(names),
        "features": {
            name: {
                "group": next(g for g, cols in feature_groups(cfg).items() if name in cols),
                "description": _description(name),
                "null_share": float(stats[f"null_{name}"]) if stats[f"null_{name}"] is not None else None,
                "mean": float(stats[f"mean_{name}"]) if stats[f"mean_{name}"] is not None else None,
                "min": stats[f"min_{name}"],
                "max": stats[f"max_{name}"],
            }
            for name in names
        },
        "cache": {
            "enabled": use_cache,
            "level": level,
            "cold_scan_sec": round(cold_sec, 1),
            "warm_scan_sec": round(warm_sec, 1) if warm_sec is not None else None,
            "speedup": round(cold_sec / warm_sec, 2) if warm_sec else None,
        },
    }
    save_json(cfg, "features.json", info)
    print(
        f"features: {info['rows']:,} строк × {len(names)} признаков, Parquet/{compression} "
        f"{human_size(info['parquet_bytes'])}, позитивов {info['positives']:,} ({info['positive_rate']:.2%})"
    )
    return info
