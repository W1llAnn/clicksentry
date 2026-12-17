"""Разбиение данных по времени: train / valid / test и «новые данные» для дотюнинга.

Данные упорядочены по времени и разделены на непересекающиеся периоды — модель всегда
предсказывает «будущее» относительно того, на чём училась, так что утечки по времени нет.
Последние сутки датасета играют роль будущего: их начало — отложенный тест, остаток — клики,
которые «пришли» уже после обучения базовой модели.

    train      все сутки до valid                      обучение базовой модели
    valid      split.valid_days суток                  early stopping и подбор параметров
    test       первые split.test_hours часов           финальная проверка базовой модели
    new_fit    следующие split.new_fit_hours часов     «новые данные» — дотюнинг
    new_stop   следующие split.new_stop_hours часов    early stopping при дотюнинге
    new_check  остаток последних суток                 проверка качества после дотюнинга

Условия периодов написаны через колонки партиций (click_date, hour), поэтому Spark читает
только нужные партиции.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import pandas as pd
from pyspark.sql import Column, DataFrame, functions as F

from ..config import Config
from ..schemas import ROW_ID, TARGET

PERIODS = ("train", "valid", "test", "new_fit", "new_stop", "new_check")
HOLDOUT_PERIODS = ("test", "new_fit", "new_stop", "new_check")  # последние сутки: их модель не видела при обучении
NEW_PERIODS = ("new_fit", "new_stop", "new_check")
SCORED_PERIODS = ("valid", *HOLDOUT_PERIODS)  # где обе модели предсказывают
HEADLINE_PERIOD = "test"  # метрики для отчёта: эти данные не влияли ни на обучение, ни на отбор итерации
PERIOD_LABELS = {
    "train": "обучение",
    "valid": "валидация",
    "test": "тест",
    "new_fit": "новые данные: дотюнинг",
    "new_stop": "новые данные: early stopping",
    "new_check": "новые данные: проверка",
}


@dataclass(frozen=True)
class TimeSplit:
    """Границы периодов: сутки [valid_start, last_day) — валидация, последние сутки делятся по часам."""

    valid_start: date
    last_day: date
    first_hour: int
    new_fit_hour: int
    new_stop_hour: int
    new_check_hour: int
    day_end: datetime

    def condition(self, period: str) -> Column:
        """Условие принадлежности строки периоду."""
        last = F.col("click_date") == F.lit(self.last_day)
        hour = F.col("hour")
        if period == "train":
            return F.col("click_date") < F.lit(self.valid_start)
        if period == "valid":
            return (F.col("click_date") >= F.lit(self.valid_start)) & (F.col("click_date") < F.lit(self.last_day))
        if period == "test":
            return last & (hour < F.lit(self.new_fit_hour))
        if period == "new_fit":
            return last & (hour >= F.lit(self.new_fit_hour)) & (hour < F.lit(self.new_stop_hour))
        if period == "new_stop":
            return last & (hour >= F.lit(self.new_stop_hour)) & (hour < F.lit(self.new_check_hour))
        if period == "new_check":
            return last & (hour >= F.lit(self.new_check_hour))
        raise ValueError(f"Неизвестный период {period!r}: ожидается один из {PERIODS}")

    def bounds(self) -> dict[str, tuple[datetime, datetime]]:
        """Границы [начало, конец) периодов от valid до new_check: конец одного — начало следующего."""
        day = datetime.combine(self.last_day, time.min)
        starts = {
            "valid": datetime.combine(self.valid_start, time.min),
            "test": day + timedelta(hours=self.first_hour),
            "new_fit": day + timedelta(hours=self.new_fit_hour),
            "new_stop": day + timedelta(hours=self.new_stop_hour),
            "new_check": day + timedelta(hours=self.new_check_hour),
        }
        names = list(starts)
        return {
            name: (starts[name], starts[names[index + 1]] if index + 1 < len(names) else self.day_end)
            for index, name in enumerate(names)
        }

    def describe(self) -> dict[str, dict]:
        """Границы периодов в виде текста (для отчёта); для train известен только конец."""
        info = {
            name: {"start": f"{start:%Y-%m-%d %H:%M}", "end": f"{stop:%Y-%m-%d %H:%M}", "role": PERIOD_LABELS[name]}
            for name, (start, stop) in self.bounds().items()
        }
        info["train"] = {"start": None, "end": info["valid"]["start"], "role": PERIOD_LABELS["train"]}
        return {name: info[name] for name in PERIODS}


def time_split(features: DataFrame, cfg: Config) -> TimeSplit:
    """Границы периодов по фактическим данным: последние сутки делятся по часам на тест и «новые данные»."""
    days = features.groupBy("click_date").agg(F.min("hour").alias("first_hour"), F.max("hour").alias("last_hour")).collect()
    valid_days = int(cfg.get("split.valid_days", 1))
    if len(days) < valid_days + 2:
        raise ValueError(
            f"Для разбиения нужно не меньше {valid_days + 2} суток (обучение, {valid_days} сут. валидации и тест), "
            f"в данных {len(days)}"
        )
    last = max(days, key=lambda row: row["click_date"])
    last_day: date = last["click_date"]
    first_hour, last_hour = int(last["first_hour"]), int(last["last_hour"])
    fit_hour = first_hour + int(cfg.get("split.test_hours", 6))
    stop_hour = fit_hour + int(cfg.get("split.new_fit_hours", 2))
    check_hour = stop_hour + int(cfg.get("split.new_stop_hours", 1))
    if check_hour > last_hour:
        raise ValueError(
            f"Периоды не помещаются в последние сутки (часы {first_hour}–{last_hour}): на new_check не остаётся данных. "
            f"Уменьшите split.test_hours / split.new_fit_hours / split.new_stop_hours"
        )
    return TimeSplit(
        valid_start=last_day - timedelta(days=valid_days),
        last_day=last_day,
        first_hour=first_hour,
        new_fit_hour=fit_hour,
        new_stop_hour=stop_hour,
        new_check_hour=check_hour,
        day_end=datetime.combine(last_day, time.min) + timedelta(hours=last_hour + 1),
    )


def period_column(split: TimeSplit) -> Column:
    """Имя периода последних суток для каждой строки (test / new_fit / new_stop / new_check)."""
    last = F.col("click_date") == F.lit(split.last_day)
    hour = F.col("hour")
    return (
        F.when(last & (hour >= F.lit(split.new_check_hour)), F.lit("new_check"))
        .when(last & (hour >= F.lit(split.new_stop_hour)), F.lit("new_stop"))
        .when(last & (hour >= F.lit(split.new_fit_hour)), F.lit("new_fit"))
        .otherwise(F.lit("test"))
    )


def read_features(spark, store) -> DataFrame:
    """Датасет признаков из зоны features с явными типами партионных колонок."""
    from ..etl.io import read_clicks_parquet

    return read_clicks_parquet(spark, store.spark_path("features"))


def period_frame(features: DataFrame, split: TimeSplit, period: str) -> DataFrame:
    return features.where(split.condition(period))


def train_frame(features: DataFrame, cfg: Config, split: TimeSplit | None = None) -> DataFrame:
    split = split or time_split(features, cfg)
    return period_frame(features, split, "train")


def valid_frame(features: DataFrame, cfg: Config, split: TimeSplit | None = None) -> DataFrame:
    split = split or time_split(features, cfg)
    return period_frame(features, split, "valid")


def holdout_frame(features: DataFrame, split: TimeSplit) -> DataFrame:
    """Тест и «новые данные» — последние сутки: модель не видела их при обучении."""
    return features.where(F.col("click_date") == F.lit(split.last_day))


def split_stats(features: DataFrame, split: TimeSplit) -> dict[str, dict]:
    """Границы, строки и установки по каждому периоду — таблица разбиения для отчёта (один проход по данным)."""
    label = F.lit("train")
    for period in PERIODS[1:]:
        label = F.when(split.condition(period), F.lit(period)).otherwise(label)
    rows = features.select(label.alias("period"), TARGET).groupBy("period").agg(
        F.count(F.lit(1)).alias("rows"), F.sum(TARGET).alias("positives")
    ).collect()
    counts = {row["period"]: {"rows": int(row["rows"]), "positives": int(row["positives"] or 0)} for row in rows}
    description = split.describe()
    return {name: {**description[name], **counts.get(name, {"rows": 0, "positives": 0})} for name in PERIODS}


def evaluation_bucket_filter(n_rows: int, max_rows: int | None, buckets: int = 1000) -> Column | None:
    """Фильтр детерминированной подвыборки по бакету row_id.

    Одна и та же подвыборка используется обеими моделями и шагом evaluate, поэтому их
    предсказания сравниваются на одинаковых строках без join'ов по ключам.
    """
    if max_rows is None or n_rows <= max_rows:
        return None
    share = max(1, math.ceil(buckets * max_rows / n_rows))
    return F.pmod(F.col(ROW_ID), F.lit(buckets)) < F.lit(share)


def sample_for_boosting(train: DataFrame, cfg: Config) -> tuple[DataFrame, dict]:
    """Для LightGBM: все позитивы и neg_ratio × |позитивов| случайных негативов (фиксированный seed)."""
    ratio = cfg.get("lgbm.neg_ratio")
    counts = train.agg(
        F.sum(F.when(F.col(TARGET) == 1, 1).otherwise(0)).alias("pos"),
        F.sum(F.when(F.col(TARGET) == 0, 1).otherwise(0)).alias("neg"),
    ).first()
    pos, neg = int(counts["pos"] or 0), int(counts["neg"] or 0)
    fraction = 1.0
    if ratio is not None and neg:
        fraction = min(1.0, float(ratio) * pos / neg)
    sampled = train.where((F.col(TARGET) == 1) | (F.rand(int(cfg.get("project.seed", 42))) < F.lit(fraction)))
    return sampled, {
        "train_positives": pos,
        "train_negatives": neg,
        "neg_ratio": ratio,
        "negative_fraction": fraction,
        "negative_keep_share": f"{fraction:.6f}",
    }


def to_pandas(df: DataFrame, feature_names: list[str], extra: list[str] = ()) -> pd.DataFrame:
    """DataFrame → pandas через Arrow; признаки сразу во float32, чтобы не удваивать память."""
    return df.select(
        *[F.col(name).cast("float").alias(name) for name in feature_names],
        F.col(TARGET).cast("byte"),
        *[F.col(name) for name in extra],
    ).toPandas()


def recalibrate(probability, negative_fraction: float):
    """Возвращает вероятности к исходному распределению классов после negative sampling.

    В выборке негативы оставлены с вероятностью r, поэтому модель завышает P(y=1):
    p / (1 - p) = r · p_s / (1 - p_s).
    """
    import numpy as np

    p = np.asarray(probability, dtype=np.float64)
    return (negative_fraction * p) / (negative_fraction * p + (1.0 - p))
