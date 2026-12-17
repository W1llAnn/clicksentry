"""Бейзлайн на Spark MLlib: FeatureHasher + LogisticRegression, обучение распределено на весь объём.

Пайплайн Spark ML (transformations + estimator) сохраняется целиком и применяется к валидации
той же командой transform — ручного воспроизведения предобработки для инференса не требуется.
"""
from __future__ import annotations

import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import FeatureHasher, SQLTransformer, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

from ..config import Config
from ..etl.clean import cache_level
from ..features.build import model_features
from ..results import save_json
from ..schemas import ID_COLUMNS, ROW_ID, TARGET
from ..spark import get_spark
from ..storage import Store
from .split import (
    evaluation_bucket_filter,
    holdout_frame,
    period_column,
    read_features,
    time_split,
    train_frame,
    valid_frame,
)

NO_NEIGHBOUR_SECONDS = 2_592_000.0  # вместо null в дельтах: 30 суток, больше любого интервала в 4-дневном датасете
LOG1P_PREFIXES = ("n_", "nuniq_", "delta_")  # счётчики и интервалы с тяжёлым хвостом — логарифмируем
LOG_SUFFIX = "__log"
PIPELINE_STAGES = ["FeatureHasher", "SQLTransformer", "VectorAssembler", "StandardScaler", "VectorAssembler", "LogisticRegression"]


def prepare_for_mllib(df: DataFrame, numeric: list[str], extra: list[str] = ()) -> DataFrame:
    """Категориальные id → строки (hashing по значению), числовые → double без пропусков; extra проходит как есть."""
    return df.select(
        F.col(ROW_ID),
        *[F.col(c).cast("string").alias(c) for c in ID_COLUMNS],
        *[
            F.coalesce(F.col(c).cast("double"), F.lit(NO_NEIGHBOUR_SECONDS if c.startswith("delta_") else 0.0)).alias(c)
            for c in numeric
        ],
        F.col(TARGET),
        *[F.col(c) for c in extra],
    )


def _log_columns(numeric: list[str]) -> list[str]:
    return [c for c in numeric if c.startswith(LOG1P_PREFIXES)]


def build_pipeline(numeric: list[str], cfg: Config) -> Pipeline:
    b = cfg.section("baseline")
    log_columns = _log_columns(numeric)
    scaled_columns = [f"{c}{LOG_SUFFIX}" for c in log_columns] + [c for c in numeric if c not in log_columns]
    # SQLTransformer применяет запрос к входному DataFrame под именем __THIS__
    log_statement = (
        "SELECT *, " + ", ".join(f"log1p({c}) AS {c}{LOG_SUFFIX}" for c in log_columns) + " FROM __THIS__"
        if log_columns
        else "SELECT * FROM __THIS__"
    )
    return Pipeline(
        stages=[
            # ip/app/device/os/channel — категориальные с миллионами значений: one-hot не подходит,
            # hashing trick кладёт каждое значение в один из 2^18 бакетов
            FeatureHasher(inputCols=ID_COLUMNS, outputCol="ids", numFeatures=int(b["hash_features"])),
            SQLTransformer(statement=log_statement),
            # масштабируем только числовой блок: у one-hot-признаков крошечный std, и после
            # деления на него редкие id получили бы огромный вес
            VectorAssembler(inputCols=scaled_columns, outputCol="numeric"),
            StandardScaler(inputCol="numeric", outputCol="numeric_scaled", withStd=True, withMean=False),
            VectorAssembler(inputCols=["ids", "numeric_scaled"], outputCol="features"),
            LogisticRegression(
                featuresCol="features",
                labelCol=TARGET,
                maxIter=int(b["max_iter"]),
                regParam=float(b["reg_param"]),
                elasticNetParam=0.0,
            ),
        ]
    )


def run_baseline(cfg: Config, store: Store) -> dict:
    """Шаг train_baseline: обучает LogReg на train-периоде, считает ROC-AUC/PR-AUC на всей валидации."""
    spark = get_spark(cfg)
    b = cfg.section("baseline")
    seed = int(cfg.get("project.seed", 42))
    names = model_features(cfg)
    numeric = [n for n in names if n not in ID_COLUMNS]
    features = read_features(spark, store)
    split = time_split(features, cfg)
    columns = [ROW_ID, *ID_COLUMNS, *numeric, TARGET]

    train = prepare_for_mllib(train_frame(features, cfg, split).select(*columns), numeric)
    fraction = float(b["sample_fraction"])
    if fraction < 1:
        train = train.sample(fraction, seed)
    use_cache = bool(b.get("cache", False))
    if use_cache:
        train = train.persist(cache_level(str(cfg.get("etl.cache_level", "MEMORY_AND_DISK"))))
    train_rows = train.count()

    started = time.perf_counter()
    model = build_pipeline(numeric, cfg).fit(train)
    train_sec = time.perf_counter() - started
    if use_cache:
        train.unpersist()

    valid = prepare_for_mllib(valid_frame(features, cfg, split).select(*columns), numeric)
    started = time.perf_counter()
    scores = (
        model.transform(valid)
        .select(
            F.col(ROW_ID),
            F.col(TARGET).cast("int").alias(TARGET),
            vector_to_array(F.col("probability")).getItem(1).cast("double").alias("score"),
        )
        .persist(cache_level(str(cfg.get("etl.cache_level", "MEMORY_AND_DISK"))))
    )
    valid_rows = scores.count()
    transform_sec = time.perf_counter() - started

    auc_roc = _evaluate(scores, "areaUnderROC")
    auc_pr = _evaluate(scores, "areaUnderPR")

    bucket = evaluation_bucket_filter(valid_rows, cfg.get("evaluate.max_rows"))
    sample = scores.where(bucket) if bucket is not None else scores
    eval_path = store.spark_path("models", "baseline", "eval_scores")
    sample.write.mode("overwrite").parquet(eval_path)
    eval_rows = sample.count()
    scores.unpersist()

    # тест и «новые данные»: та же модель на строках, которые она не видела при обучении
    # (click_date — партиционная колонка, hour уже есть среди признаков: по ним считается период)
    started = time.perf_counter()
    holdout = prepare_for_mllib(holdout_frame(features, split).select(*columns, "click_date"), numeric, extra=["click_date"])
    hold_scores = (
        model.transform(holdout)
        .select(
            F.col(ROW_ID),
            F.col(TARGET).cast("int").alias(TARGET),
            vector_to_array(F.col("probability")).getItem(1).cast("double").alias("score"),
            "click_date",
            "hour",
        )
        .withColumn("period", period_column(split))
        .persist(cache_level(str(cfg.get("etl.cache_level", "MEMORY_AND_DISK"))))
    )
    holdout_rows = hold_scores.count()
    hold_bucket = evaluation_bucket_filter(holdout_rows, cfg.get("evaluate.max_rows"))
    hold_sample = hold_scores.where(hold_bucket) if hold_bucket is not None else hold_scores
    hold_sample.select(ROW_ID, TARGET, "score", "period").write.mode("overwrite").parquet(
        store.spark_path("models", "baseline", "holdout_scores")
    )
    hold_scores.unpersist()
    holdout_sec = time.perf_counter() - started

    model.write().overwrite().save(store.spark_path("models", "baseline", "spark_pipeline"))
    lr = model.stages[-1]
    info = {
        "algorithm": "LogisticRegression (Spark MLlib, L-BFGS)",
        "pipeline_stages": PIPELINE_STAGES,
        "train_rows": train_rows,
        "train_sample_fraction": fraction,
        "valid_rows": valid_rows,
        "eval_rows": eval_rows,
        "holdout_rows": holdout_rows,
        "holdout_sampled": hold_bucket is not None,
        "n_features": len(names),
        "hash_features": int(b["hash_features"]),
        "max_iter": int(b["max_iter"]),
        "reg_param": float(b["reg_param"]),
        "coefficients_total": lr.coefficients.size,
        "coefficients_nonzero": lr.coefficients.numNonzeros(),
        "auc_roc": round(auc_roc, 6),
        "auc_pr": round(auc_pr, 6),
        "train_sec": round(train_sec, 1),
        "transform_sec": round(transform_sec, 1),
        "holdout_sec": round(holdout_sec, 1),
        "model_path": store.rel("models", "baseline", "spark_pipeline"),
    }
    save_json(cfg, "metrics_baseline.json", info)
    print(
        f"baseline: ROC-AUC {auc_roc:.4f}, PR-AUC {auc_pr:.4f} на {valid_rows:,} строках валидации; "
        f"обучение {train_sec:.0f} с на {train_rows:,} строках; тест и «новые данные»: {holdout_rows:,} строк за {holdout_sec:.0f} с"
    )
    return info


def _evaluate(scores: DataFrame, metric: str) -> float:
    evaluator = BinaryClassificationEvaluator(labelCol=TARGET, rawPredictionCol="score", metricName=metric)
    return float(evaluator.evaluate(scores))
