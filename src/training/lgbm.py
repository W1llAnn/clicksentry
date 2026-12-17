"""Финальная модель: LightGBM — градиентный бустинг над деревьями решений (leaf-wise рост).

Обучение идёт на одном узле на выборке «все позитивы + доля негативов»: градиентному бустингу
не нужны все 185 млн строк, а вот распределённо посчитанные в Spark признаки — нужны.
"""
from __future__ import annotations

import os
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa

from ..config import Config
from ..features.build import model_features
from ..results import save_csv, save_json
from ..schemas import ROW_ID, TARGET
from ..spark import get_spark
from ..storage import Store
from .split import (
    evaluation_bucket_filter,
    holdout_frame,
    period_column,
    read_features,
    recalibrate,
    sample_for_boosting,
    split_stats,
    time_split,
    to_pandas,
    train_frame,
    valid_frame,
)

CATEGORICAL = ["app", "device", "os", "channel"]


def feature_importance_table(booster: lgb.Booster) -> pd.DataFrame:
    importance = pd.DataFrame(
        {
            "feature": booster.feature_name(),
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    )
    total = float(importance["gain"].sum())
    importance["gain_share"] = importance["gain"] / total if total else 0.0
    return importance.sort_values("gain", ascending=False).reset_index(drop=True)


def score_frame(ids, target, score, period=None) -> pd.DataFrame:
    """Предсказания модели: row_id, target, score (и период для теста и «новых данных»)."""
    frame = {ROW_ID: np.asarray(ids), TARGET: np.asarray(target, dtype=np.int32), "score": np.asarray(score, dtype=np.float32)}
    if period is not None:
        frame["period"] = np.asarray(period, dtype=object)
    return pd.DataFrame(frame)


def run_lgbm(cfg: Config, store: Store) -> dict:
    """Шаг train_lgbm: обучает бустинг, пишет модель и предсказания на валидации, тесте и «новых данных»."""
    spark = get_spark(cfg)
    l = cfg.section("lgbm")
    names = model_features(cfg)
    categorical = [c for c in CATEGORICAL if c in names]
    features = read_features(spark, store)
    split = time_split(features, cfg)
    split_info = split_stats(features, split)

    started = time.perf_counter()
    train, sampling = sample_for_boosting(train_frame(features, cfg, split), cfg)
    pdf = to_pandas(train.select(ROW_ID, *names, TARGET), names)
    prep_sec = time.perf_counter() - started
    X = pdf[names].to_numpy(dtype=np.float32)
    y = pdf[TARGET].to_numpy(dtype=np.int8)
    del pdf

    valid = valid_frame(features, cfg, split)
    bucket = evaluation_bucket_filter(valid.count(), cfg.get("evaluate.max_rows"))
    eval_df = valid.where(bucket) if bucket is not None else valid
    eval_pdf = to_pandas(eval_df.select(ROW_ID, *names, TARGET), names, extra=[ROW_ID])
    X_eval = eval_pdf[names].to_numpy(dtype=np.float32)
    y_eval = eval_pdf[TARGET].to_numpy(dtype=np.int8)
    ids_eval = eval_pdf[ROW_ID].to_numpy()
    del eval_pdf

    params = {"objective": "binary", "metric": "auc", "verbosity": -1, "num_threads": os.cpu_count() or -1, **l["params"]}
    dtrain = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=categorical)
    # early stopping смотрит на начало подвыборки валидации — те же строки затем уходят в evaluate
    early_rows = len(y_eval) if l.get("eval_sample_rows") is None else min(int(l["eval_sample_rows"]), len(y_eval))
    dvalid = lgb.Dataset(
        X_eval[:early_rows],
        label=y_eval[:early_rows],
        reference=dtrain,
        feature_name=names,
        categorical_feature=categorical,
    )
    history: dict = {}
    started = time.perf_counter()
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=int(l["num_boost_round"]),
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[
            lgb.early_stopping(int(l["early_stopping"]), verbose=False),
            lgb.log_evaluation(period=100),
            lgb.record_evaluation(history),
        ],
    )
    train_sec = time.perf_counter() - started
    best_iteration = booster.best_iteration or int(l["num_boost_round"])

    started = time.perf_counter()
    score = recalibrate(booster.predict(X_eval, num_iteration=best_iteration), sampling["negative_fraction"])
    predict_sec = time.perf_counter() - started
    eval_rows = int(len(y_eval))
    store.write_parquet(
        pa.Table.from_pandas(score_frame(ids_eval, y_eval, score), preserve_index=False), "models", "lgbm", "eval_scores"
    )
    del X_eval, y_eval, dtrain, dvalid  # эта память нужна для предсказаний на тесте и «новых данных»

    # тест и «новые данные»: те же признаки, но строки, которые модель не видела ни при обучении,
    # ни при отборе числа итераций; подвыборка — по тому же бакету row_id, что и у бейзлайна
    started = time.perf_counter()
    holdout = holdout_frame(features, split)
    hold_bucket = evaluation_bucket_filter(holdout.count(), cfg.get("evaluate.max_rows"))
    hold_df = holdout.withColumn("period", period_column(split))
    if hold_bucket is not None:
        hold_df = hold_df.where(hold_bucket)
    hold_pdf = to_pandas(hold_df.select(ROW_ID, *names, TARGET, "period"), names, extra=[ROW_ID, "period"])
    X_hold = hold_pdf[names].to_numpy(dtype=np.float32)
    hold_score = recalibrate(booster.predict(X_hold, num_iteration=best_iteration), sampling["negative_fraction"])
    hold = score_frame(hold_pdf[ROW_ID].to_numpy(), hold_pdf[TARGET].to_numpy(), hold_score, hold_pdf["period"].to_numpy())
    store.write_parquet(pa.Table.from_pandas(hold, preserve_index=False), "models", "lgbm", "holdout_scores")
    holdout_sec = time.perf_counter() - started

    model_file = store.work_path(cfg, "lgbm_model.txt")
    model_file.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_file))
    store.put_file(model_file, "models", "lgbm", "model.txt")
    store.put_bytes(pickle.dumps(booster), "models", "lgbm", "booster.pkl")

    importance = feature_importance_table(booster)
    save_csv(cfg, "feature_importance.csv", importance)
    store.put_bytes(importance.to_csv(index=False).encode("utf-8"), "models", "lgbm", "feature_importance.csv")
    curve = [float(v) for v in history.get("valid", {}).get("auc", [])]
    save_json(cfg, "lgbm_learning_curve.json", {"metric": "auc", "valid_auc": curve})

    info = {
        "algorithm": "LightGBM (GBDT, leaf-wise)",
        "params": params,
        "train_rows": int(len(y)),
        "train_positives": sampling["train_positives"],
        "train_negatives": sampling["train_negatives"],
        "negative_fraction": sampling["negative_fraction"],
        "neg_ratio": sampling["neg_ratio"],
        "n_features": len(names),
        "categorical_features": categorical,
        "num_boost_round": int(l["num_boost_round"]),
        "best_iteration": int(best_iteration),
        "valid_auc_early_stopping": float(booster.best_score["valid"]["auc"]),
        "eval_rows": eval_rows,
        "eval_sampled": bucket is not None,
        "holdout_rows": int(len(hold)),
        "holdout_sampled": hold_bucket is not None,
        "holdout_sec": round(holdout_sec, 1),
        "split": split_info,
        "data_prep_sec": round(prep_sec, 1),
        "train_sec": round(train_sec, 1),
        "predict_sec": round(predict_sec, 1),
        "top_features": importance.head(10)["feature"].tolist(),
        "model_path": store.rel("models", "lgbm", "model.txt"),
    }
    save_json(cfg, "metrics_lgbm.json", info)
    print(
        f"lgbm: {best_iteration} деревьев, ROC-AUC на early-stopping выборке {info['valid_auc_early_stopping']:.4f}; "
        f"обучение {train_sec:.0f} с на {len(y):,} строках ({sampling['train_positives']:,} позитивов); "
        f"тест и «новые данные»: {len(hold):,} строк за {holdout_sec:.0f} с"
    )
    return info
