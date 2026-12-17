"""Шаг finetune_lgbm: дотюнинг базовой модели на «новых данных» и честная проверка результата.

После обучения базовой модели «пришли» новые клики (остаток последних суток). Схема повторяет
train/valid/test внутри этого периода: базовый бустер дообучается на new_fit, число дополнительных
деревьев отбирается early stopping по new_stop, а качество сравнивается на new_check — эти строки
не видел ни дотюнинг, ни отбор числа итераций. Базовая модель на тех же строках new_check даёт
точку отсчёта: разница показывает, что дал дотюнинг.
"""
from __future__ import annotations

import os
import pickle
import time

import lightgbm as lgb
import numpy as np
import pyarrow as pa
from pyspark.sql import functions as F

from ..config import Config
from ..features.build import model_features
from ..results import record_experiment, save_json
from ..schemas import ROW_ID, TARGET
from ..spark import get_spark
from ..storage import Store
from .evaluate import merge_scores, period_metrics
from .lgbm import CATEGORICAL, score_frame
from .split import (
    evaluation_bucket_filter,
    holdout_frame,
    period_column,
    period_frame,
    read_features,
    recalibrate,
    sample_for_boosting,
    time_split,
    to_pandas,
)

FINETUNED = "lgbm_finetuned"
BASE = "lgbm"
NEW_PERIODS = ("new_fit", "new_stop", "new_check")
CHECK_PERIOD = "new_check"
DELTA_KEYS = ("roc_auc", "pr_auc", "logloss", "brier_score")


def load_booster(store: Store, cfg: Config, *parts: str) -> lgb.Booster:
    """Модель из хранилища: текстовый формат LightGBM одинаково читается с диска и из Object Storage."""
    model_file = store.get_file("models", *parts, dest=store.work_path(cfg, "finetune", *parts))
    return lgb.Booster(model_file=str(model_file))


def run_finetune(cfg: Config, store: Store) -> dict:
    """Шаг finetune_lgbm: дообучает LightGBM на «новых данных» и сравнивает с базовой моделью на new_check."""
    spark = get_spark(cfg)
    f = cfg.section("finetune")
    l = cfg.section("lgbm")
    names = model_features(cfg)
    categorical = [c for c in CATEGORICAL if c in names]
    features = read_features(spark, store)
    split = time_split(features, cfg)
    max_rows = cfg.get("evaluate.max_rows")

    # строки и установки по периодам последних суток — один проход по их партиции
    last_day = holdout_frame(features, split).select(period_column(split).alias("period"), TARGET)
    rows = last_day.groupBy("period").agg(F.count(F.lit(1)).alias("rows"), F.sum(TARGET).alias("positives")).collect()
    counts = {row["period"]: {"rows": int(row["rows"]), "positives": int(row["positives"] or 0)} for row in rows}
    sizes = {period: counts.get(period, {"rows": 0, "positives": 0}) for period in NEW_PERIODS}
    unusable = [period for period, size in sizes.items() if size["rows"] == 0 or size["positives"] == 0]
    if unusable:
        reason = "; ".join(f"{period}: {sizes[period]['rows']} строк, {sizes[period]['positives']} установок" for period in unusable)
        print(f"finetune_lgbm: пропуск — в «новых данных» не хватает установок ({reason})")
        return {"skipped": f"в «новых данных» не хватает установок ({reason})", "periods": sizes}

    started = time.perf_counter()
    fit, sampling = sample_for_boosting(period_frame(features, split, "new_fit"), cfg)
    fit_pdf = to_pandas(fit.select(ROW_ID, *names, TARGET), names)
    X_fit = fit_pdf[names].to_numpy(dtype=np.float32)
    y_fit = fit_pdf[TARGET].to_numpy(dtype=np.int8)
    stop = period_frame(features, split, "new_stop")
    stop_bucket = evaluation_bucket_filter(sizes["new_stop"]["rows"], max_rows)
    stop = stop.where(stop_bucket) if stop_bucket is not None else stop
    stop_pdf = to_pandas(stop.select(ROW_ID, *names, TARGET), names)
    del fit_pdf
    prep_sec = time.perf_counter() - started

    base = load_booster(store, cfg, "lgbm", "model.txt")
    params = {"objective": "binary", "metric": "auc", "verbosity": -1, "num_threads": os.cpu_count() or -1, **l["params"], **(f.get("params") or {})}
    dfit = lgb.Dataset(X_fit, label=y_fit, feature_name=names, categorical_feature=categorical)
    dstop = lgb.Dataset(
        stop_pdf[names].to_numpy(dtype=np.float32),
        label=stop_pdf[TARGET].to_numpy(dtype=np.int8),
        reference=dfit,
        feature_name=names,
        categorical_feature=categorical,
    )
    history: dict = {}
    started = time.perf_counter()
    booster = lgb.train(
        params,
        dfit,
        num_boost_round=int(f["num_boost_round"]),
        init_model=base,  # продолжаем обучение базового бустера, а не начинаем с нуля
        valid_sets=[dstop],
        valid_names=["new_stop"],
        callbacks=[
            lgb.early_stopping(int(f["early_stopping"]), verbose=False),
            lgb.log_evaluation(period=20),
            lgb.record_evaluation(history),
        ],
    )
    train_sec = time.perf_counter() - started
    del dfit, dstop, X_fit
    # best_iteration — общее число деревьев: базовые плюс добавленные
    best_iteration = int(booster.best_iteration or booster.current_iteration())
    added_trees = max(0, best_iteration - base.num_trees())

    # new_check — те же строки, что базовая модель предсказала в шаге train_lgbm: тот же бакет row_id
    check = period_frame(features, split, CHECK_PERIOD)
    check_bucket = evaluation_bucket_filter(sum(size["rows"] for size in counts.values()), max_rows)
    check = check.where(check_bucket) if check_bucket is not None else check
    check_pdf = to_pandas(check.select(ROW_ID, *names, TARGET), names, extra=[ROW_ID])
    started = time.perf_counter()
    score = recalibrate(
        booster.predict(check_pdf[names].to_numpy(dtype=np.float32), num_iteration=best_iteration), sampling["negative_fraction"]
    )
    predict_sec = time.perf_counter() - started
    fine_scores = score_frame(check_pdf[ROW_ID].to_numpy(), check_pdf[TARGET].to_numpy(), score, np.full(len(score), CHECK_PERIOD))
    del check_pdf

    base_scores = store.read_parquet("models", "lgbm", "holdout_scores", partitioning=None).to_pandas()
    base_scores = base_scores[base_scores["period"] == CHECK_PERIOD].drop(columns="period").rename(columns={"score": BASE})
    merged = merge_scores({BASE: base_scores, FINETUNED: fine_scores.rename(columns={"score": FINETUNED})})
    check_metrics = period_metrics(merged, None, [float(v) for v in cfg.get("evaluate.cut_shares", [])])
    base_metrics, fine_metrics = check_metrics["models"][BASE], check_metrics["models"][FINETUNED]
    if not (base_metrics and fine_metrics):
        raise RuntimeError(
            f"В {CHECK_PERIOD} нет строк обоих классов ({check_metrics['rows']} строк, "
            f"{check_metrics['positives']} установок) — сравнение моделей невозможно"
        )
    delta = {key: round(fine_metrics[key] - base_metrics[key], 6) for key in DELTA_KEYS}
    # прирост меньше порога — в пределах шума выборки: замена модели на дотюненную не оправдана
    min_gain = float(f.get("min_auc_gain", 0.0))
    decision = FINETUNED if delta["roc_auc"] > 0 and delta["roc_auc"] >= min_gain else BASE

    model_file = store.work_path(cfg, "lgbm_finetuned_model.txt")
    model_file.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_file))
    store.put_file(model_file, "models", "lgbm", "finetuned", "model.txt")
    store.put_bytes(pickle.dumps(booster), "models", "lgbm", "finetuned", "booster.pkl")
    store.write_parquet(pa.Table.from_pandas(fine_scores, preserve_index=False), "models", "lgbm", "finetuned", "holdout_scores")

    info = {
        "periods": {name: {**split.describe()[name], **sizes[name]} for name in NEW_PERIODS},
        "base_trees": int(base.num_trees()),
        "added_trees": added_trees,
        "best_iteration": best_iteration,
        "early_stopping_auc": float(booster.best_score["new_stop"]["auc"]),
        "params": params,
        "fit_rows": int(len(y_fit)),
        "fit_positives": sampling["train_positives"],
        "negative_fraction": sampling["negative_fraction"],
        "stop_rows": int(len(stop_pdf)),
        "data_prep_sec": round(prep_sec, 1),
        "train_sec": round(train_sec, 1),
        "predict_sec": round(predict_sec, 1),
        "new_check": check_metrics,
        "delta": delta,
        "min_auc_gain": min_gain,
        "decision": decision,
        "model_path": store.rel("models", "lgbm", "finetuned", "model.txt"),
    }
    save_json(cfg, "finetune.json", info)
    record_experiment(
        cfg,
        FINETUNED,
        fine_metrics,
        {"train_rows": int(len(y_fit)), "train_sec": train_sec},
        {**params, "added_trees": added_trees},
        period=CHECK_PERIOD,
    )
    print(
        f"finetune_lgbm: +{added_trees} деревьев к базовым {base.num_trees()} за {train_sec:.0f} с; "
        f"{CHECK_PERIOD} ({check_metrics['rows']:,} строк): ROC-AUC {BASE} {base_metrics['roc_auc']:.4f} → "
        f"{FINETUNED} {fine_metrics['roc_auc']:.4f} (Δ {delta['roc_auc']:+.4f}); решение: {decision}"
    )
    return info
