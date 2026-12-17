"""Подбор гиперпараметров LightGBM на небольшой выборке: перебор конфигураций в одном процессе.

Выборки готовятся один раз — те же, что в шаге train_lgbm (negative sampling train-периода и бакет
валидации), — затем перебираются конфигурации из ``lgbm.sweep``: каждая накладывается на ``lgbm.params``,
модель обучается с early stopping по валидации. Метрика отбора — ROC-AUC на валидации: тест и «новые
данные» в подборе не участвуют, иначе итоговые метрики были бы завышены. Каждая конфигурация попадает
в журнал экспериментов, результаты — в ``results/sweep.json``; найденные значения переносят в конфиг
профиля перед полным прогоном. Подбор делают на выборке (профиль small), а не на полном датасете.

    python -m src.training.sweep --profile small
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import lightgbm as lgb
import numpy as np

from ..config import Config, load_config
from ..features.build import model_features
from ..pipeline import parse_sets
from ..results import record_experiment, save_json
from ..schemas import ROW_ID, TARGET
from ..spark import get_spark, stop_spark
from ..storage import Store
from .evaluate import model_metrics
from .lgbm import CATEGORICAL
from .split import (
    evaluation_bucket_filter,
    read_features,
    recalibrate,
    sample_for_boosting,
    time_split,
    to_pandas,
    train_frame,
    valid_frame,
)

PERIOD = "valid"  # период отбора: тест и «новые данные» в подборе гиперпараметров не участвуют


def _overrides(name: str) -> str:
    return "базовая конфигурация" if not name else ", ".join(f"{key}={value}" for key, value in name.items())


def run_sweep(cfg: Config, store: Store) -> dict:
    """Обучает базовую конфигурацию и каждую из ``lgbm.sweep``; возвращает результаты и лучшую по ROC-AUC."""
    l = cfg.section("lgbm")
    names = model_features(cfg)
    categorical = [c for c in CATEGORICAL if c in names]
    features = read_features(get_spark(cfg), store)
    split = time_split(features, cfg)

    train, sampling = sample_for_boosting(train_frame(features, cfg, split), cfg)
    pdf = to_pandas(train.select(ROW_ID, *names, TARGET), names)
    X, y = pdf[names].to_numpy(dtype=np.float32), pdf[TARGET].to_numpy(dtype=np.int8)
    del pdf
    valid = valid_frame(features, cfg, split)
    bucket = evaluation_bucket_filter(valid.count(), cfg.get("evaluate.max_rows"))
    check = to_pandas((valid.where(bucket) if bucket is not None else valid).select(ROW_ID, *names, TARGET), names)
    X_valid, y_valid = check[names].to_numpy(dtype=np.float32), check[TARGET].to_numpy(dtype=np.int8)
    del check

    rounds = int(l["num_boost_round"])
    stopping = int(l["early_stopping"])
    early_rows = len(y_valid) if l.get("eval_sample_rows") is None else min(int(l["eval_sample_rows"]), len(y_valid))
    dataset = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=categorical)
    early = lgb.Dataset(
        X_valid[:early_rows], label=y_valid[:early_rows], reference=dataset, feature_name=names, categorical_feature=categorical
    )
    # feature_pre_filter=false: набор данных один на все конфигурации, а с фильтрацией признаков LightGBM
    # запрещает уменьшать min_data_in_leaf относительно того, с которым набор был подготовлен
    base = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "num_threads": os.cpu_count() or -1,
        "feature_pre_filter": False,
        **l["params"],
    }

    results: list[dict] = []
    for override in [{}] + [dict(item) for item in (l.get("sweep") or [])]:
        started = time.perf_counter()
        booster = lgb.train(
            {**base, **override},
            dataset,
            num_boost_round=rounds,
            valid_sets=[early],
            valid_names=[PERIOD],
            callbacks=[lgb.early_stopping(stopping, verbose=False)],
        )
        train_sec = time.perf_counter() - started
        iteration = int(booster.best_iteration or rounds)
        score = recalibrate(booster.predict(X_valid, num_iteration=iteration), sampling["negative_fraction"])
        metrics = model_metrics(y_valid, score)
        record_experiment(
            cfg,
            "lgbm",
            metrics,
            {"train_rows": int(len(y)), "train_sec": round(train_sec, 1)},
            {**override, "neg_ratio": sampling["neg_ratio"], "early_stopping": stopping},
            period=PERIOD,
        )
        row = {
            "override": override,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "logloss": metrics["logloss"],
            "best_iteration": iteration,
            "train_sec": round(train_sec, 1),
        }
        results.append(row)
        print(
            f"sweep: {_overrides(override):40s} ROC-AUC {row['roc_auc']:.4f} (PR-AUC {row['pr_auc']:.4f}), "
            f"{iteration} итераций, {row['train_sec']:.1f} с",
            flush=True,
        )

    best = max(results, key=lambda row: row["roc_auc"])
    info = {
        "metric": "roc_auc",
        "period": PERIOD,
        "rows": {"train": int(len(y)), "valid": int(len(y_valid)), "early_stopping": int(early_rows)},
        "base_params": l["params"],
        "results": results,
        "best": {"override": best["override"], "roc_auc": best["roc_auc"]},
    }
    save_json(cfg, "sweep.json", info)
    gain = best["roc_auc"] - results[0]["roc_auc"]
    print(
        f"sweep: лучшая — {_overrides(best['override'])} (ROC-AUC {best['roc_auc']:.4f}, {gain:+.4f} к базовой); "
        "перенесите эти значения в lgbm.params профиля → results/sweep.json",
        flush=True,
    )
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.training.sweep", description="Подбор гиперпараметров LightGBM: перебор lgbm.sweep на выборке (профиль small)."
    )
    parser.add_argument("--profile", "-p", default="small", help="профиль в configs/ или путь к YAML (по умолчанию small)")
    parser.add_argument("--set", "-D", action="append", default=[], metavar="KEY=VALUE", help="переопределить ключ конфига")
    args = parser.parse_args(argv)

    cfg = load_config(args.profile, overrides=parse_sets(args.set), missing_env="raise")
    print(f"Профиль: {cfg.source} | конфигураций: {len(cfg.section('lgbm').get('sweep') or []) + 1} (включая базовую)")
    try:
        run_sweep(cfg, Store(cfg))
    finally:
        stop_spark()
    return 0


if __name__ == "__main__":
    sys.exit(main())
