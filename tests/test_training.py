"""Обучение и оценка: разбиение по времени, negative sampling, калибровка, бейзлайн, LightGBM, метрики."""
from __future__ import annotations

from datetime import date, datetime

import json

import numpy as np
import pandas as pd
import pytest
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.etl.io import write_partitioned_parquet
from src.features.build import build_feature_dataset, model_features
from src.results import load_experiments, load_json, results_dir
from src.schemas import ID_COLUMNS, ROW_ID, TARGET
from src.storage import Store
from src.synthetic import generate_clicks
from src.training.baseline import NO_NEIGHBOUR_SECONDS, build_pipeline, prepare_for_mllib
from src.training.evaluate import (
    calibration_table,
    classification_metrics,
    confusion_at,
    curve_points,
    cut_table,
    experiment_params,
    fraud_cut_confusion,
    lift_curve,
    merge_scores,
    model_metrics,
    period_metrics,
    psi,
)
from src.training.finetune import FINETUNED, run_finetune
from src.training.lgbm import run_lgbm
from src.training.split import (
    HEADLINE_PERIOD,
    HOLDOUT_PERIODS,
    PERIODS,
    evaluation_bucket_filter,
    holdout_frame,
    period_column,
    period_frame,
    recalibrate,
    sample_for_boosting,
    split_stats,
    time_split,
    train_frame,
    valid_frame,
)
from tests.conftest import clicks_from_rows, make_cfg, make_clicks


@pytest.fixture
def features(spark, cfg):
    """Датасет признаков на 6 000 синтетических кликов (закэширован — нужен нескольким тестам)."""
    frame = build_feature_dataset(make_clicks(spark, generate_clicks(6_000, seed=5, duplicate_share=0)), cfg)
    frame.cache()
    frame.count()
    return frame


def _numeric(cfg) -> list[str]:
    return [n for n in model_features(cfg) if n not in ID_COLUMNS]


def test_time_split_is_ordered_and_covers_every_row(spark, cfg, features):
    split = time_split(features, cfg)
    assert (split.valid_start, split.last_day) == (date(2017, 11, 8), date(2017, 11, 9))
    assert (split.first_hour, split.new_fit_hour, split.new_stop_hour, split.new_check_hour) == (0, 6, 8, 9), (
        "тест — часы 00–05, дотюнинг — 06–07, early stopping — 08, проверка — 09–15"
    )
    counts = {period: period_frame(features, split, period).count() for period in PERIODS}
    total = features.count()
    assert sum(counts.values()) == total, "периоды не пересекаются и покрывают все строки"
    assert train_frame(features, cfg, split).agg(F.max("click_date")).first()[0] < split.valid_start, "обучение — только прошлое"
    assert valid_frame(features, cfg, split).agg(F.min("click_date")).first()[0] == date(2017, 11, 8)
    assert holdout_frame(features, split).count() == sum(counts[p] for p in HOLDOUT_PERIODS)
    # синтетические клики равномерны по времени: 6 ноября 14:32 — 9 ноября 16:00, последние сутки неполные
    assert 0.40 < counts["train"] / total < 0.50 and 0.28 < counts["valid"] / total < 0.37
    assert 0.06 < counts["test"] / total < 0.10, "тест — 6 часов из 73,5"

    bounds = split.bounds()
    assert bounds["test"][1] == bounds["new_fit"][0] == datetime(2017, 11, 9, 6)
    assert bounds["new_check"] == (datetime(2017, 11, 9, 9), datetime(2017, 11, 9, 16)), "конец — за последним часом данных"
    stats = split_stats(features, split)
    assert {period: stats[period]["rows"] for period in PERIODS} == counts
    assert stats["train"]["end"] == "2017-11-08 00:00" and stats["new_check"]["role"] == "новые данные: проверка"
    labelled = holdout_frame(features, split).groupBy(period_column(split).alias("period")).count().collect()
    assert {row["period"]: row["count"] for row in labelled} == {p: counts[p] for p in HOLDOUT_PERIODS}


def test_time_split_refuses_impossible_layouts(spark, cfg, features):
    from src.config import Config

    greedy = Config({**cfg.as_dict(), "split": {**cfg.section("split"), "new_fit_hours": 20}}, cfg.source)
    with pytest.raises(ValueError, match="не помещаются"):
        time_split(features, greedy)
    with pytest.raises(ValueError, match="не меньше 3 суток"):
        time_split(features.where("click_date <= '2017-11-07'"), cfg)


def test_evaluation_bucket_filter_is_bounded_and_deterministic(spark):
    ids = spark.range(20_000).withColumn("row_id", (F.col("id") * 7919 + 104729) % 1000003)
    condition = evaluation_bucket_filter(20_000, 2_000)
    first = [r["id"] for r in ids.where(condition).orderBy("id").collect()]
    assert 1_400 < len(first) < 2_600, "подвыборка ≈ 10 % строк"
    assert first == [r["id"] for r in ids.where(condition).orderBy("id").collect()]
    assert evaluation_bucket_filter(1_000, 5_000) is None, "если строк меньше лимита — берём всё"
    assert evaluation_bucket_filter(1_000, None) is None


def test_negative_sampling_keeps_every_positive(spark, cfg):
    rows = [
        dict(ip=i, app=1, device=1, os=1, channel=1, click_time=f"2017-11-07 04:{i // 60:02d}:{i % 60:02d}", is_attributed=int(i < 10))
        for i in range(1000)
    ]
    sampled, info = sample_for_boosting(clicks_from_rows(spark, rows), cfg)  # neg_ratio = 20
    assert info["negative_fraction"] == pytest.approx(200 / 990)
    assert sampled.where(f"{TARGET} = 1").count() == 10
    negatives = sampled.where(f"{TARGET} = 0").count()
    assert 140 <= negatives <= 260, "ожидается около 200 негативов"


def test_recalibrate_restores_original_prior():
    sampled = np.array([0.5, 0.1, 0.9])
    restored = recalibrate(sampled, negative_fraction=0.1)
    odds = lambda p: p / (1 - p)  # noqa: E731
    assert np.allclose(odds(restored), 0.1 * odds(sampled))
    assert np.all(restored < sampled), "после negative sampling модель завышает вероятность — её нужно понизить"


def test_prepare_for_mllib_has_no_nulls(spark, cfg, features):
    numeric = _numeric(cfg)
    prepared = prepare_for_mllib(features.select(ROW_ID, *ID_COLUMNS, *numeric, TARGET), numeric).limit(5000).toPandas()
    assert all(isinstance(v, str) for v in prepared["ip"].head(3)), "id уходят в hashing как категории"
    assert not prepared[numeric].isna().any().any()
    deltas = [c for c in numeric if c.startswith("delta_")]
    assert (prepared[deltas] <= NO_NEIGHBOUR_SECONDS).all().all()
    assert prepared[deltas].ge(0).all().all()


def test_baseline_pipeline_trains_saves_and_predicts(spark, cfg, tmp_path, features):
    numeric = _numeric(cfg)
    columns = [ROW_ID, *ID_COLUMNS, *numeric, TARGET]
    train = prepare_for_mllib(train_frame(features, cfg).select(*columns), numeric)
    model = build_pipeline(numeric, cfg).fit(train)
    out = model.transform(prepare_for_mllib(valid_frame(features, cfg).select(*columns), numeric))
    probabilities = (
        out.select(vector_to_array("probability").getItem(1).alias("p")).toPandas()["p"]
    )
    assert probabilities.between(0, 1).all() and probabilities.nunique() > 1

    path = tmp_path / "spark_pipeline"
    model.write().overwrite().save(str(path))
    reloaded = PipelineModel.load(str(path))
    assert reloaded.stages[-1].coefficients.size == model.stages[-1].coefficients.size
    assert [type(s).__name__ for s in reloaded.stages] == [
        "FeatureHasher",
        "SQLTransformer",
        "VectorAssembler",
        "StandardScalerModel",
        "VectorAssembler",
        "LogisticRegressionModel",
    ]


def test_lgbm_step_writes_model_scores_and_importance(spark, cfg, store):
    clicks = make_clicks(spark, generate_clicks(8_000, seed=9, duplicate_share=0))
    write_partitioned_parquet(build_feature_dataset(clicks, cfg), store.spark_path("features"), "zstd", 4)

    info = run_lgbm(cfg, store)
    assert info["train_positives"] > 0 and info["n_features"] == len(model_features(cfg))
    assert 0 < info["best_iteration"] <= cfg.get("lgbm.num_boost_round")
    assert info["categorical_features"] == ["app", "device", "os", "channel"]
    assert store.exists("models", "lgbm", "model.txt") and store.exists("models", "lgbm", "booster.pkl")

    scores = store.read_parquet("models", "lgbm", "eval_scores", partitioning=None).to_pandas()
    assert list(scores.columns) == ["row_id", "is_attributed", "score"]
    assert len(scores) <= cfg.get("evaluate.max_rows") and scores["is_attributed"].sum() > 0
    assert scores["score"].between(0, 1).all() and scores["row_id"].is_unique

    holdout = store.read_parquet("models", "lgbm", "holdout_scores", partitioning=None).to_pandas()
    assert list(holdout.columns) == ["row_id", "is_attributed", "score", "period"]
    assert set(holdout["period"]) == set(HOLDOUT_PERIODS) and holdout["row_id"].is_unique
    assert not set(holdout["row_id"]) & set(scores["row_id"]), "валидация и отложенные периоды не пересекаются"
    assert set(info["split"]) == set(PERIODS) and info["split"]["test"]["positives"] > 0

    importance = pd.read_csv(results_dir(cfg) / "feature_importance.csv")
    assert sorted(importance["feature"]) == sorted(model_features(cfg))
    assert importance["gain_share"].sum() == pytest.approx(1.0)
    assert importance["gain"].is_monotonic_decreasing
    curve = load_json(cfg, "lgbm_learning_curve.json")["valid_auc"]
    assert len(curve) >= info["best_iteration"] and max(curve) == pytest.approx(info["valid_auc_early_stopping"])


def test_confusion_and_classification_metrics():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.8, 0.9, 0.05])
    matrix = confusion_at(y, s, 0.5)
    assert (matrix["tp"], matrix["fp"], matrix["fn"], matrix["tn"]) == (2, 0, 1, 5)
    assert matrix["precision"] == 1.0 and matrix["recall"] == pytest.approx(2 / 3)
    metrics = classification_metrics(y, s)
    assert 0.5 < metrics["pr_auc"] < 1.0 and metrics["logloss"] > 0 and 0 < metrics["best_f1"]["f1"] <= 1.0
    assert metrics["positive_rate"] == pytest.approx(3 / 8)


def test_fraud_cut_confusion_matches_business_rule():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.8, 0.9, 0.05])
    cut = fraud_cut_confusion(y, s, cut_share=0.5)  # 4 худших скора — все без установки
    assert (cut["cut_rows"], cut["removed_clean"], cut["lost_downloads"], cut["kept_downloads"]) == (4, 4, 0, 3)
    assert cut["kept_useless"] == 1 and cut["downloads_lost_share"] == 0.0 and cut["removed_precision"] == 1.0
    cut = fraud_cut_confusion(y, s, cut_share=0.625)  # 5 худших — вместе с одной установкой
    assert cut["lost_downloads"] == 1 and cut["downloads_lost_share"] == pytest.approx(1 / 3)
    assert cut["lost_downloads"] + cut["kept_downloads"] == 3, "все установки учтены ровно один раз"


def test_experiment_params_keep_what_changes_between_runs(cfg):
    baseline = {"train_sample_fraction": 0.1, "reg_param": 0.01, "max_iter": 10, "hash_features": 262144, "train_sec": 5.0}
    assert experiment_params(cfg, "baseline", baseline) == {
        "train_sample_fraction": 0.1,
        "reg_param": 0.01,
        "max_iter": 10,
        "hash_features": 262144,
    }
    lgbm = experiment_params(cfg, "lgbm", {"params": {"num_leaves": 63}, "neg_ratio": 20.0, "num_boost_round": 1000, "train_sec": 5.0})
    assert lgbm == {"num_leaves": 63, "neg_ratio": 20.0, "num_boost_round": 1000, "early_stopping": cfg.get("lgbm.early_stopping")}


def test_finetune_continues_base_model_and_checks_on_unseen_rows(spark, cfg, store):
    from src.features.build import model_features
    from src.results import load_experiments
    from src.training.finetune import load_booster
    from src.training.split import to_pandas

    names = model_features(cfg)
    clicks = make_clicks(spark, generate_clicks(60_000, seed=11, duplicate_share=0))
    dataset = build_feature_dataset(clicks, cfg)
    write_partitioned_parquet(dataset, store.spark_path("features"), "zstd", 4)
    base = run_lgbm(cfg, store)

    info = run_finetune(cfg, store)

    assert "skipped" not in info, info.get("skipped")
    assert 0 <= info["added_trees"] <= cfg.get("finetune.num_boost_round")
    assert info["base_trees"] == base["best_iteration"], "дотюнинг продолжает базовый бустер, а не начинает с нуля"
    gain = cfg.get("finetune.min_auc_gain")
    assert info["min_auc_gain"] == gain, "порог прироста записан в результат"
    assert info["decision"] == (FINETUNED if 0 < info["delta"]["roc_auc"] >= gain else "lgbm"), "решение — по правилу из конфига"
    check = info["new_check"]
    assert info["delta"]["roc_auc"] == pytest.approx(check["models"][FINETUNED]["roc_auc"] - check["models"]["lgbm"]["roc_auc"], abs=1e-6)

    tuned_scores = store.read_parquet("models", "lgbm", "finetuned", "holdout_scores", partitioning=None).to_pandas()
    base_scores = store.read_parquet("models", "lgbm", "holdout_scores", partitioning=None).to_pandas()
    base_scores = base_scores[base_scores["period"] == "new_check"]
    assert set(tuned_scores["period"]) == {"new_check"} and tuned_scores["score"].between(0, 1).all()
    assert sorted(tuned_scores["row_id"]) == sorted(base_scores["row_id"]), "обе модели проверены на одних и тех же строках"

    # базовые деревья перенесены в дотюненную модель как есть: первые base_trees деревьев предсказывают как базовая модель
    split = time_split(dataset, cfg)
    sample = to_pandas(period_frame(dataset, split, "new_check").select(ROW_ID, *names, TARGET), names)
    matrix = sample[names].to_numpy(np.float32)
    untouched = load_booster(store, cfg, "lgbm", "finetuned", "model.txt").predict(matrix, num_iteration=info["base_trees"])
    assert np.allclose(load_booster(store, cfg, "lgbm", "model.txt").predict(matrix), untouched, atol=1e-6)
    journal = [row for row in load_experiments(cfg) if row["model"] == FINETUNED]
    assert len(journal) == 1 and journal[0]["period"] == "new_check"


def test_finetune_skips_when_new_data_has_no_installs(spark, cfg, store):
    frame = generate_clicks(8_000, seed=3, duplicate_share=0)
    checked = pd.to_datetime(frame["click_time"])
    late = (checked.dt.day == 9) & (checked.dt.hour >= 9)  # период проверки остаётся без установок
    frame.loc[late, ["is_attributed"]] = 0
    frame.loc[late, ["attributed_time"]] = None
    clicks = make_clicks(spark, frame)
    write_partitioned_parquet(build_feature_dataset(clicks, cfg), store.spark_path("features"), "zstd", 4)
    run_lgbm(cfg, store)
    info = run_finetune(cfg, store)
    assert "skipped" in info and "new_check" in info["skipped"] and info["periods"]["new_check"]["positives"] == 0
    assert not store.exists("models", "lgbm", "finetuned", "model.txt")


def test_sweep_trains_each_config_and_logs_it_to_journal(cfg, store, features):
    from src.config import Config
    from src.training.sweep import run_sweep

    lgbm = {**cfg.section("lgbm"), "num_boost_round": 15, "sweep": [{"num_leaves": 7}, {"min_data_in_leaf": 5}]}
    write_partitioned_parquet(features, store.spark_path("features"), "zstd", 4)
    info = run_sweep(Config({**cfg.as_dict(), "lgbm": lgbm}, cfg.source), store)

    assert [row["override"] for row in info["results"]] == [{}, {"num_leaves": 7}, {"min_data_in_leaf": 5}], "базовая + сетка"
    assert all(0.5 < row["roc_auc"] < 1.0 and 0 < row["best_iteration"] <= 15 for row in info["results"])
    assert info["best"]["roc_auc"] == max(row["roc_auc"] for row in info["results"]), "отбор — по ROC-AUC валидации"
    journal = [row for row in load_experiments(cfg) if row["model"] == "lgbm" and row["period"] == "valid"]
    assert len(journal) == 3, "каждая конфигурация — строка журнала"
    assert json.loads(journal[-1]["params"])["min_data_in_leaf"] == 5 and json.loads(journal[0]["params"]) == {
        "early_stopping": cfg.get("lgbm.early_stopping"),
        "neg_ratio": cfg.get("lgbm.neg_ratio"),
    }, "журнал — от старых к новым; у базовой конфигурации только общие параметры"
    assert load_json(cfg, "sweep.json")["best"] == info["best"] and not store.exists("models", "lgbm", "model.txt"), (
        "подбор не подменяет модель шага train_lgbm"
    )


def test_psi_measures_shift_of_score_distribution():
    rng = np.random.default_rng(0)
    base = rng.beta(1, 50, 20_000)
    assert psi(base, base) == pytest.approx(0.0, abs=1e-9)
    slightly, doubled, quadrupled = (psi(base, base * factor) for factor in (1.1, 2, 4))
    assert 0 < slightly < doubled < quadrupled, "чем сильнее сдвиг скора, тем больше PSI"
    assert quadrupled > 0.25, "вчетверо больший скор — значительный сдвиг"


def test_merge_scores_requires_identical_rows_and_labels():
    def frame(model, ids, labels, scores, period=None):
        data = {"row_id": ids, "is_attributed": labels, model: scores}
        return pd.DataFrame(data if period is None else {**data, "period": period})

    merged = merge_scores(
        {
            "a": frame("a", [1, 2, 3], [0, 1, 0], [0.1, 0.6, 0.2], ["test", "new_check", "test"]),
            "b": frame("b", [3, 1, 2], [0, 0, 1], [0.3, 0.2, 0.7], ["test", "test", "new_check"]),
        }
    ).set_index("row_id")
    assert set(merged.columns) == {"a", "b", "is_attributed", "period"}
    assert merged.loc[2].tolist() == [0.6, 0.7, 1, "new_check"], "строки склеены по row_id независимо от порядка файлов"
    with pytest.raises(RuntimeError, match="разных строках"):
        merge_scores({"a": frame("a", [1, 2], [0, 1], [0.1, 0.6]), "b": frame("b", [1, 3], [0, 1], [0.3, 0.7])})
    with pytest.raises(RuntimeError, match="расходятся метки"):
        merge_scores({"a": frame("a", [1, 2], [0, 1], [0.1, 0.6]), "b": frame("b", [1, 2], [0, 0], [0.3, 0.7])})
    with pytest.raises(RuntimeError, match="расходятся периоды"):
        merge_scores(
            {
                "a": frame("a", [1, 2], [0, 1], [0.1, 0.6], ["test", "test"]),
                "b": frame("b", [1, 2], [0, 1], [0.3, 0.7], ["test", "new_check"]),
            }
        )


def test_period_metrics_reports_every_period_and_psi_against_test():
    rng = np.random.default_rng(1)
    y = (rng.random(4_000) < 0.05).astype(np.int8)
    score = np.clip(0.02 + 0.5 * y + rng.normal(0, 0.05, 4_000), 0, 1)
    frame = pd.DataFrame({"is_attributed": y, "lgbm": score, "baseline": score / 2})
    reference = {"lgbm": score, "baseline": score / 2}
    same = period_metrics(frame, reference, [0.2])
    assert same["psi_vs_test"]["lgbm"] == pytest.approx(0.0, abs=1e-9) and same["rows"] == 4_000
    lifted = 1 - (1 - score) ** 3  # монотонно сдвигает скор вверх, оставляя его вероятностью
    shifted = period_metrics(pd.DataFrame({"is_attributed": y, "lgbm": lifted, "baseline": score / 2}), reference, [0.2])
    assert shifted["psi_vs_test"]["lgbm"] > 0.10 and shifted["psi_vs_test"]["baseline"] == pytest.approx(0.0, abs=1e-9)
    assert shifted["models"]["lgbm"]["roc_auc"] == pytest.approx(same["models"]["lgbm"]["roc_auc"]), "PSI замечает сдвиг, ранжирование не меняется"
    empty = period_metrics(pd.DataFrame({"is_attributed": np.zeros(10, np.int8), "lgbm": np.zeros(10)}), reference, [0.2])
    assert empty["models"]["lgbm"] is None and empty["business_cut"] == {}, "без установок метрики не определены"


def test_cut_table_counts_lost_downloads():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.8, 0.9, 0.05])
    table = {row["cut_share"]: row for row in cut_table(y, s, [0.5, 0.625, 1.0])}
    assert table[0.5]["cut_rows"] == 4 and table[0.5]["downloads_lost_share"] == 0.0, "4 худших клика — все без установки"
    assert table[0.625]["downloads_lost"] == 1 and table[0.625]["downloads_lost_share"] == pytest.approx(1 / 3)
    assert table[1.0]["downloads_lost_share"] == 1.0


def test_lift_curve_and_calibration_and_curves():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.05).astype(np.int8)
    s = np.clip(0.02 + 0.6 * y + rng.normal(0, 0.05, 5_000), 0, 1)
    lift = np.array(lift_curve(y, s, points=10))
    assert lift[0].tolist() == [0.0, 0.0] and lift[-1].tolist() == [1.0, 1.0]
    assert np.all(np.diff(lift[:, 1]) >= 0), "потери установок растут монотонно"
    assert lift[2, 1] < 0.02, "отсечка 20 % худшего скора почти не теряет установок"

    calibration = calibration_table(y, s)
    assert sum(row["rows"] for row in calibration) == len(y)
    assert calibration[0]["mean_predicted"] < calibration[-1]["mean_predicted"]

    roc = np.array(curve_points(y, s, "roc", points=50))
    pr = np.array(curve_points(y, s, "pr", points=50))
    assert roc[0].tolist() == [0.0, 0.0] and roc[-1].tolist() == [1.0, 1.0]
    assert pr[-1, 0] == 1.0 and np.all((pr[:, 1] >= 0) & (pr[:, 1] <= 1.0))


def test_step_fails_clearly_without_previous_outputs(cfg):
    from src.training.evaluate import run_evaluate

    with pytest.raises(FileNotFoundError, match="train_lgbm|train_baseline|eval_scores"):
        run_evaluate(cfg, Store(cfg))
