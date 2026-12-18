"""Сквозной прогон пайплайна на синтетических данных: от архива в raw до витрины предсказаний и дотюнинга."""
from __future__ import annotations

import pytest

from src.pipeline import STEPS_BY_NAME, execute
from src.results import load_experiments, load_json, results_dir

# ingest_kaggle пропущен: архив в raw кладёт фикстура archive
E2E_STEPS = (
    "validate_schema",
    "to_parquet",
    "bench_compression",
    "clean_dedup",
    "build_marts",
    "build_features",
    "train_baseline",
    "train_lgbm",
    "finetune_lgbm",
    "evaluate",
    "build_visualizations",
    "export_artifacts",
    "refresh_dashboard",
)
PERIODS = ("valid", "test", "new_fit", "new_stop", "new_check")
ROWS = 300_000


@pytest.fixture
def cfg(tmp_path):
    """Отложенные периоды не подвыбираются: в часе early stopping дотюнинга должно остаться достаточно установок."""
    from tests.conftest import make_cfg

    return make_cfg(tmp_path, {"evaluate.max_rows": 200_000})


@pytest.fixture
def archive(cfg, store):
    """300 000 синтетических кликов (+1 % дублей) за период train.csv: в каждом периоде хватает установок."""
    from src.synthetic import generate_clicks, write_zip

    target = store.local_path("raw", str(cfg.get("ingestion.file")))
    write_zip(generate_clicks(ROWS, seed=7), target)
    return target


def test_full_pipeline_on_synthetic_data(spark, cfg, store, archive):
    executed = execute(cfg, [STEPS_BY_NAME[name] for name in E2E_STEPS], stop_session=False)
    assert list(executed) == list(E2E_STEPS)

    metrics = load_json(cfg, "metrics.json")
    assert metrics["eval_period"] == "test", "заголовочные метрики — на тесте"
    auc = {model: metrics["models"][model]["roc_auc"] for model in ("baseline", "lgbm")}
    assert auc["lgbm"] > 0.6, f"в синтетике есть явный сигнал, LightGBM должен его находить: {auc}"
    assert auc["lgbm"] >= auc["baseline"] - 0.02, "бустинг на деревьях не хуже линейного бейзлайна"
    assert 0 < metrics["eval_positive_rate"] < 0.2
    assert 0 < metrics["eval_rows"] <= cfg.get("evaluate.max_rows"), "тест берётся подвыборкой того же размера, что и валидация"
    assert metrics["models"]["lgbm"]["at_0_5"]["tp"] + metrics["models"]["lgbm"]["at_0_5"]["fn"] == metrics["eval_positives"]

    cut = {row["cut_share"]: row for row in metrics["business_cut"]["lgbm"]}
    assert cut[0.2]["downloads_lost_share"] < 0.2, "отсечка 20 % худшего скора теряет мало установок"
    assert all(row["downloads_kept_share"] + row["downloads_lost_share"] == 1.0 for row in cut.values())
    fraud_cut = metrics["models"]["lgbm"]["fraud_cut"]
    assert fraud_cut["cut_rows"] > 0 and fraud_cut["cut_share"] == 0.2
    assert fraud_cut["lost_downloads"] + fraud_cut["kept_downloads"] == metrics["eval_positives"]

    split = metrics["split"]
    assert [split[period]["role"] for period in ("train", "valid", "test", "new_check")] == [
        "обучение",
        "валидация",
        "тест",
        "новые данные: проверка",
    ]
    assert split["test"]["start"] == "2017-11-09 00:00" and split["new_fit"]["start"] == "2017-11-09 06:00"
    assert sum(split[period]["rows"] for period in split) == executed["clean_dedup"]["rows_out"], "периоды покрывают все строки"
    periods = metrics["periods"]
    assert set(periods) == set(PERIODS)
    for period, data in periods.items():
        assert data["positives"] > 0 and data["models"]["baseline"] and data["models"]["lgbm"], period
        assert 0.5 < data["models"]["lgbm"]["roc_auc"] < 1.0 and data["psi_vs_test"]["lgbm"] is not None, period
    assert periods["test"]["psi_vs_test"]["lgbm"] == 0.0 and periods["test"]["models"]["lgbm"]["roc_auc"] == auc["lgbm"]
    assert periods["test"]["rows"] == metrics["eval_rows"]

    finetune = load_json(cfg, "finetune.json")
    assert "skipped" not in finetune, finetune.get("skipped")
    assert finetune["decision"] in ("lgbm", "lgbm_finetuned") and 0 <= finetune["added_trees"] <= cfg.get("finetune.num_boost_round")
    check = finetune["new_check"]
    assert check["rows"] == periods["new_check"]["rows"], "дотюнинг сравнивается с базовой моделью на тех же строках"
    assert check["models"]["lgbm"]["roc_auc"] == periods["new_check"]["models"]["lgbm"]["roc_auc"]
    assert finetune["delta"]["roc_auc"] == pytest.approx(check["models"]["lgbm_finetuned"]["roc_auc"] - check["models"]["lgbm"]["roc_auc"], abs=1e-6)
    assert store.exists("models", "lgbm", "finetuned", "model.txt")

    run = load_json(cfg, "run_info.json")
    assert all(run["steps"][name]["duration_sec"] >= 0 for name in E2E_STEPS)
    assert run["environment"]["spark_master"] == "local[2]"
    assert run["storage"]["backend"] == "local"

    figures = executed["build_visualizations"]["figures"]
    assert len(figures) >= 13 and {"figures/model_finetune.png", "figures/run_step_durations.png"} <= set(figures)
    assert all((results_dir(cfg) / name).is_file() for name in figures)

    assert store.exists("models", "report", "metrics.json")
    assert store.exists("models", "baseline", "spark_pipeline")
    assert store.exists("models", "lgbm", "model.txt")
    assert store.exists("models", "report", "finetune.json")
    summary = (results_dir(cfg) / "summary.md").read_text(encoding="utf-8")
    assert f"| LightGBM | {auc['lgbm']:.4f} |" in summary, "сводка для отчёта собрана из метрик этого прогона"
    assert "## 1. Разбиение по времени" in summary and "новые данные: проверка" in summary
    assert store.exists("models", "report", "summary.md")

    journal = load_experiments(cfg)
    on_test = [row for row in journal if row["period"] == "test"]
    assert [row["model"] for row in on_test] == ["baseline", "lgbm"], "каждая оценка модели — строка журнала"
    assert float(on_test[1]["roc_auc"]) == pytest.approx(auc["lgbm"]) and float(on_test[0]["roc_auc"]) == pytest.approx(auc["baseline"])
    assert {row["period"] for row in journal} == set(PERIODS), "метрики фиксируются по каждому периоду"
    tuned = [row for row in journal if row["model"] == "lgbm_finetuned"]
    assert len(tuned) == 1 and tuned[0]["period"] == "new_check"

    # график времени перерисовывается после последнего шага, а не в build_visualizations
    durations = results_dir(cfg) / "figures" / "run_step_durations.png"
    assert durations.stat().st_mtime >= (results_dir(cfg) / "run_info.json").stat().st_mtime
    exported_config = store.read_json("models", "pipeline_config.json")
    assert exported_config["storage"]["s3"]["secret_key_env"] == "YC_SECRET_ACCESS_KEY", "в экспорте — только имя переменной"

    predictions = store.read_parquet("marts", "predictions", partitioning=None).to_pandas()
    assert len(predictions) > 0 and {"score_lgbm", "score_baseline", "is_fraud", "period", "score_lgbm_finetuned"} <= set(
        predictions.columns
    )
    assert set(predictions["period"]) == {"test", "new_fit", "new_stop", "new_check"}
    assert predictions["score_lgbm_finetuned"].notna().sum() > 0, "скор дотюненной модели есть у строк проверки"
    assert predictions.loc[predictions["period"] != "new_check", "score_lgbm_finetuned"].isna().all()
