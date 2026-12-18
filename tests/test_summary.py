"""Сводка results/summary.md: таблицы собираются из JSON прогона, разделы без данных пропускаются."""
from __future__ import annotations

import json

from src.pipeline import STEPS
from src.results import RUN_INFO, load_experiments, record_experiment, results_dir, save_json
from src.summary import DASH, NBSP, SUMMARY, build_summary, finalize_run, render, write_summary
from tests.conftest import make_cfg

THOUSANDS = lambda value: f"{value:,}".replace(",", NBSP)  # noqa: E731


def test_render_without_results_has_only_overview():
    text = render({"config_profile": "local.yaml", "environment": {}}, {}, {}, {}, {})
    assert text.startswith("# ClickSentry — сводка прогона\n")
    assert "| Профиль конфигурации | `local.yaml` |" in text
    assert "##" not in text, "разделы, для которых нет данных, в сводку не попадают"


def test_render_puts_results_into_tables_in_registry_order():
    run = {"environment": {"spark": "4.3.0", "spark_master": "local[*]", "cpu_count": 12, "default_parallelism": 4}}
    steps = {
        "train_lgbm": {"duration_sec": 2.0},
        "clean_dedup": {
            "duration_sec": 3.0,
            "cache": {"level": "MEMORY_AND_DISK", "cold_scan_sec": 2.0, "warm_scan_sec": 1.0, "speedup": 2.0},
        },
        "to_parquet": {
            "duration_sec": 1.5,
            "rows": 1_000,
            "csv_bytes": 5_000_000,
            "parquet_bytes": 1_000_000,
            "compression_ratio": 5.0,
            "compression": "snappy",
            "files": 4,
            "partitions": [{}, {}],
        },
    }
    metrics = {
        "valid_days": 1,
        "eval_rows": 10_000,
        "eval_positives": 50,
        "eval_positive_rate": 0.005,
        "models": {"lgbm": {"roc_auc": 0.91234, "pr_auc": 0.05678, "best_f1": {"threshold": 0.01, "f1": 0.2}}},
        "business_cut": {"lgbm": [{"cut_share": 0.2, "downloads_lost": 2, "downloads_lost_share": 0.04}]},
    }

    text = render(run, steps, metrics, {}, {})

    assert "| Spark | 4.3.0, режим `local[*]`, задач параллельно: 4 (ядер на узле: 12) |" in text
    assert "| Сжатие CSV → Parquet | ×5.00 |" in text
    assert "| Партиций / файлов в `processed/bronze` | 2 / 4 |" in text
    assert f"| LightGBM | 0.9123 | 0.0568 | {DASH} | {DASH} | 0.200 | 0.0100 |" in text, "отсутствующие метрики — прочерк"
    assert f"строк, {THOUSANDS(50)} установок (0.50%)" in text
    assert "| 20% | 4.00% (2) |" in text
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## 1. Данные и хранение",
        "## 2. Модели",
        "## 3. Бизнес-эффект отсечки трафика",
        "## 4. Время шагов",
    ], "витрин нет — раздел пропущен, нумерация без пропусков"
    listed = [line.split("`")[1] for line in text.split("## 4. Время шагов")[1].splitlines() if line.startswith("| `")]
    assert listed == ["to_parquet", "clean_dedup", "train_lgbm"], "шаги идут в порядке реестра, а не JSON"
    assert "Сумма длительностей шагов: 6.5 с." in text
    assert [step.name for step in STEPS if step.name in steps] == listed


def test_build_summary_adds_pending_step_and_uploads_with_store(cfg, store):
    save_json(cfg, RUN_INFO, {"steps": {"build_marts": {"duration_sec": 1.0}}, "environment": {}})
    pending = {"refresh_dashboard": {"predictions": {"rows": 5, "table": "mart_predictions", "skipped": "clickhouse.enabled=false"}}}

    text = write_summary(cfg, store, pending=pending)

    path = results_dir(cfg) / SUMMARY
    assert path.is_file() and path.read_text(encoding="utf-8") == text
    assert store.exists("models", "report", SUMMARY)
    assert "| `mart_predictions` | 5 | в ClickHouse не загружена: clickhouse.enabled=false |" in text
    assert "`refresh_dashboard`" in text and "Сумма длительностей шагов: 1.0 с." in text


def test_broken_summary_does_not_fail_the_run(cfg, monkeypatch, capsys):
    def broken(config, pending=None):
        raise RuntimeError("битый JSON")

    monkeypatch.setattr("src.summary.build_summary", broken)
    assert write_summary(cfg) == ""
    assert "summary: сводка не собрана (RuntimeError: битый JSON)" in capsys.readouterr().out
    assert not (results_dir(cfg) / SUMMARY).exists()


def test_build_summary_reads_metrics_file(tmp_path):
    """Сводка собирается из тех же файлов, что пишут шаги: достаточно results/*.json."""
    cfg = make_cfg(tmp_path / "summary")
    save_json(cfg, "metrics.json", {"models": {"baseline": {"roc_auc": 0.75}, "lgbm": {"roc_auc": 0.8}}})
    assert "| Логрегрессия (Spark MLlib) | 0.7500 |" in build_summary(cfg)
    assert "| LightGBM | 0.8000 |" in build_summary(cfg)


def test_experiments_journal_is_appended_and_shown_newest_first(cfg):
    metrics = {"roc_auc": 0.9, "pr_auc": 0.05, "logloss": 0.03, "brier_score": 0.005, "best_f1": {"f1": 0.2}}
    training = {"train_rows": 1000, "train_sec": 3.5, "params": {"num_leaves": 63}}
    record_experiment(cfg, "lgbm", metrics, training, {"num_leaves": 63, "neg_ratio": 20.0})
    record_experiment(cfg, "lgbm", {**metrics, "roc_auc": 0.95}, training, {"num_leaves": 127, "neg_ratio": 20.0})

    rows = load_experiments(cfg)
    assert [row["roc_auc"] for row in rows] == ["0.9", "0.95"], "прошлый запуск не затёрся новым"
    assert json.loads(rows[1]["params"]) == {"neg_ratio": 20.0, "num_leaves": 127}
    assert rows[1]["profile"] == cfg.source and rows[1]["train_sec"] == "3.5"

    text = build_summary(cfg)
    assert "| LightGBM | тест (test) | 0.9500 |" in text and "| LightGBM | тест (test) | 0.9000 |" in text, "период оценки — в таблице"
    assert text.index("0.9500") < text.index("0.9000"), "новые запуски — сверху"
    assert "Показаны последние 2 из 2." in text and "neg_ratio=20.0, num_leaves=127" in text
    assert "## 1. Журнал экспериментов" in text


def test_finalize_run_keeps_summary_when_figure_fails(cfg, monkeypatch, capsys):
    def broken(config):
        raise RuntimeError("нет matplotlib")

    monkeypatch.setattr("src.visualize.run_figure", broken)
    text = finalize_run(cfg)
    assert text.startswith("# ClickSentry") and (results_dir(cfg) / SUMMARY).is_file()
    assert "график времени шагов не перерисован (RuntimeError: нет matplotlib)" in capsys.readouterr().out
