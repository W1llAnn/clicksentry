"""Тесты реестра шагов, CLI и соответствия Airflow DAG реестру (Airflow подменяется заглушкой)."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from src.pipeline import STEPS, STEPS_BY_NAME, main, select_steps

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_steps_are_topologically_ordered():
    order = [s.name for s in select_steps(None)]
    position = {name: i for i, name in enumerate(order)}
    for step in STEPS:
        for dep in step.depends_on:
            if dep in position and step.name in position:
                assert position[dep] < position[step.name], f"{dep} должен идти раньше {step.name}"
    assert "bench_compression" not in order, "необязательный шаг не должен попадать в all"
    assert "bench_compression" in [s.name for s in select_steps(None, include_optional=True)]


def test_request_pulls_transitive_dependencies():
    order = [s.name for s in select_steps(["evaluate"])]
    assert order[-1] == "evaluate"
    assert set(order) == {"evaluate", "train_baseline", "train_lgbm", "build_features", "clean_dedup", "to_parquet",
                          "validate_schema", "ingest_kaggle"}
    assert "build_marts" not in order and "bench_compression" not in order


def test_exact_takes_only_named_steps():
    assert [s.name for s in select_steps(["evaluate", "train_lgbm"], exact=True)] == ["train_lgbm", "evaluate"]


def test_unknown_step_is_reported():
    with pytest.raises(SystemExit, match="Неизвестный шаг"):
        select_steps(["no_such_step"])


def test_cli_dry_run_prints_plan(capsys):
    assert main(["--dry-run", "--steps", "evaluate", "--set", "spark.shuffle_partitions=8", "--set", "spark.ui=false"]) == 0
    out = capsys.readouterr().out
    assert "ingest_kaggle" in out and "→ evaluate" in out
    assert "spark.ui" not in out  # конфиг не печатается целиком — только план


def test_cli_lists_steps(capsys):
    assert main(["--list-steps"]) == 0
    out = capsys.readouterr().out
    assert all(step.name in out for step in STEPS)


class _FakeTask:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.downstream: set[str] = set()

    def __rshift__(self, other):
        if isinstance(other, list):
            for item in other:
                self.downstream.add(item.task_id)
            return other
        self.downstream.add(other.task_id)
        return other


def _load_dag_with_fake_airflow(monkeypatch):
    """Импортирует dags/fraud_pipeline_dag.py с заглушкой airflow.sdk и возвращает задачи DAG."""
    created: dict[str, _FakeTask] = {}

    def dag_decorator(**_kwargs):
        def wrapper(factory):
            return lambda: factory()

        return wrapper

    def task_decorator(task_id):
        def wrapper(_fn):
            created[task_id] = _FakeTask(task_id)
            return lambda: created[task_id]

        return wrapper

    sdk = types.ModuleType("airflow.sdk")
    sdk.dag = dag_decorator
    sdk.task = task_decorator
    airflow = types.ModuleType("airflow")
    monkeypatch.setitem(sys.modules, "airflow", airflow)
    monkeypatch.setitem(sys.modules, "airflow.sdk", sdk)

    spec = importlib.util.spec_from_file_location("fraud_pipeline_dag_under_test", REPO_ROOT / "dags" / "fraud_pipeline_dag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, created


def test_airflow_dag_matches_step_registry(monkeypatch):
    module, tasks = _load_dag_with_fake_airflow(monkeypatch)
    assert module.DAG_ID == "clicksentry_fraud_pipeline"
    assert set(tasks) == {s.name for s in STEPS if not s.optional}
    for step in STEPS:
        if step.optional:
            continue
        expected_upstream = {dep for dep in step.depends_on if not STEPS_BY_NAME[dep].optional}
        actual_upstream = {name for name, fake in tasks.items() if step.name in fake.downstream}
        assert actual_upstream == expected_upstream, f"зависимости {step.name} в DAG не совпадают с реестром"
    assert module.step_command("evaluate")[-5:] == ["--profile", module.PROFILE, "--steps", "evaluate", "--exact"]
