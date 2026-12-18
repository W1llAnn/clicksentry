"""Airflow DAG пайплайна ClickSentry.

Задачи строятся из реестра шагов ``src.pipeline.STEPS`` — граф в Airflow всегда совпадает
с DAG, по которому работает CLI и который нарисован в отчёте. Каждая задача вызывает
``python -m src.pipeline --steps <шаг> --exact`` — ту же команду, что и при ручном запуске.

Секреты приходят переменными окружения (Airflow Variables/Connections из secrets backend
или .env рабочего окружения) — в файле DAG их нет.

Настройка запуска — переменными окружения:
    CLICKSENTRY_PROFILE       профиль конфига (по умолчанию datasphere)
    CLICKSENTRY_REPO_DIR      каталог репозитория
    CLICKSENTRY_PYTHON        интерпретатор с зависимостями пайплайна
    CLICKSENTRY_WITH_OPTIONAL 1 — включить необязательные шаги
    CLICKSENTRY_EXTRA_ARGS    дополнительные аргументы CLI, например "--set spark.ui=false"
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import STEPS  # noqa: E402  — лёгкий импорт, без pyspark

try:  # Airflow 3
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task

DAG_ID = "clicksentry_fraud_pipeline"
REPO_DIR = os.environ.get("CLICKSENTRY_REPO_DIR", str(REPO_ROOT))
PROFILE = os.environ.get("CLICKSENTRY_PROFILE", "datasphere")
PYTHON = os.environ.get("CLICKSENTRY_PYTHON", sys.executable)
WITH_OPTIONAL = os.environ.get("CLICKSENTRY_WITH_OPTIONAL", "0") == "1"
EXTRA_ARGS = shlex.split(os.environ.get("CLICKSENTRY_EXTRA_ARGS", ""))


def step_command(step_name: str) -> list[str]:
    command = [PYTHON, "-m", "src.pipeline", "--profile", PROFILE, "--steps", step_name, "--exact", *EXTRA_ARGS]
    if WITH_OPTIONAL:
        command.append("--with-optional")
    return command


@dag(
    dag_id=DAG_ID,
    description="ClickSentry: детекция фродового трафика — ETL, признаки, модели, витрины",
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "clicksentry", "retries": 0, "execution_timeout": timedelta(hours=6)},
    tags=["mlops", "spark", "fraud-detection"],
    doc_md=__doc__,
)
def clicksentry_fraud_pipeline():
    tasks = {}
    for step in STEPS:
        if step.optional and not WITH_OPTIONAL:
            continue

        @task(task_id=step.name)
        def run_step(step_name: str = step.name) -> None:
            command = step_command(step_name)
            print("$", " ".join(command), flush=True)
            subprocess.run(command, cwd=REPO_DIR, check=True)

        tasks[step.name] = run_step()
    for step in STEPS:
        if step.name in tasks:
            for dependency in step.depends_on:
                if dependency in tasks:
                    tasks[dependency] >> tasks[step.name]


CLICKSENTRY_DAG = clicksentry_fraud_pipeline()
