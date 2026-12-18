"""CLI пайплайна: ``python -m src.pipeline --profile local --steps all``.

Реестр шагов с зависимостями — единственный источник правды о DAG: по нему же строится
граф для отчёта (src.diagrams) и Airflow DAG (dags/fraud_pipeline_dag.py). Модуль импортируется
без тяжёлых зависимостей — сами шаги подгружаются лениво.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    name: str
    module: str
    func: str
    depends_on: tuple[str, ...] = ()
    description: str = ""
    optional: bool = False  # запускается только по явному запросу или с --with-optional


STEPS: list[Step] = [
    Step("ingest_kaggle", "src.ingestion.kaggle", "run_ingest", (), "Kaggle → зона raw"),
    Step("validate_schema", "src.etl.validate", "run_validate", ("ingest_kaggle",), "заголовок, схема, качество источника"),
    Step("to_parquet", "src.etl.clean", "run_to_parquet", ("validate_schema",), "CSV → Parquet, партиции click_date/hour"),
    Step(
        "bench_compression",
        "src.etl.compression_benchmark",
        "run_bench_compression",
        ("to_parquet",),
        "сравнение кодеков Parquet",
        optional=True,
    ),
    Step("clean_dedup", "src.etl.clean", "run_clean", ("to_parquet",), "чистка и дедупликация"),
    Step("build_marts", "src.marts.build", "run_build_marts", ("clean_dedup",), "витрины → ClickHouse"),
    Step("build_features", "src.features.build", "run_features", ("clean_dedup",), "признаки"),
    Step("train_baseline", "src.training.baseline", "run_baseline", ("build_features",), "Spark MLlib, логрегрессия"),
    Step("train_lgbm", "src.training.lgbm", "run_lgbm", ("build_features",), "LightGBM"),
    Step("finetune_lgbm", "src.training.finetune", "run_finetune", ("train_lgbm",), "дотюнинг на «новых данных»"),
    Step("evaluate", "src.training.evaluate", "run_evaluate", ("train_baseline", "train_lgbm"), "метрики по периодам, бизнес-таблицы"),
    Step(
        "build_visualizations",
        "src.visualize",
        "run_visualize",
        ("evaluate", "build_marts", "bench_compression", "finetune_lgbm"),
        "графики для отчёта",
    ),
    Step("export_artifacts", "src.training.export", "run_export_artifacts", ("build_visualizations",), "артефакты в models/"),
    Step("refresh_dashboard", "src.marts.build", "run_refresh_dashboard", ("export_artifacts",), "витрина предсказаний → ClickHouse"),
]

STEPS_BY_NAME = {step.name: step for step in STEPS}


def select_steps(requested: list[str] | None, include_optional: bool = False, exact: bool = False) -> list[Step]:
    """Разворачивает запрос в топологически отсортированный список шагов.

    По умолчанию к запрошенным шагам подтягиваются их зависимости; ``exact=True`` берёт только
    названные шаги (так их вызывает Airflow: зависимости там — отдельные задачи).
    """
    unknown = [name for name in requested or [] if name not in STEPS_BY_NAME]
    if unknown:
        raise SystemExit(f"Неизвестный шаг {', '.join(unknown)!r}. Доступные: {', '.join(STEPS_BY_NAME)}")

    if not requested:
        chosen = {s.name for s in STEPS if include_optional or not s.optional}
    elif exact:
        chosen = set(requested)
    else:
        chosen = set()
        frontier = list(requested)
        while frontier:
            name = frontier.pop()
            if name in chosen:
                continue
            chosen.add(name)
            for dep in STEPS_BY_NAME[name].depends_on:
                if not STEPS_BY_NAME[dep].optional or include_optional:
                    frontier.append(dep)

    ordered: list[Step] = []
    remaining = set(chosen)
    while remaining:
        ready = sorted(n for n in remaining if all(d not in remaining for d in STEPS_BY_NAME[n].depends_on))
        if not ready:
            raise RuntimeError("Цикл в зависимостях шагов")
        ordered.extend(STEPS_BY_NAME[name] for name in ready)
        remaining.difference_update(ready)
    return ordered


def execute(cfg, steps: list[Step], stop_session: bool = True) -> dict[str, dict]:
    """Поочерёдно выполняет шаги; время и результат каждого попадают в results/run_info.json."""
    from .results import RUN_INFO, environment_info, load_json, now_iso, record_step, run_step, save_json
    from .storage import Store

    store = Store(cfg)
    spark = None
    if any(step.name != "ingest_kaggle" for step in steps):
        from .spark import get_spark

        spark = get_spark(cfg)
    run = load_json(cfg, RUN_INFO, default=None) or {"created_at": now_iso(), "steps": {}}
    run["environment"] = environment_info(spark)
    run["storage"] = {"backend": store.backend, "root": cfg.get("storage.root")}
    run["config_profile"] = cfg.source
    save_json(cfg, RUN_INFO, run)

    started_all = time.perf_counter()
    executed: dict[str, dict] = {}
    try:
        for step in steps:
            module = importlib.import_module(step.module)
            info = run_step(cfg, step.name, lambda fn=getattr(module, step.func): fn(cfg, store))
            executed[step.name] = info
    finally:
        if spark is not None and stop_session:
            from .spark import stop_spark

            stop_spark()

    run = load_json(cfg, RUN_INFO)
    run.setdefault("runs", []).append(
        {
            "profile": cfg.source,
            "steps": list(executed),
            "duration_sec": round(time.perf_counter() - started_all, 1),
        }
    )
    save_json(cfg, RUN_INFO, run)
    from .summary import finalize_run

    finalize_run(cfg)  # производные файлы прогона: сводка и график времени шагов
    print("-" * 72)
    durations = {name: run["steps"].get(name, {}).get("duration_sec", 0.0) for name in executed}
    for name, seconds in durations.items():
        print(f"  {name:24} {seconds:9.1f} с")
    print(f"  {'ИТОГО':24} {time.perf_counter() - started_all:9.1f} с")
    return executed


def parse_sets(pairs: list[str]) -> dict:
    from .config import parse_value

    overrides = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if not _:
            raise SystemExit(f"--set ожидает KEY=VALUE, получено {pair!r}")
        overrides[key.strip()] = parse_value(value)
    return overrides


def print_steps() -> None:
    print(f"{'шаг':24} {'зависит от':42} описание")
    for step in STEPS:
        print(f"{step.name:24} {', '.join(step.depends_on) or '-':42} {step.description}{'  (optional)' if step.optional else ''}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Пайплайн ClickSentry: ETL, признаки, модели, витрины.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Примеры:\n  python -m src.pipeline --profile local --steps all\n  "
        "python -m src.pipeline --steps train_lgbm,evaluate\n  "
        "python -m src.pipeline --profile datasphere --with-optional\n  "
        "python -m src.pipeline --list-steps",
    )
    parser.add_argument("--profile", "-p", help="профиль в configs/ (local, datasphere) или путь к YAML")
    parser.add_argument("--steps", "-s", help="шаги через запятую (по умолчанию all)")
    parser.add_argument("--with-optional", action="store_true", help="включить необязательные шаги (bench_compression)")
    parser.add_argument("--exact", action="store_true", help="запустить только названные шаги, не подтягивая зависимости")
    parser.add_argument("--set", "-D", action="append", default=[], metavar="KEY=VALUE", help="переопределить ключ конфига")
    parser.add_argument("--list-steps", action="store_true", help="показать шаги и их зависимости")
    parser.add_argument("--dry-run", action="store_true", help="показать порядок шагов, ничего не выполнять")
    parser.add_argument("--reset-run-info", action="store_true", help="начать results/run_info.json заново")
    args = parser.parse_args(argv)

    if args.list_steps:
        print_steps()
        return 0

    from .config import load_config
    from .results import RUN_INFO, results_dir

    cfg = load_config(args.profile, overrides=parse_sets(args.set), missing_env="keep" if args.dry_run else "raise")
    steps = select_steps(
        [s.strip() for s in args.steps.split(",")] if args.steps else None, args.with_optional, args.exact
    )
    print(f"Профиль: {cfg.source} | хранилище: {cfg.get('storage.backend')} | Spark: {cfg.get('spark.master')}")
    print("Шаги: " + " → ".join(s.name for s in steps))
    if args.dry_run:
        return 0
    if args.reset_run_info:
        (results_dir(cfg) / RUN_INFO).unlink(missing_ok=True)
    execute(cfg, steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
