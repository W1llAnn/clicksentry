"""Шаг export_artifacts: собирает артефакты прогона в зоне models — их видно по ссылке на бакет."""
from __future__ import annotations

import shutil
from pathlib import Path

from ..config import Config
from ..results import human_size, results_dir
from ..storage import Store
from ..summary import write_summary

REPORT_SUFFIXES = {".json", ".csv", ".md", ".png"}


def run_export_artifacts(cfg: Config, store: Store) -> dict:
    write_summary(cfg)  # сводные таблицы по результатам — тоже файл отчёта
    results = results_dir(cfg)
    copied = []
    for path in sorted(p for p in results.rglob("*") if p.is_file() and p.suffix in REPORT_SUFFIXES):
        rel = path.relative_to(results).as_posix()
        if store.is_s3:
            store.put_file(path, "models", "report", rel)
        else:
            target = store.local_path("models", "report", rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        copied.append(rel)

    store.write_json(cfg.as_dict(), "models", "pipeline_config.json")
    total = store.size_bytes("models", "report")
    print(f"export_artifacts: {len(copied)} файлов отчёта ({human_size(total)}) + pipeline_config.json → {store.rel('models')}")
    return {"report_files": copied, "report_bytes": total, "prefix": store.rel("models")}
