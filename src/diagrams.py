"""Схемы для отчёта и README: архитектура обработки данных и DAG пайплайна.

Рисуются matplotlib'ом (без graphviz и внешних утилит). DAG берётся из реестра шагов
src.pipeline.STEPS, поэтому картинка не может разойтись с кодом.

    python -m src.diagrams            # → docs/img/architecture.png, docs/img/pipeline_dag.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .config import REPO_ROOT
from .pipeline import STEPS, STEPS_BY_NAME

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "DejaVu Sans"

INK = "#1f2933"
MUTED = "#52606d"
GROUP_COLORS = {
    "ingest_kaggle": "#f2c94c",
    "validate_schema": "#f2994a",
    "to_parquet": "#f2994a",
    "bench_compression": "#f8d3a8",
    "clean_dedup": "#f2994a",
    "build_marts": "#9b51e0",
    "build_features": "#56ccf2",
    "train_baseline": "#6fcf97",
    "train_lgbm": "#6fcf97",
    "finetune_lgbm": "#6fcf97",
    "evaluate": "#6fcf97",
    "build_visualizations": "#bb6bd9",
    "export_artifacts": "#bb6bd9",
    "refresh_dashboard": "#bb6bd9",
}


def _box(ax, x, y, w, h, text, face, edge=INK, size=10, weight="normal", radius=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=face, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)


def _arrow(ax, start, end, style="-|>", color=INK, dashed=False, lw=1.3, text=None, text_xy=None):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=13, color=color, lw=lw, shrinkA=0, shrinkB=0,
            linestyle="--" if dashed else "-",
        )
    )
    if text and text_xy:
        ax.text(text_xy[0], text_xy[1], text, ha="center", va="bottom", fontsize=8.5, color=MUTED)


def _polyline_arrow(ax, points, color=INK, dashed=False) -> None:
    """Ломаная со стрелкой на конце — для соединений «по лесенке», которые не пересекают блоки."""
    vertices = [points[0]] + [p for i, p in enumerate(points[1:], 1) if p != points[i - 1]]
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(vertices) - 1)
    ax.add_patch(
        FancyArrowPatch(
            path=MplPath(vertices, codes), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.15,
            linestyle="--" if dashed else "-", joinstyle="round", capstyle="round",
        )
    )


def draw_architecture(cfg, path) -> Path:
    """Схема сервисов и потоков данных: кто где считается и что где хранится."""
    backend = str(cfg.get("storage.backend", "local"))
    master = str(cfg.get("spark.master", "local[*]"))
    storage = "Yandex Object Storage (S3)" if backend == "s3" else "Локальный каталог"
    node = "один узел вычислений" if master.startswith("local") else f"кластер {master}"

    fig, ax = plt.subplots(figsize=(13, 8.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.005, 0.845, 0.21, 0.12, "Kaggle\ntrain.csv.zip\n≈185 млн кликов, ≈3 суток", "#f2c94c", size=9.5, weight="bold")
    _box(ax, 0.005, 0.60, 0.20, 0.12, "Airflow DAG\nоркестрация шагов\n(dags/fraud_pipeline_dag.py)", "#e5e7eb", size=9.5)

    ax.add_patch(FancyBboxPatch((0.29, 0.50), 0.42, 0.465, boxstyle="round,pad=0,rounding_size=0.015", fc="#eef4fb", ec="#2b7bba", lw=1.6, ls="--"))
    ax.text(0.50, 0.935, "Yandex DataSphere · Apache Spark" if node.startswith("один") else f"Yandex DataSphere · Spark ({node})",
            ha="center", va="center", fontsize=10.5, weight="bold", color="#1f4e79")
    inner = [
        (0.835, "ingest_kaggle · validate_schema\nKaggle → raw/, проверка заголовка и схемы"),
        (0.745, "to_parquet · clean_dedup\nCSV → Parquet+Snappy, партиции click_date/hour"),
        (0.655, "build_features · build_marts\nсчётчики, window-фичи, target encoding;\nагрегаты витрин"),
        (0.565, "train_baseline · train_lgbm · finetune_lgbm\nMLlib и LightGBM; evaluate: метрики\nпо периодам, бизнес-таблицы"),
    ]
    for y, label in inner:
        _box(ax, 0.305, y, 0.39, 0.072, label, "#ffffff", edge="#2b7bba", size=9)

    ax.add_patch(FancyBboxPatch((0.775, 0.50), 0.21, 0.465, boxstyle="round,pad=0,rounding_size=0.015", fc="#e6f4ea", ec="#2e7d32", lw=1.4))
    ax.text(0.88, 0.935, storage, ha="center", va="center", fontsize=9, weight="bold")
    zones = [("raw/", "исходный архив, не меняется"), ("processed/bronze/", "Parquet «как есть»"), ("processed/clicks/", "чистые клики"),
             ("features/", "признаки, ZSTD"), ("models/", "модели, метрики, графики")]
    for i, (zone, note) in enumerate(zones):
        y = 0.885 - i * 0.076
        ax.text(0.79, y, zone, ha="left", va="center", fontsize=8.5, family="monospace", weight="bold")
        ax.text(0.79, y - 0.025, note, ha="left", va="center", fontsize=7.8, color=MUTED)

    _box(ax, 0.78, 0.29, 0.20, 0.12, "Managed ClickHouse\nвитрины MergeTree\n(6 таблиц)", "#e8daf5", edge="#9b51e0", size=9.5, weight="bold")
    _box(ax, 0.78, 0.09, 0.20, 0.12, "Yandex DataLens\nдашборд по витринам\n(5 экранов)", "#e8daf5", edge="#9b51e0", size=9.5)
    _box(ax, 0.36, 0.09, 0.19, 0.12, "GitHub · Яндекс.Диск\nкод, README, отчёт,\nпрезентация", "#e5e7eb", size=9.5)

    _arrow(ax, (0.215, 0.905), (0.29, 0.905), text="kaggle API", text_xy=(0.2525, 0.912))
    _arrow(ax, (0.205, 0.66), (0.29, 0.66), style="<|-|>", text="шаги", text_xy=(0.2475, 0.668))
    _arrow(ax, (0.71, 0.72), (0.78, 0.72), style="<|-|>", text="Parquet\n(s3a)", text_xy=(0.745, 0.73))
    _arrow(ax, (0.455, 0.50), (0.455, 0.21), text="метрики, графики, модели", text_xy=(0.455, 0.355))
    _arrow(ax, (0.88, 0.50), (0.88, 0.41), text="витрины", text_xy=(0.88, 0.452))
    _arrow(ax, (0.88, 0.29), (0.88, 0.21), text="SQL", text_xy=(0.88, 0.247))

    ax.text(0.02, 0.46, "Как читать схему", ha="left", va="center", fontsize=9.5, weight="bold", color=INK)
    ax.text(
        0.02, 0.435,
        "1. Исходный архив ложится в raw/\n"
        "    без изменений\n"
        "2. Spark переводит его в Parquet:\n"
        "    bronze → clicks → features\n"
        "3. Модели, метрики и графики → models/\n"
        "4. Витрины → ClickHouse → дашборд\n\n"
        "Airflow лишь вызывает шаги по очереди;\n"
        f"весь расчёт идёт в Spark ({node})",
        ha="left", va="top", fontsize=8.5, color=MUTED, linespacing=1.5,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{path}")
    return path


# ---------------------------------------------------------------------------------------------- DAG
# Колонка, в которой рисуется узел: -1 — левая, 0 — центральная (основной путь), 1 — правая
COLUMN = {
    "ingest_kaggle": 0,
    "validate_schema": 0,
    "to_parquet": 0,
    "clean_dedup": -1,
    "build_features": -1,
    "train_baseline": -1,
    "bench_compression": 1,
    "build_marts": 1,
    "train_lgbm": 1,
    "finetune_lgbm": 1,
    "evaluate": 0,
    "build_visualizations": 0,
    "export_artifacts": 0,
    "refresh_dashboard": 0,
}


def _levels() -> dict[str, int]:
    levels: dict[str, int] = {}

    def level(name: str) -> int:
        if name not in levels:
            step = STEPS_BY_NAME[name]
            levels[name] = 0 if not step.depends_on else 1 + max(level(d) for d in step.depends_on)
        return levels[name]

    for step in STEPS:
        level(step.name)
    return levels


def draw_dag(cfg, path) -> Path:
    """DAG шагов пайплайна сверху вниз: узлы — шаги, рёбра — зависимости; необязательный шаг — пунктиром."""
    levels = _levels()
    box_w, box_h = 2.3, 0.46
    pitch_x, pitch_y = 2.65, 0.86
    n_rows = max(levels.values()) + 1
    width, height = 7.9, n_rows * pitch_y + 0.75
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(-4.0, 4.55)
    ax.set_ylim(-0.55, height)
    ax.axis("off")

    center: dict[str, tuple[float, float]] = {}
    for step in STEPS:
        column = COLUMN.get(step.name, 0)
        x = column * pitch_x
        y = height - 0.45 - levels[step.name] * pitch_y
        center[step.name] = (x, y)
        optional = step.optional
        _box(
            ax, x - box_w / 2, y - box_h / 2, box_w, box_h, step.name, GROUP_COLORS.get(step.name, "#dddddd"),
            size=9.5, weight="normal" if optional else "bold", edge="#9aa5b1" if optional else INK, radius=0.07,
        )
        if optional:
            ax.text(x, y - box_h / 2 - 0.13, "необязательный шаг", ha="center", va="center", fontsize=8, color=MUTED, style="italic")

    for step in STEPS:
        target = center[step.name]
        for dep in step.depends_on:
            source = center[dep]
            color = "#9aa5b1" if STEPS_BY_NAME[dep].optional else INK
            dashed = STEPS_BY_NAME[dep].optional
            same_row = levels[dep] == levels[step.name]
            assert not same_row, f"{dep} и {step.name} на одном уровне"
            if source[0] == target[0] and levels[dep] + 1 == levels[step.name]:
                _polyline_arrow(ax, [(source[0], source[1] - box_h / 2), (target[0], target[1] + box_h / 2)], color, dashed)
            elif dep == "bench_compression" or dep == "build_marts":
                # длинные зависимости справа идут по правому полю, не пересекая блоки
                lane = 3.75 if dep == "build_marts" else 4.15
                offset = 0.07 if dep == "build_marts" else -0.07
                _polyline_arrow(
                    ax,
                    [
                        (source[0] + box_w / 2, source[1]),
                        (lane, source[1]),
                        (lane, target[1] + offset),
                        (target[0] + box_w / 2, target[1] + offset),
                    ],
                    color,
                    dashed,
                )
            else:
                # «лесенка»: вниз до середины пролёта, горизонтально, вниз в верх узла
                mid_y = (source[1] - box_h / 2 + target[1] + box_h / 2) / 2
                enter_x = target[0] - 0.3 if source[0] < target[0] else target[0] + 0.3
                _polyline_arrow(
                    ax,
                    [(source[0], source[1] - box_h / 2), (source[0], mid_y), (enter_x, mid_y), (enter_x, target[1] + box_h / 2)],
                    color,
                    dashed,
                )

    ax.text(
        -3.9, -0.38,
        "жёлтый — ingestion  ·  оранжевый — ETL  ·  синий — признаки  ·  зелёный — модели  ·  фиолетовый — витрины и отчёт",
        ha="left", va="center", fontsize=8.5, color=MUTED, style="italic",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{path}")
    return path


def main(argv: list[str] | None = None) -> int:
    from .config import load_config

    parser = argparse.ArgumentParser(prog="python -m src.diagrams", description="Схема архитектуры и DAG пайплайна → docs/img/")
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "img"))
    parser.add_argument("--profile", help="профиль конфига (влияет на подписи: s3/local, узел/кластер)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    # схеме не нужно имя бакета — незаданная переменная остаётся текстом, а не ошибкой
    cfg = load_config(args.profile, missing_env="keep")
    draw_architecture(cfg, out / "architecture.png")
    draw_dag(cfg, out / "pipeline_dag.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
