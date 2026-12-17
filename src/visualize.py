"""Итоговые визуализации для отчёта: данные, хранение, модели, время работы шагов.

Картинки собираются из артефактов прогона (results/*.json, Parquet витрин и предсказаний)
и складываются в results/figures/. Чего в прогоне нет (например, benchmark'а кодеков) —
просто пропускается, поэтому шаг не ломает пайплайн.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

from .config import Config
from .etl.io import read_clicks_parquet
from .results import figures_dir, load_json, results_dir
from .spark import get_spark
from .storage import Store

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.autolayout"] = False
COLORS = {"baseline": "#7f8c8d", "lgbm": "#2b7bba"}
LABELS = {"baseline": "Spark MLlib (LogReg)", "lgbm": "LightGBM"}
PERCENT = FuncFormatter(lambda v, _: f"{v:.2%}")


def _int(value) -> str:
    """Целое с неразрывными пробелами между разрядами: 1 304."""
    return f"{int(value):,}".replace(",", "\u00a0")


def _counts_axis(ax, vmax: float) -> None:
    """Ось количества: целые деления и единица, подходящая по порядку величины."""
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if vmax >= 1_500_000:
        fmt = lambda v: f"{v / 1e6:g} млн"  # noqa: E731
    elif vmax >= 1_500:
        fmt = lambda v: f"{v / 1000:g} тыс."  # noqa: E731
    else:
        fmt = _int
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))


def _day_label(day) -> str:
    """Дата из партиции (2017-11-07) → подпись ряда «07.11»."""
    text = str(day)
    return f"{text[8:10]}.{text[5:7]}"


def _legend_below(ax, ncol: int) -> None:
    """Легенда под полем графика: не перекрывает ни столбцы, ни линии при любых данных."""
    ax.legend(title="день", ncol=min(ncol, 4), loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)


def _ink_on(rgba) -> str:
    """Цвет подписи на закрашенной клетке — белый или чёрный, смотря что контрастнее (WCAG)."""
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4 for channel in rgba[:3]]
    luminance = sum(weight * channel for weight, channel in zip((0.2126, 0.7152, 0.0722), linear))
    return "white" if luminance < 0.179 else "black"


def _save(fig, cfg: Config, name: str) -> str:
    path = figures_dir(cfg) / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png")
    return f"figures/{name}.png"


def _grid(ax) -> None:
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------------------------- данные
def data_figures(cfg: Config, store: Store, spark) -> list[str]:
    saved: list[str] = []
    if store.exists("marts", "hourly"):
        hourly = store.read_parquet("marts", "hourly", partitioning=None).to_pandas()
        hourly["day"] = pd.to_datetime(hourly["click_date"]).dt.strftime("%Y-%m-%d")

        fig, ax = plt.subplots(figsize=(11, 4.2))
        # ось X — час суток, ряды — дни кампании: так дни сравнимы по одному и тому же часу
        days = sorted(hourly["day"].unique())
        hours = sorted(hourly["hour"].unique())
        width = 0.8 / len(days)
        for index, day in enumerate(days):
            part = hourly[hourly["day"] == day].sort_values("hour")
            ax.bar(part["hour"] + (index - (len(days) - 1) / 2) * width, part["clicks"], width, label=_day_label(day))
        ax.set_xticks(hours)
        ax.set_xlabel("час суток (время клика)")
        ax.set_title("Клики по часам суток по дням кампании", fontsize=12)
        ax.set_ylabel("клики")
        _counts_axis(ax, hourly["clicks"].max())
        _legend_below(ax, len(days))
        _grid(ax)
        saved.append(_save(fig, cfg, "data_clicks_by_hour"))

        fig, ax = plt.subplots(figsize=(11, 4.2))
        for day in days:
            part = hourly[hourly["day"] == day].sort_values("hour")
            ax.plot(part["hour"], part["download_rate"], marker="o", ms=3.5, label=_day_label(day))
        ax.set_xticks(hours)
        ax.set_xlabel("час суток (время клика)")
        ax.set_title("Конверсия клика в установку по часам суток", fontsize=12)
        ax.set_ylabel("доля установок")
        ax.yaxis.set_major_formatter(PERCENT)
        _legend_below(ax, len(days))
        _grid(ax)
        saved.append(_save(fig, cfg, "data_download_rate_by_hour"))

    if store.exists("marts", "channel"):
        channel = store.read_parquet("marts", "channel", partitioning=None).to_pandas()
        top = channel.sort_values("clicks", ascending=False).head(15).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.bar(np.arange(len(top)), top["clicks"], color="#4c72b0", label="клики")
        ax.set_xticks(np.arange(len(top)), [f"канал {c}" for c in top["channel"]], rotation=45, ha="right")
        ax.set_ylabel("клики")
        _counts_axis(ax, top["clicks"].max())
        twin = ax.twinx()
        twin.plot(np.arange(len(top)), top["download_rate"], "o-", color="#c44e52", label="конверсия")
        twin.yaxis.set_major_formatter(PERCENT)
        twin.set_ylabel("доля установок")
        ax.set_title("Топ-15 каналов по числу кликов и их конверсия", fontsize=12)
        _grid(ax)
        saved.append(_save(fig, cfg, "data_channel"))

    if store.exists("marts", "device_os"):
        frame = store.read_parquet("marts", "device_os", partitioning=None).to_pandas()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, column, title in zip(axes, ("device", "os"), ("Устройство", "ОС")):
            part = frame.groupby(column)[["clicks", "downloads"]].sum().sort_values("clicks", ascending=False).head(10)
            share = part["clicks"] / frame["clicks"].sum()
            ax.bar(np.arange(len(part)), share, color="#55a868")
            ax.set_xticks(np.arange(len(part)), [str(v) for v in part.index])
            ax.set_title(f"Доля кликов: топ-10 {title.lower()}", fontsize=11)
            ax.set_xlabel(title)
            ax.yaxis.set_major_formatter(PERCENT)
            _grid(ax)
        fig.suptitle("Структура трафика по устройствам и операционным системам", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        saved.append(_save(fig, cfg, "data_device_os"))

    if store.exists("clicks"):
        from pyspark.sql import functions as F

        per_ip = read_clicks_parquet(spark, store.spark_path("clicks")).groupBy("ip").agg(F.count(F.lit(1)).alias("clicks"))
        clicks = per_ip.select("clicks").toPandas()["clicks"].to_numpy()
        fig, ax = plt.subplots(figsize=(8, 4.2))
        # большинство IP кликают 1–2 раза, хвост — тысячи кликов: нужна логарифмическая шкала
        ax.hist(clicks, bins=np.logspace(0, np.log10(max(2, clicks.max())), 40), color="#8172b2")
        ax.set_xscale("log")
        ticks = [10**power for power in range(0, 5) if 10**power <= max(2, clicks.max())]
        ax.set_xticks(ticks, [f"{_int(tick)}" for tick in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"Активность IP: {_int(len(clicks))} адресов, от 1 до {_int(clicks.max())} кликов", fontsize=12)
        ax.set_xlabel("кликов с одного IP (логарифмическая шкала)")
        ax.set_ylabel("число IP")
        _counts_axis(ax, len(clicks))
        _grid(ax)
        saved.append(_save(fig, cfg, "data_ip_activity"))
    return saved


# ---------------------------------------------------------------------------------------------- хранение
def storage_figures(cfg: Config, store: Store) -> list[str]:
    saved: list[str] = []
    steps = (load_json(cfg, "run_info.json", default={}) or {}).get("steps", {})
    to_parquet = steps.get("to_parquet") or {}
    if to_parquet.get("parquet_bytes"):
        ratio = to_parquet["compression_ratio"]
        fig, ax = plt.subplots(figsize=(6, 4.2))
        scale, unit = _byte_scale(max(to_parquet["csv_bytes"], to_parquet["parquet_bytes"]))
        values = [to_parquet["csv_bytes"] / scale, to_parquet["parquet_bytes"] / scale]
        bars = ax.bar(["CSV (исходный)", f"Parquet + {to_parquet['compression']}"], values, color=["#c44e52", "#55a868"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom")
        ax.set_title(f"Тот же датасет в двух форматах: сжатие ×{ratio}", fontsize=12)
        ax.set_ylabel(f"размер, {unit}")
        ax.set_ylim(0, max(values) * 1.18)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        _grid(ax)
        saved.append(_save(fig, cfg, "storage_csv_vs_parquet"))

        partitions = to_parquet.get("partitions") or []
        if partitions:
            labels = [p["partition"].replace("click_date=", "").replace("/hour=", " ") for p in partitions]
            fig, ax = plt.subplots(figsize=(11, 4.2))
            days = [p["partition"].split("/")[0] for p in partitions]
            palette = dict(zip(sorted(set(days)), ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]))
            ax.bar(np.arange(len(partitions)), [p["rows"] for p in partitions], color=[palette[d] for d in days], label="строки")
            ax.set_xticks(np.arange(len(partitions)), labels, rotation=90, fontsize=7)
            ax.set_xlabel("партиция click_date hour")
            ax.set_ylabel("строки")
            _counts_axis(ax, max(p["rows"] for p in partitions))
            ax.set_title(f"Партиционирование click_date/hour: {len(partitions)} партиций, {to_parquet.get('files')} файлов", fontsize=12)
            _grid(ax)
            saved.append(_save(fig, cfg, "storage_partitions"))

    bench = load_json(cfg, "compression_benchmark.json", default=None)
    if bench:
        rows = bench["results"]
        names = [r["codec"] if r["format"] == "parquet" else "CSV" for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        scale, unit = _byte_scale(max(r["bytes"] for r in rows))
        sizes = [r["bytes"] / scale for r in rows]
        axes[0].bar(names, sizes, color="#4c72b0")
        for index, (size, row) in enumerate(zip(sizes, rows)):
            axes[0].text(index, size, f"{size:.1f}\n×{row['ratio_vs_csv']}", ha="center", va="bottom", fontsize=8.5)
        axes[0].set_title(f"Размер одного куска данных, {unit}\n(вторая строка — сжатие к CSV)", fontsize=10.5)
        axes[0].set_ylim(0, max(sizes) * 1.3)
        axes[1].bar(names, [r["read_sec"] for r in rows], color="#dd8452")
        axes[1].set_title("Время полного прохода с агрегатом, с", fontsize=10.5)
        for ax in axes:
            ax.tick_params(axis="x", labelsize=9)
            _grid(ax)
        fig.suptitle(f"Сравнение форматов и кодеков на {_int(bench['sample_rows'])} строках", fontsize=12, y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.93))  # место под общий заголовок
        saved.append(_save(fig, cfg, "storage_codecs"))

    cached = {name: s for name, s in (("clean_dedup", steps.get("clean_dedup")), ("build_features", steps.get("build_features"))) if s and (s.get("cache") or {}).get("warm_scan_sec")}
    if cached:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        x = np.arange(len(cached))
        cold = [s["cache"]["cold_scan_sec"] for s in cached.values()]
        warm = [s["cache"]["warm_scan_sec"] for s in cached.values()]
        ax.bar(x - 0.2, cold, 0.4, label="первый проход (из Parquet)", color="#c44e52")
        ax.bar(x + 0.2, warm, 0.4, label="повторный (из кеша Spark)", color="#55a868")
        for i, s in enumerate(cached.values()):
            ax.text(i + 0.2, warm[i], f"×{s['cache']['speedup']}", ha="center", va="bottom")
        ax.set_xticks(x, list(cached))
        ax.set_ylabel("секунд")
        ax.set_title("Кеширование DataFrame: persist(MEMORY_AND_DISK)", fontsize=12)
        ax.legend()
        _grid(ax)
        saved.append(_save(fig, cfg, "cache_speedup"))
    return saved


def _byte_scale(num_bytes: float) -> tuple[float, str]:
    """Масштаб для оси размеров (Б, КБ, МБ, ГБ): читаемые числа вместо множителя «1e7» у оси."""
    value = float(num_bytes)
    for scale, unit in ((1, "Б"), (2**10, "КБ"), (2**20, "МБ")):
        if value / scale < 1024:
            return scale, unit
    return float(2**30), "ГБ"
