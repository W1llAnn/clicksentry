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
from .training.evaluate import MODELS, PSI_MODERATE, PSI_SIGNIFICANT
from .training.split import PERIOD_LABELS, SCORED_PERIODS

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


# ---------------------------------------------------------------------------------------------- модели
def model_figures(cfg: Config, store: Store) -> list[str]:
    saved: list[str] = []
    curves = load_json(cfg, "curves.json", default=None)
    metrics = load_json(cfg, "metrics.json", default=None) or {}
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for model in MODELS:
            roc = np.array(curves["roc"][model])
            pr = np.array(curves["pr"][model])
            auc = metrics.get("models", {}).get(model, {})
            axes[0].plot(roc[:, 0], roc[:, 1], color=COLORS[model], label=f"{LABELS[model]} — AUC {auc.get('roc_auc', 0):.4f}")
            axes[1].plot(pr[:, 0], pr[:, 1], color=COLORS[model], label=f"{LABELS[model]} — AP {auc.get('pr_auc', 0):.4f}")
        axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
        axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].set_title("ROC-кривая", fontsize=11)
        # случайное ранжирование даёт precision = доле позитивов: на PR-кривой это и есть «уровень шума»
        axes[1].axhline(metrics.get("eval_positive_rate", 0), ls="--", color="grey", lw=0.8, label="случайное ранжирование")
        axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Precision-Recall", fontsize=11)
        axes[1].set_xscale("log")
        axes[0].legend(loc="lower right", fontsize=9)
        axes[1].legend(loc="upper right", fontsize=9)
        for ax in axes:
            _grid(ax)
        fig.suptitle(f"Качество ранжирования на тесте ({_int(metrics.get('eval_rows', 0))} строк)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))  # место под общий заголовок
        saved.append(_save(fig, cfg, "model_roc_pr"))

    importance_path = results_dir(cfg) / "feature_importance.csv"
    if importance_path.is_file():
        importance = pd.read_csv(importance_path).head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(importance["feature"], importance["gain_share"] * 100, color="#2b7bba")
        ax.set_xlabel("доля gain, %")
        ax.set_title("LightGBM: важность признаков (gain)", fontsize=12)
        _grid(ax)
        ax.grid(axis="x", alpha=0.3)
        saved.append(_save(fig, cfg, "model_feature_importance"))

    if store.exists("models", "eval", "score_sample"):
        from pyspark.sql import functions as F

        sample = store.read_parquet("models", "eval", "score_sample", partitioning=None).to_pandas()
        fig, ax = plt.subplots(figsize=(9, 4.4))
        bins = np.linspace(0, 1, 81)
        ax.hist(sample.loc[sample["is_attributed"] == 0, "lgbm"], bins=bins, color="#b0b0b0", label=f"без установки ({_int((sample['is_attributed'] == 0).sum())})")
        ax.hist(sample.loc[sample["is_attributed"] == 1, "lgbm"], bins=bins, color="#c44e52", label=f"установка ({_int((sample['is_attributed'] == 1).sum())})")
        ax.set_yscale("log")
        ax.set_xlabel("предсказанная вероятность установки (LightGBM)")
        ax.set_ylabel("число кликов, log")
        ax.set_title("Распределение скоров: классы разделимы даже при дисбалансе 1 к сотням", fontsize=12)
        ax.legend()
        _grid(ax)
        saved.append(_save(fig, cfg, "model_score_distribution"))

    calibration = load_json(cfg, "calibration.json", default=None)
    if calibration:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        frames = [pd.DataFrame(calibration["calibration"][model]) for model in MODELS]
        for model, frame in zip(MODELS, frames):
            ax.plot(frame["mean_predicted"], frame["actual_rate"], "o-", color=COLORS[model], label=LABELS[model])
        predicted = np.concatenate([frame["mean_predicted"].to_numpy() for frame in frames])
        rates = np.concatenate([frame["actual_rate"].to_numpy() for frame in frames])
        empty_decile = bool((rates <= 0).any())
        ax.set_xscale("log")
        if empty_decile:
            # в дециле может не быть ни одной установки, а log(0) не нарисовать — низ оси оставляем линейным
            ax.set_yscale("symlog", linthresh=1e-4)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.0e}"))
        else:
            ax.set_yscale("log")
        positive = rates[rates > 0]
        low = min(predicted.min(), positive.min()) if len(positive) else float(predicted.min())
        high = max(predicted.max(), float(rates.max()))
        ax.plot([low, high], [low, high], "--", color="grey", lw=0.8, label="идеальная калибровка")
        ax.set_xlim(low / 1.6, high * 1.6)
        ax.set_ylim(0 if empty_decile else low / 1.6, high * 1.6)
        ax.set_xlabel("предсказанная вероятность (среднее по децилю)")
        ax.set_ylabel("фактическая доля установок")
        ax.set_title("Калибровка вероятностей на децилях скора", fontsize=12)
        ax.legend(fontsize=9)
        _grid(ax)
        saved.append(_save(fig, cfg, "model_calibration"))

    lift = load_json(cfg, "lift.json", default=None)
    if lift:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for model in MODELS:
            points = np.array(lift["lift"][model])
            ax.plot(points[:, 0] * 100, points[:, 1] * 100, color=COLORS[model], label=LABELS[model])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlabel("отсечено кликов с наименьшим скором")
        ax.set_ylabel("потеряно установок")
        ax.set_title("Сколько установок теряем, фильтруя подозрительный трафик", fontsize=12)
        ax.legend()
        _grid(ax)
        saved.append(_save(fig, cfg, "model_business_curve"))

    matrix = ((metrics.get("models") or {}).get("lgbm") or {}).get("fraud_cut")
    if matrix:
        # строка — факт, столбец — решение модели; при 0.5 % позитивов порог 0.5 ничего не отсекает,
        # поэтому матрица строится для бизнес-правила «отсечь долю трафика с наименьшим скором»
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        grid = np.array(
            [[matrix["removed_clean"], matrix["kept_useless"]], [matrix["lost_downloads"], matrix["kept_downloads"]]]
        )
        norm = matplotlib.colors.LogNorm(vmin=max(1, grid[grid > 0].min()))
        shade = np.ma.filled(norm(grid), 0.0)  # насыщенность клетки — по ней выбираем цвет подписи
        ax.imshow(grid, cmap="Blues", norm=norm)
        labels = [["отсечено верно", "пропущен"], ["потеряна установка", "сохранена"]]
        for (i, j), value in np.ndenumerate(grid):
            if value:
                ax.text(j, i, f"{_int(value)}\n{labels[i][j]}", ha="center", va="center", fontsize=9,
                        color=_ink_on(plt.cm.Blues(shade[i, j])))
        share = matrix["cut_share"]
        ax.set_xticks([0, 1], ["фрод\n(не оплачивать)", "чистый\n(оплачивать)"])
        ax.set_yticks([0, 1], ["без установки", "установка"])
        ax.set_xlabel("решение модели"); ax.set_ylabel("факт")
        ax.set_title(
            f"Отсечение {share:.0%} трафика с наименьшим скором:\nпотеряно {matrix['downloads_lost_share']:.2%} установок",
            fontsize=10,
        )
        saved.append(_save(fig, cfg, "model_confusion_matrix"))

    curve = load_json(cfg, "lgbm_learning_curve.json", default=None)
    if curve and curve.get("valid_auc"):
        auc = curve["valid_auc"]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(np.arange(1, len(auc) + 1), auc, color="#2b7bba")
        best = int(np.argmax(auc)) + 1
        ax.axvline(best, color="#c44e52", ls="--", lw=1)
        # подпись привязана к углу поля, а не к точке на кривой — иначе ложится на линию
        ax.text(
            0.98, 0.06, f"лучшая итерация {best}: ROC-AUC {auc[best - 1]:.4f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="#c44e52", lw=0.8),
        )
        ax.set_xlabel("итерация бустинга"); ax.set_ylabel("ROC-AUC на валидации")
        ax.set_title("LightGBM: learning curve и early stopping", fontsize=12)
        _grid(ax)
        saved.append(_save(fig, cfg, "model_learning_curve"))
    saved += finetune_figure(cfg, metrics)
    return saved


def finetune_figure(cfg: Config, metrics: dict) -> list[str]:
    """ROC-AUC по периодам (с дотюнингом на «новых данных») и сдвиг распределения скора — PSI относительно теста."""
    periods = metrics.get("periods") or {}
    if not periods:
        return []
    finetune = load_json(cfg, "finetune.json", default=None) or {}
    order = [period for period in SCORED_PERIODS if period in periods]
    ticks = [PERIOD_LABELS[period].replace(": ", ":\n") for period in order]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))

    ax = axes[0]
    width = 0.27
    series = [("baseline", LABELS["baseline"], COLORS["baseline"], None), ("lgbm", "LightGBM (базовая)", COLORS["lgbm"], None)]
    tuned = ((finetune.get("new_check") or {}).get("models") or {}).get("lgbm_finetuned")
    if tuned and "new_check" in order:
        series.append(("lgbm_finetuned", "LightGBM + дотюнинг", "#f2a541", "new_check"))
    values: list[float] = []
    for index, (model, label, color, only) in enumerate(series):
        if only:
            bars = ax.bar(x[order.index(only)] + (index - 0.5) * width, tuned["roc_auc"], width, color=color, label=label)
            column = [tuned["roc_auc"]]
        else:
            column = [(periods[period]["models"].get(model) or {}).get("roc_auc") for period in order]
            bars = ax.bar(x + (index - 0.5) * width, [value or 0 for value in column], width, color=color, label=label)
        for bar, value in zip(bars, column):
            if value is not None:
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        values += [value for value in column if value is not None]
    low, high = min(values), max(values)
    ax.set_ylim(max(0.0, low - (0.012 if high - low < 0.02 else 0.004)), high + (0.014 if high - low < 0.02 else 0.005))
    ax.set_xticks(x, ticks, fontsize=9)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Качество по периодам: тест и «новые данные» модель не видела при обучении", fontsize=10.5)
    _grid(ax)

    ax = axes[1]
    shifts = [(periods[period].get("psi_vs_test") or {}).get("lgbm") for period in order]
    bars = ax.bar(x, [value or 0.0 for value in shifts], 0.5, color=COLORS["lgbm"])
    for bar, value in zip(bars, shifts):
        if value is not None:
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(PSI_MODERATE, ls="--", color="#f2a541", lw=1)
    ax.text(-0.45, PSI_MODERATE, "умеренный сдвиг ", va="bottom", ha="left", fontsize=8.5, color="#b7791f")
    ax.axhline(PSI_SIGNIFICANT, ls="--", color="#c44e52", lw=1)
    ax.text(-0.45, PSI_SIGNIFICANT, "значительный сдвиг ", va="bottom", ha="left", fontsize=8.5, color="#c44e52")
    ax.set_ylim(0, max([value or 0.0 for value in shifts] + [PSI_SIGNIFICANT]) * 1.25)
    ax.set_xticks(x, ticks, fontsize=9)
    ax.set_ylabel("PSI")
    ax.set_title("Сдвиг распределения скора LightGBM относительно теста (PSI)", fontsize=10.5)
    _grid(ax)
    # легенда под графиками: внутри поля она закрывала бы столбцы (ось обрезана снизу, и столбцы занимают всю высоту)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle("Держится ли качество на «новых данных» и что даёт дотюнинг", fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return [_save(fig, cfg, "model_finetune")]


def run_figure(cfg: Config) -> list[str]:
    steps = (load_json(cfg, "run_info.json", default={}) or {}).get("steps", {})
    timed = {name: s["duration_sec"] for name, s in steps.items() if isinstance(s, dict) and "duration_sec" in s}
    if not timed:
        return []
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.42 * len(timed))))
    names = list(timed)
    ax.barh(names[::-1], [timed[n] for n in names][::-1], color="#4c72b0")
    for i, name in enumerate(names[::-1]):
        ax.text(timed[name], i, f" {timed[name]:.0f} с", va="center")
    ax.set_xlabel("секунд")
    ax.set_title("Время выполнения шагов пайплайна", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    return [_save(fig, cfg, "run_step_durations")]


def _byte_scale(num_bytes: float) -> tuple[float, str]:
    """Масштаб для оси размеров (Б, КБ, МБ, ГБ): читаемые числа вместо множителя «1e7» у оси."""
    value = float(num_bytes)
    for scale, unit in ((1, "Б"), (2**10, "КБ"), (2**20, "МБ")):
        if value / scale < 1024:
            return scale, unit
    return float(2**30), "ГБ"


def run_visualize(cfg: Config, store: Store) -> dict:
    """Шаг build_visualizations: все картинки для отчёта и README."""
    figures: list[str] = []
    print("build_visualizations:")
    figures += data_figures(cfg, store, get_spark(cfg))
    figures += storage_figures(cfg, store)
    figures += model_figures(cfg, store)
    figures += run_figure(cfg)
    print(f"build_visualizations: {len(figures)} графиков → {Path(cfg.get('results_dir', 'results')) / 'figures'}")
    return {"figures": figures}
