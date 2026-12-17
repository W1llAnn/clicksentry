"""Оценка моделей по периодам: классификационные метрики, бизнес-эффект от отсечения трафика, кривые.

Заголовочные метрики считаются на тесте (начало последних суток датасета): эти данные не влияли
ни на обучение, ни на отбор числа итераций. Помимо теста обе модели оцениваются на валидации и на
«новых данных» — так видно, держится ли качество после обучения.

Обе модели предсказывают на одних и тех же строках (см. training.split), поэтому сравнение честное.
Метрики считаются на откалиброванных вероятностях.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score, roc_curve

from ..config import Config
from ..results import load_json, record_experiment, save_json
from ..schemas import ROW_ID, TARGET
from ..storage import Store
from .split import HEADLINE_PERIOD, HOLDOUT_PERIODS, PERIOD_LABELS

MODELS = ["baseline", "lgbm"]
SCORE_SAMPLE_ROWS = 1_000_000
FRAUD_CUT_SHARE = 0.20  # бизнес-правило: отсечь 20 % кликов с наименьшим скором
BASELINE_PARAM_KEYS = ("train_sample_fraction", "reg_param", "max_iter", "hash_features")
PSI_MODERATE, PSI_SIGNIFICANT = 0.10, 0.25  # сдвиг распределения скора: умеренный и значительный


def experiment_params(cfg: Config, model: str, training: dict) -> dict:
    """Параметры, которые меняются между запусками модели, — по ним сравниваются строки журнала."""
    if model == "baseline":
        return {key: training.get(key) for key in BASELINE_PARAM_KEYS}
    return {
        **(training.get("params") or {}),
        "neg_ratio": training.get("neg_ratio"),
        "num_boost_round": training.get("num_boost_round"),
        "early_stopping": cfg.get("lgbm.early_stopping"),
    }


def _rate(numerator: float, denominator: float) -> float | None:
    return round(float(numerator) / float(denominator), 6) if denominator else None


def confusion_at(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    predicted = s >= threshold
    positive = y == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "f1": _rate(2 * tp, 2 * tp + fp + fn),
    }


def fraud_cut_confusion(y: np.ndarray, s: np.ndarray, cut_share: float = FRAUD_CUT_SHARE) -> dict:
    """Матрица ошибок бизнес-правила «отсечь cut_share кликов с наименьшим скором».

    Фрод здесь — предсказание «не оплачивать»: отсечённый клик без установки сэкономил бюджет,
    отсечённый клик с установкой — потерянная конверсия.
    """
    cut = int(round(len(y) * float(cut_share)))
    order = np.argsort(s, kind="stable")
    is_fraud = np.zeros(len(y), dtype=bool)
    is_fraud[order[:cut]] = True
    download = y == 1
    removed_clean = int((is_fraud & ~download).sum())
    lost_downloads = int((is_fraud & download).sum())
    kept_useless = int((~is_fraud & ~download).sum())
    kept_downloads = int((~is_fraud & download).sum())
    downloads = lost_downloads + kept_downloads
    return {
        "cut_share": round(float(cut_share), 4),
        "cut_rows": cut,
        "score_threshold": float(s[order[cut - 1]]) if cut else None,
        "removed_clean": removed_clean,
        "lost_downloads": lost_downloads,
        "kept_useless": kept_useless,
        "kept_downloads": kept_downloads,
        "downloads_lost_share": _rate(lost_downloads, downloads),
        "removed_precision": _rate(removed_clean, cut),
        "traffic_cleaned_share": _rate(removed_clean, int((~download).sum())),
    }


def classification_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)
    best = int(np.argmax(f1))
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "logloss": float(log_loss(y, s, labels=[0, 1])),
        "brier_score": float(np.mean((s - y) ** 2)),
        "mean_score": float(s.mean()),
        "positive_rate": float(y.mean()),
        "at_0_5": confusion_at(y, s, 0.5),
        "best_f1": {"threshold": float(thresholds[best]) if best < len(thresholds) else 1.0, "f1": float(f1[best])},
    }


def model_metrics(y: np.ndarray, s: np.ndarray) -> dict | None:
    """Метрики модели на периоде или None, если нет строк обоих классов (тогда метрики не определены)."""
    if len(y) == 0 or y.sum() == 0 or (y == 0).sum() == 0:
        return None
    metrics = classification_metrics(y, s)
    metrics["fraud_cut"] = fraud_cut_confusion(y, s)
    return metrics


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index — сдвиг распределения скора относительно эталонного периода.

    Бакеты — квантили эталона (теста): при несравнимых объёмах выборок равные интервалы отправили бы
    почти все значения в один бакет. Пороги: 0.1 — умеренный сдвиг, 0.25 — значительный.
    """
    edges = np.unique(np.concatenate(([-np.inf], np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1], [np.inf])))
    p = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    q = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def cut_table(y: np.ndarray, s: np.ndarray, shares: list[float]) -> list[dict]:
    """Бизнес-вопрос: какую долю кликов с наименьшим скором можно отсечь и сколько установок при этом потеряем."""
    order = np.argsort(s, kind="stable")
    sorted_y = y[order].astype(np.int64)
    cumulative_positives = np.cumsum(sorted_y)
    total_positives = int(cumulative_positives[-1]) if len(sorted_y) else 0
    rows = []
    for share in shares:
        cut = int(round(len(y) * float(share)))
        lost = int(cumulative_positives[cut - 1]) if cut else 0
        rows.append(
            {
                "cut_share": round(float(share), 4),
                "cut_rows": cut,
                "score_threshold": float(s[order[cut - 1]]) if cut else None,
                "downloads_lost": lost,
                "downloads_lost_share": _rate(lost, total_positives),
                "downloads_kept_share": _rate(total_positives - lost, total_positives),
            }
        )
    return rows


def lift_curve(y: np.ndarray, s: np.ndarray, points: int = 50) -> list[list[float]]:
    """[доля отсечённого трафика, доля потерянных установок] — кривая для графика «экономия против потерь»."""
    order = np.argsort(s, kind="stable")
    cumulative_positives = np.cumsum(y[order].astype(np.int64))
    total_positives = int(cumulative_positives[-1]) if len(y) else 0
    out = []
    for k in np.linspace(0, len(y), points + 1).astype(np.int64):
        lost = int(cumulative_positives[k - 1]) if k else 0
        out.append([round(k / len(y), 4), round(lost / total_positives, 6) if total_positives else 0.0])
    return out


def calibration_table(y: np.ndarray, s: np.ndarray, bins: int = 10) -> list[dict]:
    """Предсказанная вероятность против фактической доли установок по децилям скора."""
    edges = np.quantile(s, np.linspace(0, 1, bins + 1))
    bucket = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, bins - 1)
    rows = []
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            rows.append(
                {
                    "bin": index,
                    "rows": int(mask.sum()),
                    "mean_predicted": float(s[mask].mean()),
                    "actual_rate": float(y[mask].mean()),
                }
            )
    return rows


def curve_points(y: np.ndarray, s: np.ndarray, kind: str, points: int = 300) -> list[list[float]]:
    """[x, y] кривой для графика: ROC — (FPR, TPR), PR — (recall, precision); не более points точек."""
    if kind == "roc":
        x, y_curve, _ = roc_curve(y, s)
    else:
        # sklearn отдаёт PR-кривую по убыванию recall — разворачиваем, чтобы кривая шла слева направо
        y_curve, x, _ = precision_recall_curve(y, s)
        x, y_curve = x[::-1], y_curve[::-1]
    indexes = np.unique(np.linspace(0, len(x) - 1, min(points, len(x))).astype(int))
    return [[round(float(x[i]), 6), round(float(y_curve[i]), 6)] for i in indexes]


def _read_scores(store: Store, model: str, name: str) -> pd.DataFrame:
    """Предсказания модели из models/<model>/<name>: колонка score переименована в имя модели."""
    frame = store.read_parquet("models", model, name, partitioning=None).to_pandas()
    return frame.rename(columns={"score": model})


def score_columns(frame: pd.DataFrame) -> list[str]:
    """Колонки со скорами моделей в склеенной таблице предсказаний (в порядке следования)."""
    return [c for c in frame.columns if c not in (ROW_ID, TARGET, "period")]


def merge_scores(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Склеивает предсказания моделей по row_id — все они должны были предсказывать одни и те же строки.

    Скор каждой модели лежит в колонке с её именем (так раскладывает ``_read_scores``).
    """
    names = list(frames)
    for model in names:
        if model not in frames[model].columns:
            raise ValueError(f"У предсказаний модели {model!r} нет колонки скора с этим именем: {list(frames[model].columns)}")
    suffix = lambda model: f"__{model}"  # noqa: E731  — суффиксы не пересекаются с именами моделей

    def tagged(model: str) -> pd.DataFrame:
        """Служебные колонки (метка, период) получают суффикс модели, скоры уже названы именем модели."""
        return frames[model].rename(columns={c: f"{c}{suffix(model)}" for c in (TARGET, "period") if c in frames[model].columns})

    merged = tagged(names[0])
    for model in names[1:]:
        before = len(merged)
        merged = merged.merge(tagged(model), on=ROW_ID, how="inner")
        if len(merged) != before or len(merged) != len(frames[model]):
            raise RuntimeError(
                f"Модели предсказали на разных строках ({before} и {len(frames[model])}, общих {len(merged)}) — "
                "сравнение было бы некорректным"
            )
        if not (merged[f"{TARGET}{suffix(names[0])}"] == merged[f"{TARGET}{suffix(model)}"]).all():
            raise RuntimeError(f"У моделей {names[0]} и {model} расходятся метки строк — предсказания склеены неправильно")
        periods = [f"period{suffix(m)}" for m in (names[0], model)]
        if all(c in merged.columns for c in periods) and not (merged[periods[0]] == merged[periods[1]]).all():
            raise RuntimeError(f"У моделей {names[0]} и {model} расходятся периоды строк — предсказания склеены неправильно")
    out = merged[[ROW_ID, *names]].copy()
    out[TARGET] = merged[f"{TARGET}{suffix(names[0])}"].astype(np.int8)
    if f"period{suffix(names[0])}" in merged.columns:
        out["period"] = merged[f"period{suffix(names[0])}"]
    return out


def period_metrics(frame: pd.DataFrame, reference: dict[str, np.ndarray] | None, shares: list[float]) -> dict:
    """Метрики всех моделей на одном периоде; PSI — сдвиг скора относительно reference (скоров теста)."""
    y = frame[TARGET].to_numpy(np.int8)
    models = score_columns(frame)
    scores = {model: frame[model].to_numpy(np.float64) for model in models}
    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": _rate(y.sum(), len(y)),
        "mean_score": {model: float(s.mean()) if len(s) else None for model, s in scores.items()},
        "psi_vs_test": {
            model: psi(reference[model], s) if reference is not None and model in reference and len(s) else None
            for model, s in scores.items()
        },
        "models": {model: model_metrics(y, s) for model, s in scores.items()},
        "business_cut": {
            model: cut_table(y, s, shares) for model, s in scores.items() if model_metrics(y, s) is not None
        },
    }


def run_evaluate(cfg: Config, store: Store) -> dict:
    """Шаг evaluate: метрики по периодам (заголовок — тест), кривые, бизнес-таблицы, журнал экспериментов."""
    frames = {
        "valid": merge_scores({model: _read_scores(store, model, "eval_scores") for model in MODELS}),
    }
    holdout = merge_scores({model: _read_scores(store, model, "holdout_scores") for model in MODELS})
    if "period" not in holdout.columns:
        raise RuntimeError("В models/*/holdout_scores нет колонки period: предсказания записаны старой версией шагов обучения")
    for period in HOLDOUT_PERIODS:
        part = holdout[holdout["period"] == period]
        if len(part):
            frames[period] = part
    if HEADLINE_PERIOD not in frames:
        raise RuntimeError("В тесте нет строк — метрики не имеют смысла")
    test = frames[HEADLINE_PERIOD]
    y = test[TARGET].to_numpy(np.int8)
    n = int(len(y))
    scores = {model: test[model].to_numpy(np.float64) for model in MODELS}
    shares = [float(v) for v in cfg.get("evaluate.cut_shares", [])]
    headline = period_metrics(test, None, shares)
    if any(m is None for m in headline["models"].values()):
        raise RuntimeError("В тесте нет строк обоих классов — метрики не определены")
    metrics = headline["models"]

    rng = np.random.default_rng(int(cfg.get("project.seed", 42)))
    curve_rows = int(cfg.get("evaluate.curve_rows", 2_000_000))
    curve_idx = rng.choice(n, size=min(n, curve_rows), replace=False) if n > curve_rows else np.arange(n)
    curves = {
        "roc": {model: curve_points(y[curve_idx], s[curve_idx], "roc") for model, s in scores.items()},
        "pr": {model: curve_points(y[curve_idx], s[curve_idx], "pr") for model, s in scores.items()},
    }
    aux = {
        "lift": {model: lift_curve(y, s) for model, s in scores.items()},
        "calibration": {model: calibration_table(y, s) for model, s in scores.items()},
    }
    periods = {period: period_metrics(frame, scores, shares) for period, frame in frames.items()}
    periods[HEADLINE_PERIOD]["psi_vs_test"] = {model: 0.0 for model in MODELS}
    info = {
        "eval_period": HEADLINE_PERIOD,
        "eval_rows": n,
        "eval_positives": int(y.sum()),
        "eval_positive_rate": _rate(y.sum(), n),
        "split": (load_json(cfg, "metrics_lgbm.json", default=None) or {}).get("split", {}),
        "models": metrics,
        "business_cut": headline["business_cut"],
        "periods": periods,
    }
    # выборка для графиков и витрины: тест и «новые данные» (период у каждой строки свой)
    sample = holdout[[TARGET, *MODELS, "period"]]
    if len(sample) > SCORE_SAMPLE_ROWS:
        sample = sample.iloc[np.sort(rng.choice(len(sample), size=SCORE_SAMPLE_ROWS, replace=False))]
    store.write_parquet(
        pa.Table.from_pandas(sample.reset_index(drop=True), preserve_index=False), "models", "eval", "score_sample"
    )

    save_json(cfg, "metrics.json", info)
    save_json(cfg, "curves.json", curves)
    save_json(cfg, "lift.json", {"lift": aux["lift"]})
    save_json(cfg, "calibration.json", {"calibration": aux["calibration"]})
    for period, data in info["periods"].items():  # журнал экспериментов: метрики прошлого запуска не затираются новыми
        for model in MODELS:
            if data["models"].get(model) is None:
                continue
            training = load_json(cfg, f"metrics_{model}.json", default=None) or {}
            record_experiment(cfg, model, data["models"][model], training, experiment_params(cfg, model, training), period=period)
    for model in MODELS:
        cut = metrics[model]["fraud_cut"]
        print(
            f"evaluate [{model}]: тест — ROC-AUC {metrics[model]['roc_auc']:.4f}, PR-AUC {metrics[model]['pr_auc']:.4f}, "
            f"logloss {metrics[model]['logloss']:.5f} на {n:,} строках ({int(y.sum()):,} установок); "
            f"отсечка {cut['cut_share']:.0%} трафика теряет {cut['downloads_lost_share']:.2%} установок"
        )
    print(
        "evaluate: ROC-AUC LightGBM по периодам — "
        + ", ".join(
            f"{PERIOD_LABELS[period]} {data['models']['lgbm']['roc_auc']:.4f}"
            if data["models"].get("lgbm")
            else f"{PERIOD_LABELS[period]} —"
            for period, data in info["periods"].items()
        )
    )
    return info
