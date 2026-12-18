"""Сводка прогона — results/summary.md: готовые таблицы для отчёта.

Собирается из JSON, которые шаги уже записали в ``results/``. Раздел, для которого исходных данных
нет (соответствующий шаг не запускался), в сводку не попадает — сводку можно собрать после любого
набора шагов. Сами числа здесь не считаются: сводка только раскладывает их по таблицам.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from .config import Config
from .pipeline import STEPS
from .results import EXPERIMENTS, RUN_INFO, human_size, load_experiments, load_json, results_dir

if TYPE_CHECKING:
    from .storage import Store

SUMMARY = "summary.md"
MODEL_LABELS = {"baseline": "Логрегрессия (Spark MLlib)", "lgbm": "LightGBM", "lgbm_finetuned": "LightGBM + дотюнинг"}
JOURNAL_ROWS = 10  # сколько последних запусков обучения показывать в сводке
NBSP = "\u00a0"
DASH = "\u2014"  # значение отсутствует: шаг не запускался или показатель не считался


def _int(value: Any) -> str:
    return DASH if value is None else f"{int(value):,}".replace(",", NBSP)


def _num(value: Any, digits: int) -> str:
    return DASH if value is None else f"{float(value):.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    return DASH if value is None else f"{float(value):.{digits}%}"


def _size(value: Any) -> str:
    return DASH if not value else human_size(value)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    cell = lambda value: str(value).replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(map(cell, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return [*lines, ""]


def _overview(run: dict) -> list[str]:
    env, storage = run.get("environment") or {}, run.get("storage") or {}
    rows = [["Профиль конфигурации", f"`{run.get('config_profile') or DASH}`"]]
    if storage.get("backend"):
        root = f" · `{storage['root']}`" if storage.get("root") else ""
        rows.append(["Хранилище", f"`{storage['backend']}`{root}"])
    if env.get("spark"):
        rows.append(["Spark", f"{env['spark']}, режим `{env.get('spark_master') or DASH}`, задач параллельно: {_int(env.get('default_parallelism'))} (ядер на узле: {_int(env.get('cpu_count'))})"])
    if env.get("java"):
        rows.append(["Java / Python", f"{env['java']} / {env.get('python') or DASH}"])
    rows.append(["Обновлено (UTC)", run.get("updated_at") or DASH])
    return _table(["Параметр", "Значение"], rows)


def _data(steps: dict[str, dict]) -> list[str]:
    bronze = steps.get("to_parquet") or {}
    clean = steps.get("clean_dedup") or {}
    features = steps.get("build_features") or {}
    if not (bronze or clean):
        return []
    rows = []
    if bronze:
        rows += [
            ["Строк в исходном CSV", _int(bronze.get("rows"))],
            ["Размер CSV", _size(bronze.get("csv_bytes"))],
            [f"Parquet + {bronze.get('compression') or DASH} (`processed/bronze`)", _size(bronze.get("parquet_bytes"))],
            ["Сжатие CSV → Parquet", f"×{_num(bronze.get('compression_ratio'), 2)}"],
            ["Партиций / файлов в `processed/bronze`", f"{_int(len(bronze.get('partitions') or []))} / {_int(bronze.get('files'))}"],
        ]
    if clean:
        rows += [
            ["Удалено некорректных строк", f"{_int(clean.get('rows_bad'))} ({_pct(clean.get('bad_rows_ratio'))})"],
            ["Схлопнуто дубликатов", _int(clean.get("duplicates_removed"))],
            ["Строк после чистки (`processed/clicks`)", _int(clean.get("rows_out"))],
            ["Доля установок после чистки", _pct(clean.get("positive_rate"))],
        ]
    if features:
        label = f"Датасет признаков (`features/`, {features.get('compression') or DASH})"
        rows.append([label, f"{_size(features.get('parquet_bytes'))}, {_int(features.get('n_model_features'))} признаков"])
    parts = _table(["Показатель", "Значение"], rows)
    by_day = features.get("by_day") or []
    if by_day:
        parts += [
            "Распределение по суткам:", "",
            *_table(
                ["Сутки", "Строк", "Установок", "Доля установок"],
                [
                    [day["click_date"], _int(day.get("rows")), _int(day.get("positives")), _pct(_rate(day.get("positives"), day.get("rows")))]
                    for day in by_day
                ],
            ),
        ]
    return parts


def _rate(numerator: Any, denominator: Any) -> float | None:
    if not denominator:
        return None
    return float(numerator) / float(denominator)


def _storage(steps: dict[str, dict]) -> list[str]:
    parts = []
    bench = steps.get("bench_compression") or {}
    results = bench.get("results") or []
    csv = next((item for item in results if item.get("format") == "csv"), None)
    if results:
        rows = []
        for item in results:
            faster = DASH
            if csv and item is not csv and item.get("read_sec") and csv.get("read_sec"):
                faster = f"×{csv['read_sec'] / item['read_sec']:.1f}"
            label = "CSV" if item is csv else f"Parquet + {item.get('codec')}"
            rows.append([label, _size(item.get("bytes")), f"×{_num(item.get('ratio_vs_csv'), 2)}", _num(item.get("write_sec"), 1), _num(item.get("read_sec"), 1), faster])
        parts += [f"Сравнение форматов на одном фрагменте данных ({_int(bench.get('sample_rows'))} строк):", ""]
        parts += _table(["Формат", "Размер", "Сжатие к CSV", "Запись, с", "Чтение, с", "Чтение быстрее CSV"], rows)
    rows = []
    for name, label in (("clean_dedup", "клики (`clean_dedup`)"), ("build_features", "признаки (`build_features`)")):
        cache = (steps.get(name) or {}).get("cache") or {}
        if cache.get("speedup") is not None:
            rows.append(
                [
                    label,
                    f"`{cache.get('level') or DASH}`",
                    _num(cache.get("cold_scan_sec"), 1),
                    _num(cache.get("warm_scan_sec"), 1),
                    f"×{cache['speedup']:.2f}",
                ]
            )
    if rows:
        parts += ["Кеширование — один и тот же проход по датасету до кеша и после (`persist`):", ""]
        parts += _table(["Датасет", "Уровень", "Без кеша, с", "С кешем, с", "Ускорение"], rows)
    return parts


PERIOD_NAMES = {
    "train": "обучение (train)",
    "valid": "валидация (valid)",
    "test": "тест (test)",
    "new_fit": "новые данные: дотюнинг",
    "new_stop": "новые данные: early stopping",
    "new_check": "новые данные: проверка",
}
PERIODS_ORDER = ("train", "valid", "test", "new_fit", "new_stop", "new_check")
SCORED_ORDER = ("valid", "test", "new_fit", "new_stop", "new_check")


def _models(metrics: dict, lgbm: dict, baseline: dict) -> list[str]:
    if not metrics:
        return []
    test = (metrics.get("split") or {}).get("test") or {}
    span = f" ({_span(test)})" if test.get("start") else ""
    # метрики считаются на подвыборке периодов теста и «новых данных»: строк меньше, чем в самом периоде
    sampled = int(metrics.get("eval_rows") or 0) < int(test.get("rows") or 0)
    note = (
        " Тест здесь — детерминированная подвыборка периода, одна и та же для обеих моделей; размер периода целиком — в разделе 1."
        if sampled
        else ""
    )
    parts = [
        f"Тест{span}: {_int(metrics.get('eval_rows'))} строк, {_int(metrics.get('eval_positives'))} установок "
        f"({_pct(metrics.get('eval_positive_rate'))}). Тест не влиял ни на обучение, ни на отбор числа итераций.{note}",
        "",
    ]
    rows = []
    for key, label in MODEL_LABELS.items():
        model = (metrics.get("models") or {}).get(key) or {}
        best = model.get("best_f1") or {}
        if model:
            rows.append(
                [
                    label,
                    _num(model.get("roc_auc"), 4),
                    _num(model.get("pr_auc"), 4),
                    _num(model.get("logloss"), 5),
                    _num(model.get("brier_score"), 5),
                    _num(best.get("f1"), 3),
                    _num(best.get("threshold"), 4),
                ]
            )
    parts += _table(["Модель", "ROC-AUC", "PR-AUC", "LogLoss", "Brier", "Best-F1", "Порог best-F1"], rows)
    notes = []
    if lgbm:
        notes.append(
            f"LightGBM — {_int(lgbm.get('train_rows'))} строк обучения ({_int(lgbm.get('train_positives'))} установок и "
            f"{_int(lgbm.get('neg_ratio'))} негативов на каждую), {_int(lgbm.get('best_iteration'))} итераций до early stopping, "
            f"{_num(lgbm.get('train_sec'), 1)} с"
        )
    if baseline:
        notes.append(
            f"логрегрессия — {_int(baseline.get('train_rows'))} строк обучения "
            f"({_pct(baseline.get('train_sample_fraction'), 0)} train-периода), L-BFGS {_int(baseline.get('max_iter'))} итераций, "
            f"L2 = {baseline.get('reg_param', DASH)}, {_num(baseline.get('train_sec'), 1)} с"
        )
    if notes:
        parts += ["Обучение: " + "; ".join(notes) + ".", ""]
    return parts


def _span(info: dict) -> str:
    return f"{info.get('start') or 'начало данных'} – {info.get('end') or DASH}"


def _split_table(metrics: dict) -> list[str]:
    split = metrics.get("split") or {}
    if not split:
        return []
    rows = [
        [
            PERIOD_NAMES.get(period, period),
            split[period].get("role") or DASH,
            _span(split[period]),
            _int(split[period].get("rows")),
            _int(split[period].get("positives")),
            _pct(_rate(split[period].get("positives"), split[period].get("rows"))),
        ]
        for period in PERIODS_ORDER
        if split.get(period)
    ]
    return [
        "Данные упорядочены по времени и разделены на непересекающиеся периоды: модель всегда предсказывает «будущее» "
        "относительно того, на чём училась. Последние сутки играют роль будущего: их начало — тест, остаток — «новые данные», "
        "пришедшие после обучения базовой модели.",
        "",
        *_table(["Период", "Роль", "Диапазон", "Строк", "Установок", "Доля установок"], rows),
        "",
    ]


def _periods_table(metrics: dict) -> list[str]:
    periods = metrics.get("periods") or {}
    rows = []
    for period in SCORED_ORDER:
        data = periods.get(period)
        if not data:
            continue
        models = data.get("models") or {}

        def cell(model: str, key: str) -> str:
            model_metrics = models.get(model)
            return _num(model_metrics.get(key), 4) if model_metrics else DASH

        rows.append(
            [
                PERIOD_NAMES.get(period, period),
                cell("baseline", "roc_auc"),
                cell("lgbm", "roc_auc"),
                cell("lgbm", "pr_auc"),
                _num((data.get("psi_vs_test") or {}).get("lgbm"), 3),
            ]
        )
    if not rows:
        return []
    return [
        "Качество по периодам: тест и «новые данные» модель не видела при обучении; PSI — сдвиг распределения скора "
        "LightGBM относительно теста (до 0.1 — незначительный, свыше 0.25 — значительный).",
        "",
        *_table(["Период", "ROC-AUC логрегрессии", "ROC-AUC LightGBM", "PR-AUC LightGBM", "PSI"], rows),
        "",
    ]


def _finetune(info: dict) -> list[str]:
    if not info:
        return []
    if info.get("skipped"):
        return [f"Дотюнинг не выполнялся: {info['skipped']}.", ""]
    check = info.get("new_check") or {}
    rows = []
    for key, label in (("lgbm", "LightGBM (базовая)"), ("lgbm_finetuned", "LightGBM + дотюнинг")):
        model = (check.get("models") or {}).get(key)
        if model:
            rows.append([label, _num(model.get("roc_auc"), 4), _num(model.get("pr_auc"), 4), _num(model.get("logloss"), 5), _num((model.get("best_f1") or {}).get("f1"), 3)])
    delta = info.get("delta") or {}
    gain, threshold = delta.get("roc_auc"), float(info.get("min_auc_gain") or 0.0)
    if info.get("decision") == "lgbm_finetuned":
        verdict = f"прирост ROC-AUC {_signed(gain, 4)} не меньше порога {threshold}: выбрана дотюненная модель"
    else:
        verdict = f"прирост ROC-AUC {_signed(gain, 4)} меньше порога {threshold} — в пределах шума выборки, остаётся базовая модель"
    return [
        f"Базовый бустер дообучен на {_int(info.get('fit_rows'))} строках новых данных ({_int(info.get('fit_positives'))} установок): "
        f"{_trees(info.get('added_trees'))} к {_int(info.get('base_trees'))}, {_num(info.get('train_sec'), 1)} с; число деревьев "
        f"отобрано early stopping по {_int(info.get('stop_rows'))} строкам. Проверка — на {_int(check.get('rows'))} строках new_check: "
        "их не видели ни дотюнинг, ни отбор числа итераций.",
        "",
        *_table(["Модель на новых данных (проверка)", "ROC-AUC", "PR-AUC", "LogLoss", "Best-F1"], rows),
        "",
        f"Разница «дотюнинг − базовая»: ROC-AUC {_signed(delta.get('roc_auc'), 4)}, PR-AUC {_signed(delta.get('pr_auc'), 4)}, "
        f"LogLoss {_signed(delta.get('logloss'), 5)}. {verdict[0].upper() + verdict[1:]}; обе модели сохранены в `models/lgbm/`.",
        "",
    ]


def _trees(count) -> str:
    """«+1 дерево», «+2 дерева», «+5 деревьев»."""
    n = int(count or 0)
    if n % 10 == 1 and n % 100 != 11:
        form = "дерево"
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        form = "дерева"
    else:
        form = "деревьев"
    return f"+{n} {form}"


def _signed(value: Any, digits: int) -> str:
    return DASH if value is None else f"{float(value):+.{digits}f}"


def _business(metrics: dict) -> list[str]:
    cuts = metrics.get("business_cut") or {}
    if not cuts:
        return []
    models = list(cuts)
    rows = []
    for first in cuts[models[0]]:
        share = first["cut_share"]
        cells = [f"{share:.0%}"]
        for key in models:
            row = next((item for item in cuts[key] if item["cut_share"] == share), None)
            cells.append(DASH if row is None else f"{_pct(row.get('downloads_lost_share'))} ({_int(row.get('downloads_lost'))})")
        rows.append(cells)
    return [
        "Бизнес-правило «не оплачивать клики с наименьшим скором»: доля потерянных установок, в скобках — их число.",
        "",
        *_table(["Отсечено трафика", *(f"Потеряно установок — {MODEL_LABELS.get(key, key)}" for key in models)], rows),
    ]


def _marts(steps: dict[str, dict]) -> list[str]:
    marts = steps.get("build_marts") or {}
    predictions = steps.get("refresh_dashboard") or {}
    entries = list((marts.get("marts") or {}).items())
    if predictions.get("predictions"):
        entries.append(("predictions", predictions["predictions"]))
    if not entries:
        return []
    rows = []
    for name, info in entries:
        if "host" in info:
            status = "загружена в ClickHouse"
        else:
            status = f"в ClickHouse не загружена: {info.get('skipped') or DASH}"
        if info.get("fraud_threshold") is not None:
            status += f", порог фрода {info['fraud_threshold']:.6f}"
        rows.append([f"`{info.get('table') or name}`", _int(info.get("rows")), status])
    return _table(["Витрина", "Строк", "Статус"], rows)


def _experiments(rows: list[dict]) -> list[str]:
    shown = rows[-JOURNAL_ROWS:][::-1]  # новые запуски сверху
    if not shown:
        return []
    table = []
    for row in shown:
        params = json.loads(row["params"]) if row.get("params") else {}
        table.append(
            [
                (row.get("finished_at") or DASH)[:16].replace("T", " "),
                MODEL_LABELS.get(row.get("model"), row.get("model")),
                PERIOD_NAMES.get(row.get("period") or "test", row.get("period") or "test"),
                _num(_as_float(row.get("roc_auc")), 4),
                _num(_as_float(row.get("pr_auc")), 4),
                _num(_as_float(row.get("logloss")), 5),
                _num(_as_float(row.get("best_f1")), 3),
                _int(_as_float(row.get("train_rows"))),
                _num(_as_float(row.get("train_sec")), 1),
                ", ".join(f"{key}={value}" for key, value in params.items()),
            ]
        )
    return [
        f"Каждая оценка модели дописывает строку в `{EXPERIMENTS}` — запуски с разными параметрами можно сравнивать. "
        f"Показаны последние {len(shown)} из {len(rows)}.",
        "",
        *_table(
            ["Завершён (UTC)", "Модель", "Период", "ROC-AUC", "PR-AUC", "LogLoss", "Best-F1", "Строк обучения", "Обучение, с", "Параметры"],
            table,
        ),
    ]


def _as_float(value: Any) -> float | None:
    return None if value in (None, "") else float(value)


def _durations(steps: dict[str, dict]) -> list[str]:
    if not steps:
        return []
    order = [step.name for step in STEPS]
    names = sorted(steps, key=lambda name: (order.index(name) if name in order else len(order), name))
    rows = [[f"`{name}`", _num(steps[name].get("duration_sec"), 1), steps[name].get("finished_at") or DASH] for name in names]
    total = sum(float(steps[name].get("duration_sec") or 0.0) for name in names)
    return [*_table(["Шаг", "Секунд", "Завершён (UTC)"], rows), f"Сумма длительностей шагов: {_num(total, 1)} с.", ""]


def render(
    run: dict,
    steps: dict[str, dict],
    metrics: dict,
    lgbm: dict,
    baseline: dict,
    experiments: list[dict] = (),
    finetune: dict | None = None,
) -> str:
    """Текст сводки; ``steps`` — сведения о шагах (из run_info плюс ещё не записанные)."""
    sections = [
        ("Разбиение по времени", _split_table(metrics)),
        ("Данные и хранение", _data(steps) + _storage(steps)),
        ("Модели", _models(metrics, lgbm, baseline) + _periods_table(metrics)),
        ("Бизнес-эффект отсечки трафика", _business(metrics)),
        ("Дотюнинг на «новых данных»", _finetune(finetune or {})),
        ("Журнал экспериментов", _experiments(list(experiments))),
        ("Витрины", _marts(steps)),
        ("Время шагов", _durations(steps)),
    ]
    parts = ["# ClickSentry — сводка прогона", "", "Собрана из `results/*.json` по завершении шагов; таблицы можно переносить в отчёт как есть.", ""]
    parts += _overview(run)
    number = 0
    for title, body in sections:
        if body:
            number += 1
            parts += [f"## {number}. {title}", "", *body]
    return "\n".join(parts).rstrip() + "\n"


def build_summary(cfg: Config, pending: dict[str, dict] | None = None) -> str:
    """Сводка по данным, которые уже лежат в results/; ``pending`` — сведения о шаге, который ещё не записан в run_info."""
    run = load_json(cfg, RUN_INFO, default=None) or {}
    steps = {**(run.get("steps") or {}), **(pending or {})}
    return render(
        run,
        steps,
        load_json(cfg, "metrics.json") or {},
        load_json(cfg, "metrics_lgbm.json") or {},
        load_json(cfg, "metrics_baseline.json") or {},
        load_experiments(cfg),
        load_json(cfg, "finetune.json"),
    )


def finalize_run(cfg: Config, store: Store | None = None, pending: dict[str, dict] | None = None) -> str:
    """Обновляет производные файлы прогона: график времени шагов и сводку (+ их копии в models/report/).

    График рисуется шагом build_visualizations, когда последние шаги ещё не выполнены, поэтому
    его нужно перерисовать в конце запуска. Ошибки здесь не роняют уже выполненный прогон.
    """
    try:
        from .visualize import run_figure

        for name in run_figure(cfg):
            if store is not None:
                store.put_file(results_dir(cfg) / name, "models", "report", name)
    except Exception as exc:  # noqa: BLE001 — производный файл не должен ронять прогон
        print(f"summary: график времени шагов не перерисован ({type(exc).__name__}: {exc})", flush=True)
    return write_summary(cfg, store, pending)


def write_summary(cfg: Config, store: Store | None = None, pending: dict[str, dict] | None = None) -> str:
    """Пишет results/summary.md и, если передано хранилище, его копию в models/report/.

    Сводка — производный файл: если она не собралась, ронять уже выполненный прогон нельзя,
    поэтому ошибка печатается, а шаг завершается успешно. Возвращает текст (пустой — при ошибке).
    """
    try:
        text = build_summary(cfg, pending)
        path = results_dir(cfg) / SUMMARY
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        if store is not None:
            store.put_file(path, "models", "report", SUMMARY)
        return text
    except Exception as exc:  # noqa: BLE001 — см. docstring
        print(f"summary: сводка не собрана ({type(exc).__name__}: {exc})", flush=True)
        return ""
