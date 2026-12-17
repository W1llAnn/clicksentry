"""Синтетические клики в формате TalkingData — для тестов и локального прогона без Kaggle.

У данных та же схема и тот же период, что у train.csv (6 ноября 14:32 — 9 ноября 16:00 UTC), и те же
закономерности, на которых должна учиться модель: «фермовые» IP делают сотни кликов с редкими
установками, конверсия зависит от канала, приложения и устройства. Пишется архив train.csv.zip в зону
raw — дальше пайплайн работает как с настоящими данными.
"""
from __future__ import annotations

import argparse
import sys
import zipfile

import numpy as np
import pandas as pd

from .schemas import RAW_COLUMNS

START = np.datetime64("2017-11-06T14:32:00")
END = np.datetime64("2017-11-09T16:00:00")


def generate_clicks(
    rows: int,
    seed: int = 42,
    base_logit: float = -5.2,
    duplicate_share: float = 0.01,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_ips = max(100, rows // 5)

    # Активность IP: степенное распределение — большинство кликает 1–3 раза, 3 % «ферм» — сотни раз
    activity = 1 + rng.pareto(2.2, n_ips).astype(np.int64)
    farm = rng.random(n_ips) < 0.03
    activity[farm] *= rng.integers(20, 200, int(farm.sum()))
    activity = np.minimum(activity, 5000)
    ip_ids = rng.choice(np.arange(1, 2_000_000), size=n_ips, replace=False)
    owner = rng.choice(n_ips, size=rows, p=activity / activity.sum())
    clicks_per_ip = activity[owner]

    n_apps, n_channels, n_os = 60, 80, 40
    app = rng.integers(1, n_apps + 1, rows)
    channel = rng.integers(1, n_channels + 1, rows)
    device = np.where(rng.random(rows) < 0.85, 1, rng.integers(2, 300, rows))
    os_id = rng.integers(1, n_os + 1, rows)

    channel_effect = rng.normal(0.0, 1.0, n_channels + 1)[channel]
    app_effect = rng.normal(0.0, 0.5, n_apps + 1)[app]
    logit = (
        base_logit
        + 1.5 * np.log1p(3.0)
        - 1.5 * np.log1p(clicks_per_ip)
        + channel_effect
        + app_effect
        + 0.4 * (device == 1)
        - 0.6 * farm[owner]
    )
    positive = rng.random(rows) < 1.0 / (1.0 + np.exp(-logit))

    # как в train.csv TalkingData: 6 ноября 14:32 — 9 ноября 16:00 UTC (последние сутки неполные — 16 часов)
    seconds = rng.integers(0, int((END - START).astype("timedelta64[s]").astype(np.int64)), rows)
    click_time = START + seconds.astype("timedelta64[s]")
    order = np.argsort(click_time, kind="stable")
    click_time = click_time[order]
    positive = positive[order]
    attributed = np.where(positive, click_time + rng.integers(1, 900, rows).astype("timedelta64[s]"), click_time)

    frame = pd.DataFrame(
        {
            "ip": ip_ids[owner][order],
            "app": app[order],
            "device": device[order],
            "os": os_id[order],
            "channel": channel[order],
            "click_time": _format(click_time),
            "attributed_time": np.where(positive, _format(attributed), ""),
            "is_attributed": positive.astype(np.int8),
        }
    )[RAW_COLUMNS]
    if duplicate_share > 0:
        duplicates = rng.choice(len(frame), size=int(len(frame) * duplicate_share), replace=False)
        frame = pd.concat([frame, frame.iloc[duplicates]], ignore_index=True)
        frame = frame.sort_values("click_time", kind="stable").reset_index(drop=True)
    return frame


def _format(times: np.ndarray) -> np.ndarray:
    """datetime64 → 'YYYY-MM-DD HH:MM:SS' (векторно, без медленного strftime)."""
    return np.strings.replace(np.datetime_as_string(times, unit="s"), "T", " ")


def write_zip(frame_or_text, target, chunk_rows: int = 500_000, inner_name: str = "train.csv") -> None:
    """CSV внутри zip пишется потоково (Zip64) — работает и для архивов больше 4 ГБ.

    Принимает DataFrame pandas или готовый текст CSV.
    """
    import io
    from pathlib import Path

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        with archive.open(inner_name, "w", force_zip64=True) as inner:
            if isinstance(frame_or_text, str):
                inner.write(frame_or_text.encode("utf-8"))
            else:
                frame = frame_or_text
                for start in range(0, len(frame), chunk_rows):
                    buffer = io.StringIO()
                    frame.iloc[start : start + chunk_rows].to_csv(buffer, header=start == 0, index=False)
                    inner.write(buffer.getvalue().encode("utf-8"))
    tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.synthetic", description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=1_000_000, help="число кликов (до добавления дублей)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-logit", type=float, default=-5.2, help="меньше → реже установки")
    parser.add_argument("--profile", help="профиль конфига: архив уйдёт в зону raw этого профиля (local или datasphere)")
    parser.add_argument("--set", "-D", action="append", default=[], metavar="KEY=VALUE", help="переопределить ключ конфига")
    parser.add_argument("--out", help="вместо профиля: путь к файлу train.csv.zip")
    parser.add_argument("--force", action="store_true", help="перезаписать архив в raw, если файл там уже есть")
    args = parser.parse_args(argv)

    frame = generate_clicks(args.rows, args.seed, args.base_logit)
    rate = float(frame["is_attributed"].mean())
    if args.out:
        write_zip(frame, args.out)
        print(f"{args.out}: {len(frame):,} строк, доля установок {rate:.2%}")
        return 0

    from .config import load_config
    from .pipeline import parse_sets
    from .results import human_size
    from .storage import Store

    store = Store(load_config(args.profile, overrides=parse_sets(args.set)))
    configured = str(store.cfg.get("ingestion.file"))
    file_name = configured
    if not file_name.endswith(".zip"):
        # профиль держит в raw распакованный CSV (small): синтетика всегда пишется архивом под своим именем
        file_name = f"{store.cfg.get('ingestion.inner_file')}.zip"
    if store.exists("raw", file_name) and not args.force:
        raise SystemExit(f"raw/{file_name} уже существует — синтетика не перезаписывает данные в raw (перезаписать: --force)")
    local = store.work_path(store.cfg, "synthetic", file_name)
    write_zip(frame, local)
    if store.is_s3:
        store.put_file(local, "raw", file_name)
    else:
        import shutil

        target = store.local_path("raw", file_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(local), str(target))
    size = store.size_bytes("raw", file_name)
    print(f"raw/{file_name}: {len(frame):,} строк, доля установок {rate:.2%}, {human_size(size)} ({store.backend})")
    if file_name != configured:
        print(f"профиль читает raw/{configured}; для синтетики запустите пайплайн с --set ingestion.file={file_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
