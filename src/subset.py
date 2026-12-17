"""Выборка из полного датасета для отладки: каждая k-я строка train.csv (профиль small).

Отладочный прогон на небольшой выборке сохраняет временную структуру полного датасета (все сутки
и часы в исходных пропорциях), но занимает минуты и мало памяти: на ней проверяют пайплайн,
модели и гиперпараметры, а полный датасет запускают уже с проверенной конфигурацией.

    python -m src.subset --source data/raw/<архив соревнования>.zip --member train.csv --every 10
    python -m src.pipeline --profile small --with-optional

Источник — zip-архив (файл соревнования или архив «Download all» с участком ``--member``) либо
обычный CSV. Результат — CSV в зоне raw профиля small; каждая k-я строка начиная с нулевой.
"""
from __future__ import annotations

import argparse
import contextlib
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .results import human_size

DTYPES = {"ip": "int64", "app": "int32", "device": "int32", "os": "int32", "channel": "int32", "is_attributed": "int8"}
CHUNK_ROWS = 2_000_000


def write_subset(source: Path, out: Path, every: int, member: str | None = None, chunk_rows: int = CHUNK_ROWS) -> dict:
    """Пишет каждую ``every``-ю строку источника в ``out`` (заголовок сохраняется); возвращает сведения о выборке."""
    if every < 1:
        raise ValueError(f"--every должен быть ≥ 1, получено {every}")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    rows = kept = 0
    started = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if zipfile.is_zipfile(source):
            archive = stack.enter_context(zipfile.ZipFile(source))
            if not member:
                raise ValueError(f"Укажите --member: в архиве {source.name} лежат файлы {archive.namelist()}")
            stream = stack.enter_context(archive.open(member))
        else:
            stream = stack.enter_context(source.open("rb"))
        with partial.open("wb") as dst:
            header = stream.readline()
            dst.write(header)  # заголовок — той же строкой, что в источнике
            columns = [name.strip() for name in header.decode("utf-8-sig").rstrip("\r\n").split(",")]
            missing = sorted(set(DTYPES) - set(columns))
            if missing:
                raise ValueError(f"У источника нет ожидаемого заголовка (нет колонок {missing}) — первая строка: {header[:200]!r}")
            # заголовок уже прочитан, поэтому читаем без него: иначе первая строка данных стала бы заголовком
            for chunk in pd.read_csv(stream, chunksize=chunk_rows, dtype=DTYPES, header=None, names=columns):
                position = np.arange(rows, rows + len(chunk))
                part = chunk[(position % every) == 0]
                part.to_csv(dst, header=False, index=False)
                rows += len(chunk)
                kept += len(part)
    partial.replace(out)
    return {
        "source": str(source),
        "member": member,
        "every": every,
        "source_rows": rows,
        "rows": kept,
        "share": round(kept / rows, 6) if rows else None,
        "bytes": out.stat().st_size,
        "seconds": round(time.perf_counter() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.subset",
        description="Выборка из полного датасета (каждая k-я строка) для отладочного прогона с профилем small.",
    )
    parser.add_argument("--source", required=True, help="zip-архив или CSV полного датасета")
    parser.add_argument("--member", help="имя файла внутри zip-архива (например train.csv)")
    parser.add_argument("--every", type=int, default=10, help="брать каждую k-ю строку (по умолчанию 10 → 10 %% датасета)")
    parser.add_argument("--out", help="куда писать (по умолчанию — зона raw профиля)")
    parser.add_argument("--profile", "-p", default="small", help="профиль конфига, из которого берётся путь к raw")
    args = parser.parse_args(argv)

    from .config import load_config
    from .storage import Store

    cfg: Config = load_config(args.profile)
    store = Store(cfg)
    out = Path(args.out) if args.out else store.local_path("raw", str(cfg.get("ingestion.file")))
    info = write_subset(Path(args.source), out, args.every, args.member)
    print(
        f"subset: {info['source_rows']:,} → {info['rows']:,} строк (каждая {args.every}-я), {human_size(info['bytes'])} "
        f"→ {out} за {info['seconds']} с"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
