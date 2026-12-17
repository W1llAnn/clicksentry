"""Ingestion: Kaggle → зона raw (локальный каталог или Object Storage)."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import requests

from ..config import Config
from ..results import human_size
from ..storage import Store

COMPETITION_URL = "https://www.kaggle.com/c/{competition}"


def download_competition_file(cfg: Config, dest_dir: Path) -> Path:
    """Скачивает данные соревнования через Kaggle API в ``dest_dir``; возвращает путь к скачанному файлу.

    На Kaggle файл называется ``ingestion.kaggle_file`` (train.csv), а не так, как он лежит в зоне raw:
    большие файлы сервер отдаёт в zip-обёртке, поэтому скачанный файл — train.csv.zip. Если
    ``kaggle_file`` не задан, скачивается весь архив соревнования целиком (<competition>.zip).

    Учётные данные — переменные окружения KAGGLE_USERNAME/KAGGLE_KEY (или KAGGLE_API_TOKEN),
    см. .env.example. Данные соревнования доступны только после принятия его правил на Kaggle.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    competition = str(cfg.get("ingestion.competition"))
    raw_name = str(cfg.get("ingestion.file"))
    kaggle_file = str(cfg.get("ingestion.kaggle_file") or "")
    dest_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    try:
        if kaggle_file:
            api.competition_download_file(
                competition=competition, file_name=kaggle_file, path=str(dest_dir), quiet=False, force=False
            )
        else:
            api.competition_download_files(competition, path=str(dest_dir), quiet=False)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (401, 403):
            raise RuntimeError(
                f"Kaggle вернул {status} для файла {kaggle_file or 'соревнования'}. Проверьте токен API и примите правила "
                f"соревнования: {COMPETITION_URL.format(competition=competition)}/rules"
            ) from exc
        if status == 404:
            raise RuntimeError(
                f"Kaggle не нашёл {kaggle_file!r} в соревновании {competition}: там файлы называются иначе "
                f"(имена отдаёт kaggle.api.competition_list_files). Это ключ ingestion.kaggle_file в конфиге"
            ) from exc
        raise

    expected = {raw_name, kaggle_file, f"{kaggle_file}.zip", f"{competition}.zip"} - {""}
    candidates = sorted(p for p in dest_dir.iterdir() if p.is_file() and p.name != ".DS_Store")
    for candidate in candidates:
        if candidate.name in expected:
            return candidate
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(f"После загрузки не найден {sorted(expected)} в {dest_dir}: {[p.name for p in candidates]}")


def run_ingest(cfg: Config, store: Store) -> dict:
    """Шаг ingest_kaggle: кладёт train.csv.zip в зону raw (один раз, зона неизменяемая)."""
    file_name = str(cfg.get("ingestion.file"))
    work_dir = store.work_path(cfg, "kaggle")
    local = work_dir / file_name
    downloaded = False
    if not store.exists("raw", file_name):
        if not local.is_file():
            local = download_competition_file(cfg, work_dir)
            downloaded = True
        if store.is_s3:
            store.put_file(local, "raw", file_name)
        else:
            target = store.local_path("raw", file_name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(local), str(target))
    size = store.size_bytes("raw", file_name)
    print(f"ingest: {file_name} в зоне raw, {human_size(size)}")
    return {
        "competition": str(cfg.get("ingestion.competition")),
        "file": file_name,
        "bytes": size,
        "downloaded_this_run": downloaded,
        "storage_backend": store.backend,
    }


def materialize_csv(cfg: Config, store: Store) -> Path:
    """Путь к распакованному train.csv на локальном диске.

    Spark не читает zip-архивы, поэтому архив из зоны raw распаковывается в work_dir;
    при backend=s3 архив сначала скачивается из бакета.
    """
    file_name = str(cfg.get("ingestion.file"))
    inner_file = str(cfg.get("ingestion.inner_file"))
    work_dir = store.work_path(cfg)
    work_dir.mkdir(parents=True, exist_ok=True)
    csv_path = work_dir / inner_file

    if not file_name.endswith(".zip"):
        if store.is_s3:
            return store.get_file("raw", file_name, dest=work_dir / file_name)
        return store.local_path("raw", file_name)

    if store.is_s3:
        archive = work_dir / file_name
        remote_size = next((size for _, size in store.list_files("raw", file_name)), None)
        if remote_size is None:
            raise FileNotFoundError(f"В зоне raw нет {file_name}: сначала выполните шаг ingest_kaggle")
        if not archive.is_file() or archive.stat().st_size != remote_size:
            store.get_file("raw", file_name, dest=archive)
    else:
        archive = store.local_path("raw", file_name)

    if not csv_path.is_file() or csv_path.stat().st_mtime < archive.stat().st_mtime:
        _unzip_member(archive, inner_file, csv_path)
    return csv_path


def _unzip_member(archive: Path, inner_file: str, dest: Path) -> None:
    import sys

    print(f"Распаковка {archive.name} → {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        member = inner_file if inner_file in names else next(n for n in names if Path(n).name == inner_file)
        with zf.open(member) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    tmp.replace(dest)
    print(f"Распаковано: {human_size(dest.stat().st_size)}", file=sys.stderr)
