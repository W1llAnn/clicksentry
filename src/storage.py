"""Слой хранения: зоны raw / processed / features / marts / models.

Backend ``local`` — каталог на диске (локальный запуск, один узел вычислений),
backend ``s3`` — S3-совместимое объектное хранилище (Yandex Object Storage).
Для Spark путь превращается в ``s3a://...``, для остального кода (чтение Parquet,
JSON, размеры файлов, загрузка архивов) используется ``pyarrow.fs`` с теми же ключами.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from .config import Config, REPO_ROOT

# Партиции датасетов Spark: click_date=YYYY-MM-DD/hour=HH
HIVE_PARTITIONING = ds.partitioning(
    pa.schema([pa.field("click_date", pa.date32()), pa.field("hour", pa.int32())]),
    flavor="hive",
)


class MissingCredentials(RuntimeError):
    """В окружении нет ключей доступа к S3-хранилищу."""


class Store:
    """Доступ к зонам хранения через единый интерфейс для local и S3."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.backend = str(cfg.get("storage.backend", "local"))
        if self.backend not in ("local", "s3"):
            raise ValueError(f"Неизвестный storage.backend={self.backend!r}: ожидается local или s3")
        self.is_s3 = self.backend == "s3"
        self.zones = cfg.section("storage.zones")

        root = str(cfg.get("storage.root", "data"))
        if "${" in root:
            raise RuntimeError(
                f"В storage.root осталась переменная {root!r}: задайте её в окружении (.env или Secrets DataSphere)"
            )
        if self.is_s3:
            if not root.startswith("s3a://"):
                raise ValueError("Для storage.backend=s3 укажите storage.root вида s3a://<bucket>[/prefix]")
            self.bucket, _, self.prefix = root[len("s3a://"):].strip("/").partition("/")
        else:
            path = Path(root)
            self.root = path if path.is_absolute() else REPO_ROOT / path
        self._fs: pafs.FileSystem | None = None

    # ------------------------------------------------------------------ пути
    def rel(self, zone: str, *parts: str) -> str:
        """Путь внутри хранилища относительно его корня, например 'processed/clicks'."""
        return "/".join([self.zones.get(zone, zone), *parts])

    def spark_path(self, zone: str, *parts: str) -> str:
        """Путь для Spark: s3a://bucket/... или file:// URI."""
        rel = self.rel(zone, *parts)
        if self.is_s3:
            return f"s3a://{self.bucket}/{rel}"
        from .spark import path_to_uri

        return path_to_uri(self.root / rel)

    def local_path(self, zone: str, *parts: str) -> Path:
        """Локальный путь (только для backend=local)."""
        if self.is_s3:
            raise ValueError("local_path() доступен только при storage.backend=local")
        return self.root / self.rel(zone, *parts)

    def work_path(self, cfg: Config, *parts: str) -> Path:
        """Файл в локальном scratch-каталоге (data/work): туда распаковываются архивы и кешируются загрузки."""
        work_dir = Path(str(cfg.get("ingestion.work_dir", "data/work")))
        if not work_dir.is_absolute():
            work_dir = REPO_ROOT / work_dir
        return work_dir.joinpath(*parts)

    def _fs_path(self, zone: str, *parts: str) -> str:
        rel = self.rel(zone, *parts)
        return f"{self.bucket}/{rel}" if self.is_s3 else str(self.root / rel)

    # ------------------------------------------------------------------ файловая система
    @property
    def fs(self) -> pafs.FileSystem:
        if self._fs is None:
            self._fs = self._open_s3() if self.is_s3 else pafs.LocalFileSystem()
        return self._fs

    def _open_s3(self) -> pafs.S3FileSystem:
        s3 = self.cfg.section("storage.s3")
        access_key = os.environ.get(str(s3["access_key_env"]))
        secret_key = os.environ.get(str(s3["secret_key_env"]))
        if not access_key or not secret_key:
            raise MissingCredentials(
                "Нет ключей доступа к Object Storage. Задайте переменные окружения "
                f"{s3['access_key_env']} и {s3['secret_key_env']} (в .env или в Secrets DataSphere)."
            )
        endpoint = str(s3["endpoint"])
        return pafs.S3FileSystem(
            access_key=access_key,
            secret_key=secret_key,
            endpoint_override=endpoint,
            region=str(s3["region"]),
            scheme="https" if endpoint.startswith("https") else "http",
            request_timeout=120,
            connect_timeout=20,
        )

    def list_files(self, zone: str, *parts: str) -> list[tuple[str, int]]:
        """[(имя файла относительно пути, размер в байтах)]: для каталога — рекурсивно, для файла — сам файл."""
        base = self._fs_path(zone, *parts)
        info = self.fs.get_file_info([base])[0]
        if info.type == pafs.FileType.File:
            return [(Path(base).name, info.size)]
        if info.type == pafs.FileType.NotFound:
            return []
        entries = self.fs.get_file_info(pafs.FileSelector(base_dir=base, allow_not_found=True, recursive=True))
        return [
            (Path(entry.path).relative_to(base).as_posix(), entry.size)
            for entry in entries
            if entry.type == pafs.FileType.File
        ]

    def exists(self, zone: str, *parts: str) -> bool:
        info = self.fs.get_file_info([self._fs_path(zone, *parts)])[0]
        return info.type != pafs.FileType.NotFound

    def size_bytes(self, zone: str, *parts: str) -> int:
        return sum(size for _, size in self.list_files(zone, *parts))

    def delete(self, zone: str, *parts: str) -> None:
        target = self._fs_path(zone, *parts)
        info = self.fs.get_file_info([target])[0]
        if info.type == pafs.FileType.File:
            self.fs.delete_file(target)
        elif info.type != pafs.FileType.NotFound:
            self.fs.delete_dir(target)

    def put_file(self, local: Path, zone: str, *parts: str) -> None:
        """Загружает локальный файл в хранилище (для S3 — multipart-загрузка потоком)."""
        local = Path(local)
        self._put_stream(lambda: local.open("rb"), zone, *parts)

    def put_bytes(self, data: bytes, zone: str, *parts: str) -> None:
        """Записывает байты (JSON, pickle, текст модели) как объект хранилища."""
        import io

        self._put_stream(lambda: io.BytesIO(data), zone, *parts)

    def _ensure_parent(self, target: str) -> None:
        if not self.is_s3:
            Path(target).parent.mkdir(parents=True, exist_ok=True)

    def _put_stream(self, open_source, zone: str, *parts: str) -> None:
        target = self._fs_path(zone, *parts)
        if not self.is_s3:
            self._ensure_parent(target)
            with open_source() as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            return
        with open_source() as src, self.fs.open_output_stream(target) as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)

    def get_file(self, zone: str, *parts: str, dest: Path) -> Path:
        """Скачивает объект из хранилища на локальный диск (dest — путь к файлу)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = self._fs_path(zone, *parts)
        if not self.is_s3:
            shutil.copy2(source, dest)
            return dest
        with self.fs.open_input_stream(source) as src, dest.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        return dest

    # ------------------------------------------------------------------ JSON и Parquet
    def write_json(self, obj: Any, zone: str, *parts: str) -> None:
        target = self._fs_path(zone, *parts)
        self._ensure_parent(target)
        with self.fs.open_output_stream(target) as out:
            out.write(json.dumps(obj, ensure_ascii=False, indent=2, default=str).encode("utf-8"))

    def read_json(self, zone: str, *parts: str) -> Any:
        with self.fs.open_input_stream(self._fs_path(zone, *parts)) as inp:
            return json.loads(inp.read().decode("utf-8"))

    def write_parquet(self, table: pa.Table, zone: str, *parts: str, compression: str = "zstd") -> None:
        import pyarrow.parquet as pq

        target = self._fs_path(zone, *parts)
        self._ensure_parent(target)
        with self.fs.open_output_stream(target) as out:
            pq.write_table(table, out, compression=compression)

    def read_parquet(
        self,
        zone: str,
        *parts: str,
        columns: list[str] | None = None,
        filter: ds.Expression | None = None,
        partitioning: ds.Partitioning | None = HIVE_PARTITIONING,
    ) -> pa.Table:
        """Читает Parquet-датасет (в т.ч. партионированный Spark'ом) в таблицу Arrow."""
        attempts = 3 if self.is_s3 else 1
        for attempt in range(attempts):
            if self.exists(zone, *parts):
                break
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))  # object storage — eventually consistent: запись видна не сразу
        else:
            raise FileNotFoundError(
                f"В хранилище нет {self.rel(zone, *parts)!r}: сначала выполните предыдущие шаги пайплайна"
            )
        dataset = ds.dataset(
            self._fs_path(zone, *parts), filesystem=self.fs, format="parquet", partitioning=partitioning
        )
        return dataset.to_table(columns=columns, filter=filter)
