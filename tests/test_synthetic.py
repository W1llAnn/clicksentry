"""Тесты CLI генератора синтетики: имя архива в raw и защита уже лежащих в raw данных от перезаписи."""
from __future__ import annotations

import zipfile

import pytest

from src import synthetic


def _storage(tmp_path):
    return ["--set", f"storage.root={tmp_path / 'data'}", "--set", f"ingestion.work_dir={tmp_path / 'work'}"]


def test_archive_keeps_its_own_name_when_profile_reads_plain_csv(tmp_path, capsys):
    assert synthetic.main(["--rows", "500", "--set", "ingestion.file=train.csv", *_storage(tmp_path)]) == 0
    raw = tmp_path / "data" / "raw"
    assert [path.name for path in raw.iterdir()] == ["train.csv.zip"]
    with zipfile.ZipFile(raw / "train.csv.zip") as archive:
        assert archive.namelist() == ["train.csv"]
    assert "--set ingestion.file=train.csv.zip" in capsys.readouterr().out


def test_existing_file_in_raw_is_not_overwritten_without_force(tmp_path):
    args = ["--rows", "500", *_storage(tmp_path)]
    assert synthetic.main(args) == 0
    target = tmp_path / "data" / "raw" / "train.csv.zip"
    written = target.stat().st_mtime_ns

    with pytest.raises(SystemExit, match="--force"):
        synthetic.main(args)
    assert target.stat().st_mtime_ns == written

    assert synthetic.main([*args, "--force"]) == 0
    assert target.stat().st_mtime_ns != written
