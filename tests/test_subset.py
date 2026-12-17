"""Выборка из датасета для отладки: каждая k-я строка, заголовок и порядок строк сохраняются."""
from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from src.subset import write_subset
from tests.conftest import make_cfg

HEADER = "ip,app,device,os,channel,click_time,attributed_time,is_attributed"
LINES = [HEADER] + [f"{i},10,1,1,100,2017-11-07 04:00:{i % 60:02d},,{i % 2}" for i in range(1, 25)]


def _zip(tmp_path, member="train.csv"):
    path = tmp_path / "competition.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("sample_submission.csv", "click_id,is_attributed\n")
        archive.writestr(member, "\n".join(LINES) + "\n")
    return path


def test_subset_keeps_every_k_row_with_header(tmp_path):
    out = tmp_path / "small" / "raw" / "train.csv"
    info = write_subset(_zip(tmp_path), out, every=4, member="train.csv", chunk_rows=5)  # 5 строк в чанке — границы чанков задеты
    rows = pd.read_csv(out)
    assert (info["source_rows"], info["rows"], info["share"]) == (24, 6, 0.25)
    assert list(rows.columns) == HEADER.split(",")
    assert rows["ip"].tolist() == [1, 5, 9, 13, 17, 21], "строки 0, 4, 8, … в исходном порядке"
    assert rows["is_attributed"].tolist() == [1, 1, 1, 1, 1, 1]
    assert not out.with_name("train.csv.partial").exists(), "временный файл заменён результатом"


def test_subset_reads_plain_csv_and_needs_member_for_archive(tmp_path):
    plain = tmp_path / "train.csv"
    plain.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    info = write_subset(plain, tmp_path / "out" / "train.csv", every=10)
    assert (info["source_rows"], info["rows"]) == (24, 3)
    with pytest.raises(ValueError, match="--member"):
        write_subset(_zip(tmp_path), tmp_path / "x.csv", every=10)
    with pytest.raises(ValueError, match="every"):
        write_subset(plain, tmp_path / "y.csv", every=0)


def test_subset_cli_writes_into_raw_of_small_profile(tmp_path, monkeypatch, capsys):
    from src import subset

    cfg = make_cfg(tmp_path, {"storage.root": str(tmp_path / "data_small"), "ingestion.file": "train.csv"})
    monkeypatch.setattr("src.config.load_config", lambda *args, **kwargs: cfg)
    assert subset.main(["--source", str(_zip(tmp_path)), "--member", "train.csv", "--every", "3"]) == 0
    assert (tmp_path / "data_small" / "raw" / "train.csv").is_file()
    assert "24 → 8 строк" in capsys.readouterr().out
