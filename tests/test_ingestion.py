"""Загрузка с Kaggle: имена файлов, обработка ошибок API. Сам API заменён фейком — сеть не нужна."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import requests

from src.ingestion.kaggle import download_competition_file, run_ingest
from tests.conftest import make_cfg

COMPETITION = "talkingdata-adtracking-fraud-detection"


class _FakeApi:
    """KaggleApi, который ничего не качает: записывает вызовы и кладёт в каталог пустой zip."""

    def __init__(self, status: int | None = None):
        self.status = status
        self.calls: list[tuple] = []

    def authenticate(self):
        self.calls.append(("auth",))

    def competition_download_file(self, competition, file_name, path, quiet, force):
        self.calls.append(("file", competition, file_name))
        if self.status:
            raise _http_error(self.status)
        # большие файлы Kaggle отдаёт в zip-обёртке: запрос train.csv приходит как train.csv.zip
        (Path(path) / f"{file_name}.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)

    def competition_download_files(self, competition, path, quiet=True, force=False):
        self.calls.append(("all", competition))
        (Path(path) / f"{competition}.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} for url", response=response)


@pytest.fixture
def fake_api(monkeypatch):
    def install(status: int | None = None) -> _FakeApi:
        api = _FakeApi(status)
        module = types.SimpleNamespace(KaggleApi=lambda: api)
        monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", module)
        return api

    return install


def test_download_asks_kaggle_by_its_own_file_name(cfg, tmp_path, fake_api):
    """На Kaggle файл называется train.csv; в зону raw он ложится как train.csv.zip."""
    api = fake_api()
    assert download_competition_file(cfg, tmp_path) == tmp_path / "train.csv.zip"
    assert api.calls == [("auth",), ("file", COMPETITION, "train.csv")], "имя на Kaggle — ingestion.kaggle_file, не имя в raw"


def test_run_ingest_puts_downloaded_archive_into_raw(cfg, store, tmp_path, fake_api):
    fake_api()
    info = run_ingest(cfg, store)
    assert info["file"] == "train.csv.zip" and info["downloaded_this_run"] is True
    assert store.exists("raw", "train.csv.zip")
    assert not list(store.work_path(cfg, "kaggle").iterdir()), "из рабочего каталога файл перенесён, а не скопирован"
    assert run_ingest(cfg, store)["downloaded_this_run"] is False, "файл уже в raw — повторно не качается"


def test_download_whole_competition_archive_when_no_file_named(cfg, tmp_path, fake_api):
    cfg = make_cfg(tmp_path, {"ingestion.file": f"{COMPETITION}.zip", "ingestion.kaggle_file": None})
    api = fake_api()
    assert download_competition_file(cfg, tmp_path) == tmp_path / f"{COMPETITION}.zip"
    assert api.calls == [("auth",), ("all", COMPETITION)]


def test_download_reports_rule_acceptance_and_unknown_file(tmp_path, fake_api):
    cfg = make_cfg(tmp_path)
    fake_api(403)
    with pytest.raises(RuntimeError, match="правила соревнования"):
        download_competition_file(cfg, tmp_path)
    cfg = make_cfg(tmp_path, {"ingestion.kaggle_file": "no_such_file.csv"})
    fake_api(404)
    with pytest.raises(RuntimeError, match="ingestion.kaggle_file"):
        download_competition_file(cfg, tmp_path)
    fake_api(500)
    with pytest.raises(requests.HTTPError):
        download_competition_file(cfg, tmp_path)
