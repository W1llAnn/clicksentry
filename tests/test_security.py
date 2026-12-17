"""Защита от утечки секретов: в файлах репозитория не должно быть токенов, ключей и паролей.

По ТЗ за токены, ключи и пароли в коде снижают оценку. Тесты обходят файлы проекта (без .git,
данных и окружений), ищут характерные следы учётных данных и проверяют, что .env не попал в git.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "venv", "data", "results", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"}
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".ipynb", ".txt", ".sql", ".ps1", ".sh", ".toml", ".cfg", ".ini", ".json"}
SECRET_FILE_NAMES = {".env", "kaggle.json", "credentials", "id_rsa", "id_ed25519"}
PLACEHOLDER_MARKERS = ("your_", "xxxx", "<", "example", "placeholder", "not-a-real", "changeme", "${", "os.environ")
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]+$")

PATTERNS = {
    "AWS access key id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Yandex Cloud access key id": re.compile(r"\bYC[A-Za-z0-9_-]{38}\b"),
    "Yandex OAuth token": re.compile(r"\by0_[A-Za-z0-9_-]{30,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "Slack token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    "private key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    "assigned secret": re.compile(
        r"(?i)(?:password|passwd|secret|token|api_key|access_key|secret_key|kaggle_key)\w*\s*[=:]\s*['\"]?([A-Za-z0-9+/=_\-]{16,})"
    ),
}


def project_files() -> list[Path]:
    """Текстовые файлы проекта; сам этот файл не сканируется — в нём лежат образцы для детектора."""
    files = []
    for path in sorted(REPO_ROOT.rglob("*")):
        relative = path.relative_to(REPO_ROOT)
        if not path.is_file() or path == Path(__file__).resolve():
            continue
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if path.suffix in TEXT_SUFFIXES or path.name == ".env.example":
            files.append(path)
    return files


def _is_placeholder(value: str) -> bool:
    """Заглушка вида your_xxx / <token> или имя переменной окружения — не секрет."""
    lowered = value.lower()
    return (
        any(marker in lowered for marker in PLACEHOLDER_MARKERS)
        or set(value) <= set("xX0*")
        or bool(ENV_NAME.match(value))
    )


def _detect(text: str) -> list[tuple[str, str]]:
    found = []
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            value = match.group(match.lastindex) if match.lastindex else match.group(0)
            # имя переменной окружения — допустимое значение только в конфиге; токен узнаваемого
            # формата (AKIA…, y0_…, gh…_) сам по себе подозрителен, каким бы ни был его регистр
            looks_like_env_name = label == "assigned secret" and bool(ENV_NAME.match(value))
            masked = set(value) <= set("xX0*")
            has_marker = any(marker in value.lower() for marker in PLACEHOLDER_MARKERS)
            if not (looks_like_env_name or masked or has_marker):
                found.append((label, match.group(0)[:60]))
    return found


def _sample(*parts: str) -> str:
    """«Настоящий» секрет для проверки детектора собирается из частей: в исходнике нет ни одного ключа целиком."""

    return "".join(parts)


def test_detector_catches_real_and_ignores_placeholders():
    real = [
        _sample("YC_SECRET_ACCESS_KEY=", "AJ3q8wXzL0pR7tY2", "mN5vB1cD4fG6hJ9k"),
        _sample("password: ", "Hunter2", "Hunter2", "Hunter2"),
        _sample("aws_access_key_id = ", "AKIA", "Q7W3E9R1", "T5Y2U8I4"),
        _sample("YC_ACCESS_KEY_ID=", "YCAJExb7QwErTyUi", "Op0aSdFgHjKlZxCvBnM3qP6t"),
        _sample("-----BEGIN RSA ", "PRIVATE KEY-----"),
        _sample("KAGGLE_KEY=", "0123456789abcdef", "0123456789abcdef"),
    ]
    for line in real:
        assert _detect(line), f"не распознан секрет: {line}"
    placeholders = [
        "KAGGLE_KEY=your_kaggle_api_key",
        "KAGGLE_USERNAME=your_kaggle_username",
        "CH_PASSWORD=your_password",
        "secret_key_env: YC_SECRET_ACCESS_KEY",
        "access_key_env: YC_ACCESS_KEY_ID",
        "Токен храните в Secrets DataSphere, а не в коде.",
    ]
    for line in placeholders:
        assert not _detect(line), f"ложное срабатывание: {line}"


def test_project_files_contain_no_secrets():
    findings = []
    files = project_files()
    assert len(files) > 10, "обход должен находить файлы проекта"
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        findings += [f"{path.relative_to(REPO_ROOT).as_posix()}: {label}: {fragment}" for label, fragment in _detect(text)]
    assert not findings, "Найдены подозрительные учётные данные:\n" + "\n".join(findings)


def test_gitignore_protects_secrets_and_data():
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for required in (".env", "data/", "*.csv", "*.parquet"):
        assert required in ignored, f".gitignore должен содержать {required!r}"


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="тесты запущены вне git-репозитория")
def test_secret_files_are_not_tracked_by_git():
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=False).stdout.split()
    assert ".env.example" in tracked, "шаблон секретов должен лежать в репозитории"
    leaked = [name for name in tracked if Path(name).name in SECRET_FILE_NAMES]
    assert not leaked, f"В git попали файлы с секретами: {leaked}"
