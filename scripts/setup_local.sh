#!/usr/bin/env bash
# Локальное окружение: venv + зависимости. Java 17/21 должна быть установлена в системе.
#   bash scripts/setup_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

if ! command -v java >/dev/null 2>&1 && [ -z "${JAVA_HOME:-}" ]; then
  echo "Внимание: Spark нужна Java 17 или 21." >&2
  echo "  Ubuntu/Debian: sudo apt-get install -y openjdk-17-jre-headless" >&2
  echo "  macOS:         brew install openjdk@17" >&2
fi
echo "Готово. Список шагов:  .venv/bin/python -m src.pipeline --profile local --list-steps"
echo "        Полный прогон: .venv/bin/python -m src.pipeline --profile local --steps all"
