#!/usr/bin/env bash
# Запуск команды в Linux-контейнере с готовым окружением (Python, Java 17, Spark, LightGBM);
# репозиторий смонтирован в /repo. Образ собирается при первом запуске (~5 минут).
#
#   bash scripts/docker_run.sh python -m src.pipeline --profile local --list-steps
#   bash scripts/docker_run.sh python -m src.synthetic --rows 200000 --profile local
#   bash scripts/docker_run.sh python -m src.pipeline --profile small --with-optional   # отладка на выборке
#   bash scripts/docker_run.sh pytest tests -q
#
# На Windows работает из Git Bash (docker.exe должен быть в PATH, Docker Desktop запущен).
set -euo pipefail
cd "$(dirname "$0")/.."

# Git Bash (MSYS) при вызове docker.exe превращает аргументы вида /repo в C:/Program Files/Git/repo,
# а это пути внутри контейнера — преобразовывать их нельзя
case "$(uname -s)" in MSYS*|MINGW*) export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' ;; esac

IMAGE=${IMAGE:-clicksentry-dev}
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" -f docker/dev/Dockerfile .
fi

# Ресурсы контейнера ограничены, чтобы пайплайн не забирал всю машину. Значения по умолчанию —
# для отладки на выборке (профиль small); для полного датасета поднимите, например:
#   CPUS=8 MEMORY=16g bash scripts/docker_run.sh python -m src.pipeline --profile local
CPUS=${CPUS:-4}
MEMORY=${MEMORY:-8g}

# pwd -W отдаёт Windows-путь даже в Git Bash. Кэш зависимостей Spark для S3 (hadoop-aws, ≈1 ГБ)
# лежит в data/work/ivy репозитория (spark.ivy_dir), кэш pip — в именованном томе:
# так ни то, ни другое не скачивается заново при каждом запуске контейнера
SOURCE="$(pwd -W 2>/dev/null || pwd)"
TTY=()
if [ -t 0 ]; then TTY=(-it); fi

docker run --rm "${TTY[@]}" \
  --cpus "$CPUS" --memory "$MEMORY" \
  --mount "type=bind,source=$SOURCE,target=/repo" \
  -v clicksentry-pip-cache:/root/.cache/pip \
  -w /repo \
  -e SPARK_LOCAL_DIRS=/tmp/spark \
  -e PYTHONIOENCODING=utf-8 \
  "$IMAGE" "$@"
