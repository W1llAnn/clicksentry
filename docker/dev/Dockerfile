# Окружение для локального запуска пайплайна в Linux (тот же код, что идёт в DataSphere).
# Сборка:  docker build -t clicksentry-dev -f docker/dev/Dockerfile .
# Запуск:  docker run --rm -v "%cd%:/repo" -w /repo clicksentry-dev python -m src.pipeline --steps all

# База закреплена на Debian Bookworm: Spark 4.x требует Java 17 или 21, а в новых Debian нет пакета JDK 17
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# libgomp1 нужна LightGBM (OpenMP), procps — утилиты для отчёта о ресурсах узла
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 procps git \
    && ln -s /usr/lib/jvm/java-17-openjdk-* /usr/lib/jvm/java-17 \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17

WORKDIR /repo
