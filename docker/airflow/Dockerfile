# Airflow с зависимостями пайплайна ClickSentry: оркестратор и задачи в одном контейнере.
# Задачи DAG вызывают `python -m src.pipeline` того же образа.
#
#   docker compose -f docker/airflow/docker-compose.yml up
#   → UI на http://localhost:8080 (пароль admin печатается в логе при первом запуске)
#
# Сначала должен быть собран базовый образ: docker build -t clicksentry-dev -f docker/dev/Dockerfile .
# Точка входа (entrypoint.sh) перед командой переносит схему базы Airflow на актуальную версию.
FROM clicksentry-dev

ARG AIRFLOW_VERSION=3.4.1
ENV AIRFLOW_HOME=/opt/airflow \
    AIRFLOW__CORE__LOAD_EXAMPLES=false \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/clicksentry/dags \
    PYTHONPATH=/opt/airflow/clicksentry \
    CLICKSENTRY_REPO_DIR=/opt/airflow/clicksentry \
    SPARK_LOCAL_DIRS=/tmp/spark

RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}"

WORKDIR /opt/airflow

COPY docker/airflow/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["standalone"]
