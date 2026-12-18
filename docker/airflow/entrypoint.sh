#!/usr/bin/env bash
# Точка входа образа Airflow: база живёт в самом контейнере (sqlite в AIRFLOW_HOME), и в свежем
# контейнере она пустая — перед командой (standalone, dags test, …) схема переносится на актуальную
# версию. Первый аргумент — не исполняемый файл и не опция → это подкоманда airflow.
set -euo pipefail

if ! output="$(airflow db migrate 2>&1)"; then
  echo "airflow db migrate не удался:" >&2
  echo "$output" >&2
  exit 1
fi

cmd=("$@")
if [ "${cmd[0]:0:1}" = "-" ] || ! command -v "${cmd[0]}" >/dev/null 2>&1; then
  cmd=(airflow "${cmd[@]}")
fi
exec "${cmd[@]}"
