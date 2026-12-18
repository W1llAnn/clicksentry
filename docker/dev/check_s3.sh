#!/usr/bin/env bash
# Сквозная проверка S3-пути на локальном эмуляторе (moto): Spark s3a, pyarrow, загрузка в raw,
# все шаги пайплайна. Запускается внутри образа clicksentry-dev — см. docker/dev/Dockerfile.
#
#   docker run --rm -v "%cd%:/repo" -w /repo clicksentry-dev bash docker/dev/check_s3.sh
set -euo pipefail

BUCKET=${BUCKET:-clicksentry-test}
ROWS=${ROWS:-20000}

pip install -q "moto[server]"
moto_server -p 5000 >/tmp/moto.log 2>&1 &
trap 'kill "$(jobs -p)" 2>/dev/null || true' EXIT  # эмулятор гасится вместе со скриптом — его можно запускать повторно
sleep 4

export YC_ACCESS_KEY_ID=testing YC_SECRET_ACCESS_KEY=testing YC_BUCKET_NAME="$BUCKET"
python - "$BUCKET" <<'EOF'
import sys
import boto3

boto3.client(
    "s3",
    endpoint_url="http://localhost:5000",
    aws_access_key_id="testing",
    aws_secret_access_key="testing",
    region_name="ru-central-1",
).create_bucket(Bucket=sys.argv[1], CreateBucketConfiguration={"LocationConstraint": "ru-central-1"})
print(f"moto: бакет {sys.argv[1]} создан")
EOF

S3_OPTS=(
  -D storage.backend=s3
  -D "storage.root=s3a://$BUCKET"
  -D storage.s3.endpoint=http://localhost:5000
  -D clickhouse.enabled=false
  -D spark.shuffle_partitions=8
  -D spark.driver_memory=4g
  -D results_dir=/tmp/results_s3
  -D ingestion.work_dir=/tmp/work_s3
  -D lgbm.num_boost_round=40
  -D lgbm.early_stopping=10
  -D baseline.max_iter=5
)

echo "== synthetic → s3://$BUCKET/raw"
python -m src.synthetic --rows "$ROWS" --profile datasphere "${S3_OPTS[@]}"
echo "== pipeline (все шаги, кроме ingest_kaggle)"
START=$SECONDS
python -m src.pipeline --profile datasphere "${S3_OPTS[@]}" --with-optional --steps refresh_dashboard --reset-run-info
echo "== итого $((SECONDS - START)) с"
# зависимости для S3 (hadoop-aws + AWS SDK) должны качаться в кеш внутри проекта,
# а не в домашний каталог контейнера, который исчезает вместе с ним
HADOOP_AWS_JAR="$(find data/work/ivy -name 'hadoop-aws-*.jar' 2>/dev/null | head -1)"
echo "== кеш зависимостей Spark: ${HADOOP_AWS_JAR:-НЕ НАЙДЕН}"
test -n "$HADOOP_AWS_JAR" || { echo "spark.jars.ivy не применился: jar-ы скачаны мимо data/work/ivy"; exit 1; }
python - "$BUCKET" <<'EOF'
import sys

import boto3

s3 = boto3.client(
    "s3",
    endpoint_url="http://localhost:5000",
    aws_access_key_id="testing",
    aws_secret_access_key="testing",
    region_name="ru-central-1",
)
objects = [
    obj
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=sys.argv[1])
    for obj in page.get("Contents", [])
]
zones: dict[str, int] = {}
for obj in objects:
    zone = obj["Key"].split("/")[0]
    zones[zone] = zones.get(zone, 0) + 1
print(f"объектов в бакете: {len(objects)}")
for zone, count in sorted(zones.items()):
    print(f"  {zone:12} {count} объектов")
assert {"raw", "processed", "features", "marts", "models"} <= set(zones), zones
report = {obj["Key"] for obj in objects}
assert {"models/report/summary.md", "models/report/figures/run_step_durations.png"} <= report, "сводка и график времени шагов не попали в models/report/"
print("models/report/: сводка и график времени шагов загружены")
EOF
