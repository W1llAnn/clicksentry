"""Чтение исходного CSV и запись партионированных Parquet-датасетов."""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ..schemas import CLICKS_SCHEMA, PARTITION_COLUMNS, TIMESTAMP_FORMAT
from ..spark import path_to_uri


def read_clicks_csv(spark: SparkSession, csv_path) -> DataFrame:
    """CSV TalkingData со явной схемой: один проход, без inferSchema."""
    return (
        spark.read.option("header", True)
        .option("mode", "PERMISSIVE")  # битые значения → null, их считает validate/clean
        .option("timestampFormat", TIMESTAMP_FORMAT)
        .schema(CLICKS_SCHEMA)
        .csv(path_to_uri(csv_path))
    )


def with_partition_columns(df: DataFrame) -> DataFrame:
    return df.withColumn("click_date", F.to_date("click_time")).withColumn("hour", F.hour("click_time"))


def read_clicks_parquet(spark: SparkSession, path: str) -> DataFrame:
    """Читает Parquet-датасет с партициями click_date/hour и приводит типы партионных колонок."""
    return (
        spark.read.parquet(path)
        .withColumn("click_date", F.col("click_date").cast("date"))
        .withColumn("hour", F.col("hour").cast("int"))
    )


def write_partitioned_parquet(df: DataFrame, path: str, compression: str, num_partitions: int) -> None:
    """Пишет Parquet с партициями click_date/hour.

    repartition по колонкам партиционирования даёт один файл на партицию: без него каждая
    задача чтения CSV пишет свой файл в каждый каталог, и на S3 получились бы тысячи мелких файлов.
    """
    (
        df.repartition(num_partitions, *PARTITION_COLUMNS)
        .write.mode("overwrite")
        .partitionBy(*PARTITION_COLUMNS)
        .option("compression", compression)
        .parquet(path)
    )
