"""Схема данных TalkingData: типы колонок задаются явно.

Явная StructType вместо inferSchema нужна потому, что вывод типа на CSV объёмом ~7.5 ГБ
требует дополнительного полного прохода по файлу, а случайный сбой вывода (например,
id прочитался как строка) дал бы неверную схему на всём датасете.
"""
from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    ByteType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Колонки train.csv в исходном порядке (совпадают с заголовком файла).
RAW_COLUMNS = ["ip", "app", "device", "os", "channel", "click_time", "attributed_time", "is_attributed"]

CLICKS_SCHEMA = StructType(
    [
        StructField("ip", LongType(), nullable=False),
        StructField("app", IntegerType(), nullable=False),
        StructField("device", IntegerType(), nullable=False),
        StructField("os", IntegerType(), nullable=False),
        StructField("channel", IntegerType(), nullable=False),
        StructField("click_time", TimestampType(), nullable=False),
        StructField("attributed_time", TimestampType(), nullable=True),
        StructField("is_attributed", ByteType(), nullable=False),
    ]
)

COLUMN_DESCRIPTIONS = {
    "ip": "IP-адрес пользователя (анонимизированный id)",
    "app": "id мобильного приложения, на клик которого ведётся реклама",
    "device": "id модели устройства",
    "os": "id операционной системы",
    "channel": "id рекламного канала издателя",
    "click_time": "время клика по рекламе",
    "attributed_time": "время установки приложения; пусто, если установки не было",
    "is_attributed": "целевая переменная: клик привёл к установке приложения (1) или нет (0)",
}

# Формат меток времени в CSV TalkingData.
TIMESTAMP_FORMAT = "yyyy-MM-dd HH:mm:ss"

# Партиционирование Parquet-датасетов.
PARTITION_COLUMNS = ["click_date", "hour"]

ID_COLUMNS = ["ip", "app", "device", "os", "channel"]
TARGET = "is_attributed"

# Идентификатор строки датасета признаков: хэш ключа дедупликации (уникален после clean_dedup).
ROW_ID = "row_id"


def row_id_column():
    from pyspark.sql import functions as F

    return F.xxhash64(*ID_COLUMNS, "click_time").alias(ROW_ID)
