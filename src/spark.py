"""SparkSession проекта: один узел (local[*]) или кластер; локальный диск или S3 через s3a.

Код одинаков для локального запуска и для Yandex DataSphere — меняется только профиль
конфигурации (spark.master, storage.backend). Ключи Object Storage берутся из переменных
окружения и никогда не попадают в файлы репозитория.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from .config import Config, REPO_ROOT

# AWS SDK v1: нужен hadoop-aws веток 3.0–3.3 (в 3.4+ S3A работает на SDK v2 и тянет его сам)
AWS_SDK_V1_BUNDLE = "com.amazonaws:aws-java-sdk-bundle:1.12.262"
FIRST_HADOOP_WITH_SDK_V2 = (3, 4, 0)

_session = None


def _java_exe() -> str:
    return "java.exe" if os.name == "nt" else "java"


def ensure_java() -> str:
    """Проверяет, что Spark найдёт Java 17/21, и возвращает JAVA_HOME ('' — если java берётся из PATH)."""
    java_home = os.environ.get("JAVA_HOME", "")
    if java_home and Path(java_home, "bin", _java_exe()).is_file():
        return java_home
    if shutil.which("java"):
        return ""
    raise RuntimeError(
        "Для Spark нужна Java 17 или 21. Установите JDK и задайте JAVA_HOME "
        "(машинно-зависимая настройка — в .env, не в конфиге)."
    )


def check_windows_paths(java_home: str) -> None:
    """На Windows pyspark запускает JVM через spark-submit.cmd: кириллица и пробелы в путях его ломают."""
    if os.name != "nt":
        return
    import pyspark

    paths = {"каталог pyspark": os.path.dirname(os.path.abspath(pyspark.__file__))}
    if java_home:
        paths["JAVA_HOME"] = java_home
    for label, path in paths.items():
        if not path.isascii() or " " in path:
            raise RuntimeError(
                f"{label} содержит кириллицу или пробелы: {path}. Перенесите venv и Java "
                "в путь только из латиницы или запустите пайплайн в Docker (docker/dev/Dockerfile)."
            )


def hadoop_version() -> str:
    """Версия Hadoop, с которым собран установленный pyspark (hadoop-aws должен совпадать с ней)."""
    import pyspark

    jars = Path(pyspark.__file__).parent / "jars"
    for jar in jars.glob("hadoop-client-api-*.jar"):
        return jar.name.removeprefix("hadoop-client-api-").removesuffix(".jar")
    raise RuntimeError(f"Не удалось определить версию Hadoop в {jars}")


def s3_jars(cfg: Config) -> str:
    """Maven-координаты jar-ов для доступа к S3: hadoop-aws под версию Hadoop (+ AWS SDK v1 для Hadoop < 3.4)."""
    custom = cfg.get("storage.s3.jars") or []
    if custom:
        return ",".join(str(jar) for jar in custom)
    version = tuple(int(part) for part in hadoop_version().split(".")[:3])
    jars = [f"org.apache.hadoop:hadoop-aws:{hadoop_version()}"]
    if version < FIRST_HADOOP_WITH_SDK_V2:
        jars.append(AWS_SDK_V1_BUNDLE)
    return ",".join(jars)


def _s3a_options(cfg: Config) -> dict[str, str]:
    s3 = cfg.section("storage.s3")
    access_key = os.environ.get(s3["access_key_env"])
    secret_key = os.environ.get(s3["secret_key_env"])
    if not access_key or not secret_key:
        raise RuntimeError(
            "Нет ключей Object Storage. Задайте переменные окружения "
            f"{s3['access_key_env']} и {s3['secret_key_env']} (в .env или в Secrets DataSphere)."
        )
    endpoint = str(s3["endpoint"])
    return {
        "spark.hadoop.fs.s3a.endpoint": endpoint,
        "spark.hadoop.fs.s3a.access.key": access_key,
        "spark.hadoop.fs.s3a.secret.key": secret_key,
        "spark.hadoop.fs.s3a.path.style.access": "true",
        "spark.hadoop.fs.s3a.connection.ssl.enabled": "true" if endpoint.startswith("https") else "false",
        "spark.hadoop.fs.s3a.endpoint.region": str(s3["region"]),
        # явный провайдер — иначе S3A ищет IAM-роли и на кастомном endpoint уходите в таймауты
        "spark.hadoop.fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        "spark.hadoop.fs.s3a.connection.maximum": "200",
        "spark.hadoop.fs.s3a.threads.max": "64",
        "spark.hadoop.fs.s3a.impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",
    }


def ivy_dir(cfg: Config) -> str | None:
    """Каталог кеша зависимостей spark.jars.packages (hadoop-aws с AWS SDK, ≈1 ГБ) или None.

    Без явного пути Spark кладёт кеш в домашний каталог вида ~/.ivy2.<версия Ivy>: в контейнере
    он исчезает вместе с контейнером, и зависимости скачиваются заново при каждом запуске.
    """
    value = str(cfg.get("spark.ivy_dir") or "").strip()
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path.as_posix()


def get_spark(cfg: Config, rebuild: bool = False):
    """Возвращает SparkSession (создаётся при первом вызове и переиспользуется во всех шагах)."""
    global _session
    if _session is not None and not rebuild:
        return _session
    if _session is not None:
        _session.stop()
        _session = None

    java_home = ensure_java()
    check_windows_paths(java_home)
    from pyspark.sql import SparkSession

    sp = cfg.section("spark")
    builder = (
        SparkSession.builder.master(str(sp["master"]))
        .appName(str(sp["app_name"]))
        .config("spark.driver.memory", str(sp["driver_memory"]))
        .config("spark.driver.maxResultSize", str(sp["max_result_size"]))
        .config("spark.sql.session.timeZone", str(sp["timezone"]))
        .config("spark.sql.shuffle.partitions", str(int(sp["shuffle_partitions"])))
        .config("spark.sql.adaptive.enabled", "true")
        # parallelismFirst (по умолчанию true) заставляет AQE сливать партиции примерно до числа ядер, не глядя
        # на advisoryPartitionSizeInBytes: на 185 млн строк выходило по 10–15 млн строк на задачу
        .config("spark.sql.adaptive.coalescePartitions.parallelismFirst", "false")
        .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", str(sp.get("advisory_partition_size") or "64MB"))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.autoBroadcastJoinThreshold", str(sp["auto_broadcast_threshold"]))
        .config("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2")
        .config("spark.ui.enabled", "true" if sp.get("ui", True) else "false")
    )
    if sp.get("page_size"):
        # страница памяти Tungsten: каждый буфер окна, broadcast-join и хэш-карта занимают страницу целиком,
        # поэтому на малой куче страницу уменьшают (в шаге признаков ~20 таких join'ов)
        builder = builder.config("spark.buffer.pageSize", str(sp["page_size"]))
    if cfg.get("storage.backend") == "s3":
        builder = builder.config("spark.jars.packages", s3_jars(cfg))
        cache = ivy_dir(cfg)
        if cache:
            builder = builder.config("spark.jars.ivy", cache)
        for key, value in _s3a_options(cfg).items():
            builder = builder.config(key, value)
    for key, value in (sp.get("extra") or {}).items():
        builder = builder.config(key, str(value))

    _session = builder.getOrCreate()
    _session.sparkContext.setLogLevel("WARN")
    return _session


def stop_spark() -> None:
    global _session
    if _session is not None:
        _session.stop()
        _session = None


def path_to_uri(path: str | Path) -> str:
    """Локальный путь → file:// URI, понятный Spark/Hadoop на любой ОС."""
    return Path(path).resolve().as_uri()
