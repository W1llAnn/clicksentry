"""Подключение к Managed ClickHouse и загрузка витрин (clickhouse-connect, HTTPS)."""
from __future__ import annotations

import os
import re

from ..config import Config
from ..storage import Store
from .spec import TABLES, mart_dtypes

IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _identifier(value: str) -> str:
    if not IDENTIFIER.match(value):
        raise ValueError(f"Недопустимый идентификатор ClickHouse: {value!r}")
    return value


def connection_params(cfg: Config) -> dict:
    """Параметры подключения: хост, порт и учётка берутся из переменных окружения (см. .env.example)."""
    ch = cfg.section("clickhouse")
    params = {}
    for param, key, default in (
        ("host", "host_env", None),
        ("port", "port_env", "8443"),
        ("username", "user_env", None),
        ("password", "password_env", None),
    ):
        value = os.environ.get(str(ch[key]))
        if value is None and default is None:
            raise RuntimeError(
                f"Не задана переменная окружения {ch[key]} — подключение к ClickHouse невозможно "
                "(задайте её в .env или в Secrets DataSphere, либо выключите clickhouse.enabled)."
            )
        params[param] = value if value is not None else default
    params["port"] = int(params["port"])
    params["secure"] = bool(ch.get("secure", True))
    params["database"] = _identifier(str(ch["database"]))
    return params


def table_name(cfg: Config, name: str) -> str:
    return _identifier(str(cfg.get(f"clickhouse.marts.{name}") or f"mart_{name}"))


def get_client(cfg: Config):
    import clickhouse_connect

    params = connection_params(cfg)
    database = params.pop("database")
    client = clickhouse_connect.get_client(**params, connect_timeout=30, send_receive_timeout=600)
    client.command(f"CREATE DATABASE IF NOT EXISTS {database}")
    client.database = database
    return client


def ensure_tables(client, cfg: Config, names: list[str]) -> None:
    for name in names:
        database, table = client.database, table_name(cfg, name)
        client.command(f"CREATE TABLE IF NOT EXISTS {database}.{table} {TABLES[name].strip()}")


def load_marts(cfg: Config, store: Store, names: list[str]) -> dict[str, dict]:
    """Загружает Parquet-витрины из стейджинга в ClickHouse; при отключённом ClickHouse возвращает причину."""
    result: dict[str, dict] = {}
    if not bool(cfg.get("clickhouse.enabled", True)):
        return {name: {"skipped": "clickhouse.enabled=false"} for name in names}
    try:
        params = connection_params(cfg)
    except RuntimeError as exc:
        return {name: {"skipped": str(exc)} for name in names}

    client = get_client(cfg)
    ensure_tables(client, cfg, names)
    for name in names:
        frame = store.read_parquet("marts", name, partitioning=None).to_pandas()
        # insert_df строг к типам: int32 в UInt8 или date-объекты в Date он не приводит сам
        frame = frame.astype(mart_dtypes(name))
        table = table_name(cfg, name)
        client.command(f"TRUNCATE TABLE {params['database']}.{table}")
        if len(frame):
            client.insert_df(table, frame, database=params["database"])
        result[name] = {"table": f"{params['database']}.{table}", "rows": int(len(frame)), "host": params["host"]}
    return result
