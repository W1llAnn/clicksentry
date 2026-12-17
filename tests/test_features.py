"""Признаки: время, window-фичи по IP, счётчики и target encoding без утечки по времени."""
from __future__ import annotations

import math
import re

import pytest

from src.features.build import (
    DIMENSIONS,
    build_feature_dataset,
    dataset_columns,
    expanding_target_encoding,
    feature_groups,
    model_features,
    run_features,
    window_seconds,
    with_ip_window_features,
    with_time_features,
)
from src.results import load_json
from src.synthetic import generate_clicks
from src.etl.io import write_partitioned_parquet
from tests.conftest import clicks_from_rows, make_clicks

SEQ = [
    {"ip": 1, "app": 10, "device": 1, "os": 1, "channel": 100, "click_time": "2017-11-07 04:00:00", "is_attributed": 0},
    {"ip": 1, "app": 10, "device": 1, "os": 1, "channel": 100, "click_time": "2017-11-07 04:00:10", "is_attributed": 0},
    {"ip": 1, "app": 11, "device": 1, "os": 1, "channel": 101, "click_time": "2017-11-07 04:01:10", "is_attributed": 1},
    {"ip": 2, "app": 10, "device": 2, "os": 2, "channel": 100, "click_time": "2017-11-08 05:30:00", "is_attributed": 0},
    {"ip": 2, "app": 12, "device": 2, "os": 2, "channel": 102, "click_time": "2017-11-08 05:00:00", "is_attributed": 0},
]


def test_time_features(spark):
    row = with_time_features(clicks_from_rows(spark, SEQ)).where("ip = 2 and minute = 30").first()
    assert row["hour"] == 5 and row["minute"] == 30 and row["second"] == 0
    assert row["day"] == 8 and row["dow"] == 4, "8 ноября 2017 — среда (воскресенье = 1)"
    assert row["sec_from_midnight"] == 5 * 3600 + 30 * 60
    angle = 2 * math.pi * 5 / 24
    assert row["hour_sin"] == pytest.approx(math.sin(angle)) and row["hour_cos"] == pytest.approx(math.cos(angle))


def test_window_features_for_ip_sequence(spark):
    rows = with_ip_window_features(clicks_from_rows(spark, SEQ), [60, 600]).where("ip = 1").orderBy("click_time").collect()
    assert [r["delta_prev_ip"] for r in rows] == [None, 10, 60]
    assert [r["delta_next_ip"] for r in rows] == [10, 60, None]
    assert [r["n_ip_60s"] for r in rows] == [1, 2, 2], "окно [t−60, t] включает границу"
    assert [r["n_ip_600s"] for r in rows] == [1, 2, 3]
    assert [r["n_ip_app"] for r in rows] == [2, 2, 1], "клики пары ip×app считаются за весь период"
    assert [r["n_ip_channel"] for r in rows] == [2, 2, 1] and all(r["n_ip_device"] == 3 for r in rows)
    assert all(r["n_ip"] == 3 for r in rows), "всего кликов IP"
    assert all(r["nuniq_app_per_ip"] == 2 and r["nuniq_channel_per_ip"] == 2 for r in rows), "разные значения у IP — точно"
    assert all(r["nuniq_device_per_ip"] == 1 for r in rows)
    other = with_ip_window_features(clicks_from_rows(spark, SEQ), [60, 600]).where("ip = 2").collect()
    assert all(r["n_ip"] == 2 and r["nuniq_app_per_ip"] == 2 for r in other)
    assert "nuniq_os_per_ip" not in other[0].asDict(), "число разных ОС у IP не входит в набор признаков"


def test_pair_counts_need_no_shuffle_by_pair_of_keys(spark, cfg):
    """Число кликов пары ip×dim считается окном в разбиении по ip: в плане нет перетасовки по паре ключей.

    Справочник groupBy(ip, dim) в реальных данных — миллионы строк: его broadcast не влезает в память
    драйвера, а shuffle-join четыре раза перетасовывал бы всю таблицу.
    """
    plan = build_feature_dataset(clicks_from_rows(spark, SEQ), cfg)._jdf.queryExecution().executedPlan().toString()
    assert re.search(r"hashpartitioning\(ip#\d+L?, \d+\)", plan), "данные разнесены по ip один раз"
    assert not re.search(r"hashpartitioning\((ip#\d+L?, (app|device|os|channel)#|(app|device|os|channel)#\d+, ip#\d+L?)", plan)


def test_ip_windows_need_one_buffer_per_sort(spark, cfg):
    """На каждую сортировку — один оператор Window: окна «вся группа» идут в том же проходе, что и окна с рамкой.

    Каждый оператор Window держит буфер группы на задачу; на полном датасете девять вложенных буферов
    заняли весь пул памяти исполнения.
    """
    frame = with_ip_window_features(clicks_from_rows(spark, SEQ), window_seconds(cfg))
    plan = frame._jdf.queryExecution().executedPlan().toString()
    assert len(re.findall(r"\bExchange ", plan)) == 1, "таблица перетасовывается один раз — по ip"
    assert len(re.findall(r"\bSort \[", plan)) == 1 + len(DIMENSIONS)
    assert len(re.findall(r"\bWindow \[", plan)) == 1 + len(DIMENSIONS)


# день 1: канал 100 — 2 установки из 4; день 2: тот же канал — 4 из 4, канал 200 — 0 из 4
TE_ROWS = [dict(ip=i, app=10, device=1, os=1, channel=100, click_time=f"2017-11-07 04:00:0{i}", is_attributed=int(i < 2)) for i in range(4)]
TE_ROWS += [dict(ip=100 + i, app=10, device=1, os=1, channel=100, click_time=f"2017-11-08 04:00:0{i}", is_attributed=1) for i in range(4)]
TE_ROWS += [dict(ip=200 + i, app=10, device=1, os=1, channel=200, click_time=f"2017-11-08 04:00:0{i}", is_attributed=0) for i in range(4)]


def test_target_encoding_uses_only_previous_days(spark):
    encoded = expanding_target_encoding(clicks_from_rows(spark, TE_ROWS), ["channel"], "is_attributed", 100.0).collect()
    assert all(r["te_channel"] is None for r in encoded if str(r["click_date"]) == "2017-11-07"), "первый день без истории"

    day2 = {int(r["channel"]): float(r["te_channel"]) for r in encoded if str(r["click_date"]) == "2017-11-08"}
    # только день 1: sum=2, count=4, prior=0.5 → (2 + 100·0.5) / (4 + 100)
    assert day2[100] == pytest.approx((2 + 50) / 104)
    # при утечке (если бы учитывался и день 2) вышло бы (6 + 50) / 108
    assert abs(day2[100] - (6 + 50) / 108) > 1e-4
    assert day2[200] == pytest.approx(0.5), "без истории у значения — глобальный prior"


def test_feature_groups_are_disjoint_and_complete(cfg):
    groups = feature_groups(cfg)
    names = [n for group in groups.values() for n in group]
    assert len(names) == len(set(names)), "признак не может попасть в две группы"
    assert model_features(cfg) == names[5:] + names[:5], "ids идут в конце списка признаков модели"
    assert set(dataset_columns(cfg)) == set(names) | {"row_id", "click_time", "is_attributed", "click_date", "hour"}


def test_build_feature_dataset_counts(spark, cfg):
    features = build_feature_dataset(clicks_from_rows(spark, SEQ), cfg)
    rows = features.collect()
    pick = lambda ip, app: next(r for r in rows if r["ip"] == ip and r["app"] == app)  # noqa: E731
    assert pick(1, 10)["n_ip"] == 3 and pick(2, 10)["n_ip"] == 2
    assert pick(1, 10)["n_app"] == 3, "приложение 10 встречается в трёх кликах"
    assert pick(1, 11)["n_app"] == 1
    assert pick(1, 10)["n_ip_app"] == 2 and pick(1, 11)["n_ip_app"] == 1
    assert pick(1, 10)["nuniq_app_per_ip"] == 2 and pick(1, 10)["nuniq_channel_per_ip"] == 2
    assert pick(1, 10)["nuniq_ip_per_app"] == 2 and pick(1, 11)["nuniq_ip_per_app"] == 1
    assert pick(1, 10)["n_channel"] == 3, "канал 100 — в трёх кликах"
    assert len({r["row_id"] for r in rows}) == len(rows), "row_id уникален по ключу дедупликации"
    assert features.columns == dataset_columns(cfg)


def test_run_features_writes_dataset_and_stats(spark, cfg, store):
    frame = generate_clicks(8_000, seed=3, duplicate_share=0)
    write_partitioned_parquet(make_clicks(spark, frame), store.spark_path("clicks"), "snappy", 4)
    info = run_features(cfg, store)

    names = model_features(cfg)
    assert info["rows"] == len(frame) and info["n_model_features"] == len(names)
    assert info["positives"] == int(frame["is_attributed"].sum())
    assert info["compression"] == "zstd" and info["parquet_bytes"] > 0
    assert info["cache"]["enabled"] and info["cache"]["speedup"] is not None
    assert {row["click_date"] for row in info["by_day"]} == {"2017-11-06", "2017-11-07", "2017-11-08", "2017-11-09"}

    dataset = spark.read.parquet(store.spark_path("features"))
    assert dataset.columns == dataset_columns(cfg)
    assert dataset.select("row_id").distinct().count() == len(frame), "row_id уникален после дедупликации"

    saved = load_json(cfg, "features.json")
    assert set(saved["features"]) == set(names)
    assert all(saved["features"][n]["description"] for n in names), "у каждого признака есть описание"
    te = saved["features"]["te_channel"]
    assert 0.08 < te["null_share"] < 0.18, "target encoding пуст только в первые неполные сутки (≈ 13 % строк)"
