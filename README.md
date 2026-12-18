# ClickSentry ⚑

**Детекция фродового рекламного трафика на больших данных.**
Итоговый проект по дисциплине «Автоматизация машинного обучения — 2».

> «Каждый клик под надзором»

Пайплайн целиком описан кодом: `python -m src.pipeline --profile datasphere --steps all` скачивает данные,
кладёт их в Object Storage, строит признаки в Spark, обучает две модели, дотюнивает LightGBM на «новых данных»,
считает метрики по периодам и графики, загружает витрины в ClickHouse. Тот же код без изменений работает
локально и в Yandex DataSphere.

| | |
|---|---|
| Данные | [TalkingData AdTracking Fraud Detection](https://www.kaggle.com/c/talkingdata-adtracking-fraud-detection): ≈185 млн кликов, ≈3 суток |
| Хранение | Yandex Object Storage (Parquet) + Managed ClickHouse (витрины) |
| Обработка | Apache Spark 4 (PySpark): ETL, признаки, витрины |
| Модели | Spark MLlib (логрегрессия, бейзлайн) и LightGBM (финальная; дотюнинг на новых данных) |
| Оркестрация | CLI-пайплайн и Airflow DAG из одного реестра шагов |
| Проверка | 99 тестов `pytest`, сквозной прогон на S3-эмуляторе |

---

## 1. Бизнес-задача

TalkingData — крупнейшая мобильная аналитическая платформа Китая (≈3 млрд кликов в день).
Рекламодатель платит за клики, которые приводят к установке приложения; остальной трафик
(боты, кликфармы, случайные касания) — фрод, за который платить не нужно.

**Задача ML.** По признакам клика (`ip, app, device, os, channel, click_time`) предсказать,
приведёт ли он к установке (`is_attributed`). Сильный дисбаланс классов (≈0.2 % позитивов),
основная метрика — **ROC-AUC**, дополнительно PR-AUC.

**Как модель приносит пользу.** Скор модели — это вероятность того, что клик «человеческий».
Клики с наименьшим скором можно не оплачивать. Бизнес-метрика пайплайна: *какую долю установок мы
теряем, если отсечь N % трафика с наименьшим скором* (таблица `business_cut` в `results/metrics.json`,
график `model_business_curve.png`).

## 2. Данные

| Параметр | Значение |
|---|---|
| Источник | Kaggle, соревнование TalkingData AdTracking Fraud Detection |
| Объём | train ≈185 млн строк (184 903 890, ≈7.5 ГБ CSV) · test ≈19 млн строк (в проекте не используется) |
| Период | ≈3 суток: 6 ноября 2017 14:32 — 9 ноября 2017 16:00 (UTC); первые и последние сутки неполные |
| Способ получения | Kaggle API по токену → зона `raw/` хранилища (шаг `ingest_kaggle`); можно положить скачанный вручную архив в `raw/` |

| Колонка | Тип в схеме | Смысл |
|---|---|---|
| `ip` | bigint | IP-адрес пользователя (анонимизированный id) |
| `app` | int | id мобильного приложения |
| `device` | int | id модели устройства |
| `os` | int | id операционной системы |
| `channel` | int | id рекламного канала |
| `click_time` | timestamp | время клика |
| `attributed_time` | timestamp (nullable) | время установки; пусто, если установки не было |
| `is_attributed` | tinyint | целевая переменная: клик привёл к установке (1) или нет (0) |

**Почему это большие данные и почему Spark.** 7.5 ГБ CSV не помещаются в память обычного ноутбука
целиком, а задаче нужны *групповые* преобразования по `ip` с миллионами уникальных значений:
счётчики кликов, интервалы до соседнего клика того же IP, число уникальных приложений у канала.
Каждое из них — это перетасовка (shuffle) сотен миллионов строк. pandas с такой задачей справляется
только через ручное разбиение на части; Spark выполняет те же преобразования как DAG распределённых
операций и масштабируется от одного узла до кластера сменой одного параметра (`spark.master`).

## 3. Архитектура

![Архитектура](docs/img/architecture.png)

```
Kaggle (train.csv.zip)
      │ kaggle API
      ▼
Object Storage  /raw ──► Spark: to_parquet (bronze) ──► clean_dedup (clicks) ──► build_features
                                                                        │                 │
                                                                        ▼                 ▼
                                                                  build_marts      train_baseline · train_lgbm ─► finetune_lgbm
                                                                        │                 │                        │
                                                                        ▼                 ▼                        │
                                                               Managed ClickHouse      evaluate ◄─────────────────┘
                                                                        │                 │
                                                                        ▼                 ▼
                                                                  DataLens        export_artifacts → refresh_dashboard
```

**Об одном узле вычислений.** Проект выполняется на **одном узле**: Spark работает в режиме
`local[*]` (драйвер и исполнитель в одном процессе) — и на локальной машине, и в проекте DataSphere.
Это указано и в конфиге (`spark.master: local[*]`), и в артефактах прогона
(`results/run_info.json → environment.spark_master`). Схема выше показывает логическую
распределённую архитектуру: код не содержит ничего, что привязано к одному узлу, — на кластере
меняется только `spark.master`.

**DAG пайплайна** (тот же граф — в Airflow):

![DAG пайплайна](docs/img/pipeline_dag.png)

DAG рисуется из реестра шагов `src/pipeline.py` (`python -m src.diagrams`), поэтому картинка,
CLI и Airflow всегда описывают один и тот же граф.

## 4. Хранение данных

Используются две системы, у каждой своя роль.

### 4.1. Object Storage — основное хранилище данных

| Зона | Формат | Что лежит | Кто пишет / читает |
|---|---|---|---|
| `raw/` | CSV в zip-архиве | исходный файл соревнования, не меняется | `ingest_kaggle` → `to_parquet` |
| `processed/bronze/` | Parquet + Snappy, партиции `click_date/hour` | те же строки, что в CSV, с явной схемой | `to_parquet` → `clean_dedup` |
| `processed/clicks/` | Parquet + Snappy, партиции `click_date/hour` | очищенные и дедуплицированные клики | `clean_dedup` → признаки, витрины |
| `features/` | Parquet + ZSTD, партиция `click_date` | датасет признаков (38 признаков + target) | `build_features` → обучение |
| `marts/` | Parquet | стейджинг витрин перед загрузкой в ClickHouse | `build_marts` → ClickHouse |
| `models/` | модель LightGBM (базовая и дотюненная), пайплайн Spark ML, предсказания, JSON, PNG | артефакты и всё для отчёта | шаги обучения → отчёт |

**Почему Object Storage.** Это S3-совместимое объектное хранилище: Spark читает и пишет его напрямую
через коннектор `s3a`, платить нужно только за данные, а не за работающий сервис, и оно не требует
поддержки кластера. Зависимости коннектора (`hadoop-aws` и AWS SDK, ≈1 ГБ) скачиваются при первом
запуске в кеш `data/work/ivy` (`spark.ivy_dir`) и переиспользуются. Хранилище же служит обменником
между шагами: каждый шаг читает зону, записанную предыдущим, поэтому шаги можно перезапускать
по отдельности и выполнять на разных узлах.

**Оптимизация хранения.**

| Приём | Что даёт |
|---|---|
| CSV → Parquet | колоночный формат, чтение только нужных колонок, типы фиксируются схемой |
| Snappy для `processed/`, ZSTD для `features/` | Snappy быстрее при записи и чтении, ZSTD сжимает сильнее — для самого широкого датасета |
| Партиции `click_date/hour` | отсечение сканов: условия периодов записаны через колонки партиций — обучение читает только свои сутки, оценка и дашборд — последние |
| Один файл на партицию (`repartition` перед записью) | нет тысяч мелких файлов, медленных на S3 |
| Явная схема вместо `inferSchema` | нет второго прохода по 7.5 ГБ для вывода типов |
| `attributed_time` не попадает в признаки | колонка, из которой читается ответ, не хранится в датасете модели |

Замеры по конкретному прогону (размер CSV и Parquet, сжатие, сравнение кодеков) пайплайн кладёт в
`results/run_info.json` и `results/compression_benchmark.json`.

### 4.2. Managed ClickHouse — витрины для дашборда

ClickHouse — колоночная СУБД: агрегаты по миллионам строк для дашборда считаются за доли секунды,
тогда как держать для этого работающий кластер Spark дорого. Витрины — небольшие агрегаты, поэтому
загрузка идёт из Parquet-стейджинга через `clickhouse-connect` (`insert_df`), ключи подключения —
только из переменных окружения.

| Витрина | Гранулярность | Что показывает |
|---|---|---|
| `mart_hourly_clicks` | дата, час | клики, установки, конверсия |
| `mart_hour_funnel` | дата, час | клики → уникальные IP → уникальные приложения → установки |
| `mart_channel_rate` | канал | клики, установки, конверсия, число приложений |
| `mart_device_os` | устройство, ОС | клики, установки, конверсия |
| `mart_top_ip` | IP (топ-1000 по кликам) | кандидаты в кликфармы: активность, конверсия, первый и последний клик |
| `mart_predictions` | клик | период (тест / новые данные), предсказания обеих моделей и дотюненной, признак «отсечён как фрод» |

Таблицы — `MergeTree`: `ORDER BY` под запросы дашборда; `PARTITION BY` по месяцу у часовых витрин
и по дням у предсказаний (справочные витрины без партиций). DDL — в `src/marts/spec.py`, схема чартов
DataLens — в [docs/dashboard.md](docs/dashboard.md).

### 4.3. Схема ETL-пайплайна со всеми сервисами

```
1. ingest_kaggle      Kaggle API ─────────────► Object Storage /raw
2. validate_schema    Object Storage /raw ───► Spark (заголовок, схема, качество)
3. to_parquet         Object Storage /raw ───► Spark ──► /processed/bronze (Parquet + Snappy)
4. clean_dedup        /processed/bronze ─────► Spark ──► /processed/clicks
5. build_features     /processed/clicks ─────► Spark ──► /features (Parquet + ZSTD)
6. build_marts        /processed/clicks ─────► Spark ──► /marts ──► Managed ClickHouse ──► DataLens
7. train_baseline     /features ─────────────► Spark MLlib ──► /models/baseline
8. train_lgbm         /features ─────────────► LightGBM ─────► /models/lgbm
9. finetune_lgbm      /features + /models/lgbm ─► LightGBM (init_model) ──► /models/lgbm/finetuned
10. evaluate          /models/* ─────────────► метрики по периодам, кривые ──► results/
11. build_visualizations  results/, /marts ──► PNG ──► results/figures/
12. export_artifacts  results/ ──────────────► Object Storage /models/report
13. refresh_dashboard /features + /models ───► Spark ──► /marts/predictions ──► ClickHouse
```

Оркестрация: CLI (`python -m src.pipeline`) или Airflow (`dags/fraud_pipeline_dag.py`).

## 5. Обработка данных

Стратегия: исходный CSV читается ровно один раз и сразу переводится в колоночный формат; дальше все
шаги читают только Parquet, а повторно используемые датасеты кешируются.

### 5.1. Определение схемы

Схема задаётся явно (`src/schemas.py`) — без `inferSchema`, который потребовал бы дополнительного
прохода по всему файлу:

```python
CLICKS_SCHEMA = StructType([
    StructField("ip",             LongType(),      nullable=False),
    StructField("app",            IntegerType(),   nullable=False),
    StructField("device",         IntegerType(),   nullable=False),
    StructField("os",             IntegerType(),   nullable=False),
    StructField("channel",        IntegerType(),   nullable=False),
    StructField("click_time",     TimestampType(), nullable=False),
    StructField("attributed_time", TimestampType(), nullable=True),
    StructField("is_attributed",  ByteType(),      nullable=False),
])
```

Шаг `validate_schema` проверяет заголовок, разбор типов и долю проблемных строк в начале файла:
если она выше 1 % — формат прочитался неверно, и пайплайн останавливается (`DataQualityError`).

### 5.2. Изменение типа файлов

CSV → Parquet (`src/etl/clean.py: run_to_parquet`). В `run_info.json` попадают размер исходного CSV,
размер Parquet и коэффициент сжатия; картинка — `results/figures/storage_csv_vs_parquet.png`.
После конвертации распакованный CSV удаляется (данные теперь в Parquet, архив остаётся в `raw/`),
поэтому пик занятого диска приходится на этот шаг.

### 5.3. Сжатие данных

Отдельный шаг `bench_compression` записывает один и тот же кусок данных в CSV и в Parquet с четырьмя
кодеками (`none, snappy, gzip, zstd`) и меряет размер и время полного прохода с агрегатом.
Результат — `results/compression_benchmark.json`, картинка — `storage_codecs.png`. Для `processed/`
выбран Snappy (скорость), для `features/` — ZSTD (степень сжатия).

### 5.4. Партиционирование

Датасеты записываются партиями `click_date=YYYY-MM-DD/hour=HH`. Перед записью выполняется
`repartition(n, "click_date", "hour")`, поэтому на партицию приходится один файл, а не по файлу
от каждой задачи чтения CSV. Профиль партиций (строки и байты на каждую) — в `run_info.json`,
картинка — `storage_partitions.png`.

### 5.5. Кеширование

Датасет кликов нужен нескольким агрегатам подряд, поэтому перед ними вызывается
`persist(MEMORY_AND_DISK)`. Пайплайн дважды выполняет один и тот же проход — до кеша и после —
и записывает оба времени и ускорение в `run_info.json` (`cache.speedup`), картинка — `cache_speedup.png`.

### 5.6. Чистка и дедупликация (`clean_dedup`)

- строки без времени клика, с пропусками или отрицательными id, с target вне {0, 1} — удаляются;
- `attributed_time` раньше `click_time` — противоречие, время установки обнуляется;
- дубликаты по `(ip, app, device, os, channel, click_time)` схлопываются; если метки дублей
  расходятся, остаётся позитив.

Все счётчики (сколько строк удалено и почему) — в `results/data_quality.json`.

### 5.7. DAG

Порядок шагов и зависимости заданы один раз — в `STEPS` (`src/pipeline.py`), с топологической
сортировкой в `select_steps()`. Оттуда же строятся картинка DAG и задачи Airflow, а тест
`test_airflow_dag_matches_step_registry` сверяет, что граф Airflow совпадает с реестром.

## 6. Признаки

Все признаки считаются в Spark (`src/features/build.py`), 38 столбцов на вход модели:

| Группа | Признаки | Как считаются |
|---|---|---|
| Время (8) | `hour, minute, second, day, dow, sec_from_midnight, hour_sin, hour_cos` | из `click_time` |
| Счётчики по измерению (4) | `n_app, n_device, n_os, n_channel` | `groupBy().count()` + broadcast-join: справочник из сотен строк транслируется на факт |
| Счётчики по IP (5) | `n_ip, n_ip_app, n_ip_device, n_ip_os, n_ip_channel` | window-функции `count` в разбиении по IP: один shuffle на все признаки IP, без join'а с большим справочником |
| Уникальность (7) | `nuniq_ip_per_*`, `nuniq_app/channel/device_per_ip` | по IP — точно: «первый клик пары IP × значение», сумма по IP (окна); по измерению — `approx_count_distinct` (rsd 0.01) + broadcast |
| Окно по IP (4) | `delta_prev_ip, delta_next_ip, n_ip_60s, n_ip_600s` | window-функции: `lag/lead` и `count` с фреймом RANGE — в том же разбиении по IP |
| Target encoding (5) | `te_app, te_channel, te_device, te_os, te_app_channel` | доля установок по **прошлым** суткам, со сглаживанием |

**Почему признаки IP считаются окнами.** Два «естественных» способа на реальных данных ломают память.
Справочник `groupBy(ip, channel)` — миллионы строк (3,5 млн на 10 % выборки): его broadcast не помещается
в память драйвера, а shuffle-join перетасовывал бы всю таблицу ещё четыре раза. А агрегат
`groupBy(ip).agg(approx_count_distinct(…))` держит в каждой задаче хэш-карту на сотни тысяч IP с эскизами
HyperLogLog++ — на куче 4 ГБ это заканчивается `OutOfMemoryError`. Кластеризация по `ip` покрывает и ключи
`(ip, app)`, `(ip, channel)` и т. д., поэтому после единственного shuffle по IP остаются только сортировки,
которые при нехватке памяти сливаются на диск, а число разных значений у IP получается точно: у первого по
времени клика пары ставится флаг, сумма флагов по IP — искомое число. Это проверено тестом
`test_pair_counts_need_no_shuffle_by_pair_of_keys`.

Окна с одинаковыми ключом и порядком (например, «число кликов пары» и `row_number` по времени в той же
паре) объявляются одним вызовом, и Spark выполняет их одним оператором — на каждую сортировку приходится
один буфер группы на задачу, а не два. Каждый буфер занимает память исполнения, и на полном датасете девять
вложенных буферов на задачу заняли весь пул; это проверено тестом `test_ip_windows_need_one_buffer_per_sort`.

**Защита от утечки.** Данные упорядочены по времени и разделены на непересекающиеся периоды — модель
всегда предсказывает «будущее» относительно того, на чём училась. Последние сутки играют роль будущего:
их начало — отложенный тест, остаток — клики, которые «пришли» уже после обучения базовой модели.

| Период | Какие строки | Роль |
|---|---|---|
| `train` | все сутки до валидации | обучение базовых моделей |
| `valid` | предыдущие сутки (`split.valid_days`) | early stopping, отбор числа итераций |
| `test` | первые часы последних суток (`split.test_hours`) | **метрики для отчёта**: эти данные не влияли ни на обучение, ни на отбор итераций |
| `new_fit` | следующие часы (`split.new_fit_hours`) | «новые данные» — дотюнинг |
| `new_stop` | следующий час (`split.new_stop_hours`) | early stopping при дотюнинге |
| `new_check` | остаток последних суток | проверка качества после дотюнинга |

Границы считаются из самих данных (`time_split`). Target encoding для суток `d` считает статистики
только по суткам раньше `d` (расширяющееся окно); в первые сутки истории нет, там стоит `null`, который
LightGBM обрабатывает сам. Это проверено тестом `test_target_encoding_uses_only_previous_days`,
порядок и полнота разбиения — тестом `test_time_split_is_ordered_and_covers_every_row`.

## 7. Обучение моделей

### 7.1. Бейзлайн — Spark MLlib (распределённо)

`LogisticRegression` (L-BFGS) в `Pipeline`: `FeatureHasher` (id → 2¹⁸ бакетов) → `SQLTransformer`
(`log1p` для счётчиков и интервалов) → `VectorAssembler` → `StandardScaler` **только числового
блока** → `VectorAssembler` → логрегрессия с L2. Модель сохраняется целиком (`models/baseline/
spark_pipeline`) и применяется методом `transform` к валидации, тесту и «новым данным» — на одних
и тех же строках, что и LightGBM.

Две настройки важны, и обе найдены на прогоне: масштабировать хэши one-hot нельзя (у них крошечный
std, и редкие id получают огромный вес), а без L2 (`reg_param: 0.01`) модель переобучается на
редких значениях `ip`. По умолчанию бейзлайн обучается на 10 % строк train-периода
(`baseline.sample_fraction`), параметр поднимается до 1.0 на узлах с 32+ ГБ памяти.

### 7.2. Финальная модель — LightGBM

Градиентный бустинг над деревьями решений (leaf-wise рост, до 1000 итераций, early stopping 50,
`num_leaves=63`). Обучается на выборке «все позитивы + 20 негативов на позитив» (`lgbm.neg_ratio`),
признаки `app, device, os, channel` подаются как категориальные. После negative sampling вероятности
пересчитываются обратно к исходному распределению (`recalibrate` в `src/training/split.py`) — без этого
logloss и пороги были бы смещены. Модель сохраняется в `models/lgbm/model.txt` и `booster.pkl`.

**Отбор строк для оценки.** Обе модели оцениваются на одних и тех же строках: детерминированная подвыборка
по бакету `row_id` (`evaluation_bucket_filter`) — не более `evaluate.max_rows` строк на тест и «новые данные»
вместе и столько же отдельно на валидации. Метрики моделей сравнимы между собой и воспроизводимы от запуска
к запуску; на полном датасете в подвыборку попадает около 19 % строк каждого из этих периодов.

### 7.3. Дотюнинг на «новых данных» (`finetune_lgbm`)

После обучения базовой модели «приходят» новые клики — остаток последних суток. Схема повторяет
train/valid/test внутри этого периода:

1. базовый бустер дообучается на `new_fit` (`lgb.train` с `init_model` — продолжает уже обученные деревья,
   а не начинает с нуля; до `finetune.num_boost_round` итераций);
2. число добавленных деревьев отбирается early stopping по `new_stop`;
3. качество сравнивается на `new_check` — эти строки не видел ни дотюнинг, ни отбор итераций, и это те же
   строки, на которых базовая модель предсказывала в шаге `train_lgbm`.

Решение принимает код по разнице ROC-AUC на `new_check` (`finetune.json → decision`): дотюненная модель
заменяет базовую, только если ROC-AUC вырос минимум на `finetune.min_auc_gain` (0,002) — меньший прирост
лежит в пределах шума выборки, и замена модели не оправдана. Дополнительно считается **PSI** (Population
Stability Index) — сдвиг распределения скора относительно теста: до 0,10 незначительный, выше 0,25 —
значительный сдвиг, модель нужно переобучать. Итог — `results/finetune.json` и график `model_finetune.png`.

### 7.4. Пайплайн анализа и его автоматизированные элементы

| Элемент | Где | Что автоматизировано |
|---|---|---|
| Создание сессии Spark | `src/spark.py: get_spark` | сессия с настройками профиля, подключение S3 (`hadoop-aws` под версию Hadoop), ключи из окружения |
| Подключение ClickHouse | `src/marts/clickhouse.py` | клиент HTTPS, `CREATE TABLE IF NOT EXISTS`, TRUNCATE + вставка витрин |
| Разбиение train/valid/test + «новые данные» | `src/training/split.py` | по времени, границы и число строк по периодам считаются из данных |
| Отбор строк для оценки | `evaluation_bucket_filter` | детерминированная подвыборка по бакету `row_id` — обе модели оцениваются на одних строках |
| Обучение | `train_baseline`, `train_lgbm` | early stopping, лог кривой обучения, важности признаков |
| Подбор гиперпараметров | `src/training/sweep.py` (`python -m src.training.sweep`) | перебор `lgbm.sweep` на выборке в одном процессе; каждая конфигурация — строка журнала экспериментов, лучшая — в `results/sweep.json` |
| Дотюнинг на новых данных | `finetune_lgbm` | продолжение бустера, early stopping на новых данных, решение по ROC-AUC на отложенных строках, PSI |
| Оценка | `run_evaluate` | ROC-AUC, PR-AUC, logloss, Brier, матрица ошибок, калибровка, бизнес-таблица отсечки — на тесте и по каждому периоду |
| Графики | `src/visualize.py` | 18 PNG в `results/figures/` |
| Сводка для отчёта | `src/summary.py` | `results/summary.md`: таблицы разбиения, данных и хранения, кодеков, кеша, метрик, дотюнинга и времени шагов — собираются из JSON прогона |
| Трекинг экспериментов | `src/results.py: record_experiment` | каждая оценка модели дописывает строку в `results/experiments.csv` (с периодом) — метрики прошлых запусков не затираются |
| Оркестрация | `src/pipeline.py`, `dags/` | реестр шагов, замер времени каждого шага, `run_info.json` |
| Воспроизводимость | `requirements.txt`, `configs/` | зафиксированные версии, фиксированный `seed` |

Используемые библиотеки: `pyspark 4.3`, `lightgbm 4.7`, `pyarrow`, `pandas`, `scikit-learn`,
`clickhouse-connect`, `kaggle`, `matplotlib`, `python-dotenv`.

### 7.5. Метрики

Числа последнего прогона: `results/metrics.json` (заголовочные метрики на тесте, затем по каждому
периоду — `periods`), `results/metrics_baseline.json`, `results/metrics_lgbm.json`,
`results/finetune.json` (дотюнинг); время шагов — в `results/run_info.json`; журнал запусков обучения
(метрики, параметры и период каждого запуска) — в `results/experiments.csv`. Те же числа, разложенные
по готовым таблицам (разбиение по времени, данные и хранение, кодеки, кеш, метрики, бизнес-отсечка,
дотюнинг, журнал экспериментов, время шагов), — в `results/summary.md`.

## 8. Результаты

Числа полного прогона на 185 млн строк (6 CPU, см. §9.3). Тест — 9 ноября 2017 00:00–06:00; метрики
считаются на детерминированной подвыборке периода (3 878 722 строк, 10 065 установок) — одной и той же
для обеих моделей.

| Модель | ROC-AUC | PR-AUC | LogLoss |
|---|---|---|---|
| Логрегрессия (Spark MLlib) | 0.9491 | 0.4458 | 0.00938 |
| LightGBM | 0.9707 | 0.6772 | 0.00638 |

- **Бизнес-эффект:** если не оплачивать 20 % кликов с наименьшим скором, теряется 0,36 % установок
  (у бейзлайна 0,96 %); при отсечении 50 % — 1,42 % против 3,13 %.
- **Устойчивость по времени:** ROC-AUC LightGBM 0,9646–0,9767 на валидации, тесте и «новых данных»;
  PSI распределения скора относительно теста не выше 0,106.
- **Дотюнинг на «новых данных»:** +45 деревьев, прирост ROC-AUC +0,0007 — ниже порога 0,002, поэтому
  остаётся базовая модель.
- **Важность признаков:** target encoding пары «приложение × канал» (37 % gain), канал (21 %), приложение (18 %).
- **Время:** сумма шагов 60 минут, из них признаки 18, бейзлайн 21, LightGBM 7.

Графики появляются в `results/figures/` после шага `build_visualizations`:

| График | Файл |
|---|---|
| Клики по часам, конверсия по часам | `data_clicks_by_hour.png`, `data_download_rate_by_hour.png` |
| Топ-15 каналов, устройства и ОС, активность IP | `data_channel.png`, `data_device_os.png`, `data_ip_activity.png` |
| CSV против Parquet, кодеки, партиции, кеширование | `storage_csv_vs_parquet.png`, `storage_codecs.png`, `storage_partitions.png`, `cache_speedup.png` |
| ROC и PR-кривые на тесте, важности признаков, распределение скора | `model_roc_pr.png`, `model_feature_importance.png`, `model_score_distribution.png` |
| Калибровка, бизнес-кривая «экономия против потерь», матрица ошибок, learning curve | `model_calibration.png`, `model_business_curve.png`, `model_confusion_matrix.png`, `model_learning_curve.png` |
| Дотюнинг: ROC-AUC по периодам и PSI относительно теста | `model_finetune.png` |
| Время шагов пайплайна | `run_step_durations.png` |

`results/summary.md` — те же числа таблицами для отчёта: разбиение по времени (строки и установки по
каждому периоду), данные и хранение, кодеки, кеш, метрики на тесте, бизнес-отсечка, дотюнинг на новых
данных, журнал экспериментов, время шагов.

## 9. Воспроизведение

### 9.1. Что нужно

- **Локально (Docker, рекомендуется):** Docker. Образ `docker/dev/Dockerfile` содержит Python 3.12,
  Java 17, Spark и LightGBM.
- **Локально (без Docker):** Python 3.11+, Java 17 или 21, `pip install -r requirements.txt`
  (`scripts/setup_local.sh`).
- **На Windows** Spark запускает JVM через `spark-submit.cmd`, который ломается на кириллице в пути
  и требует сторонний `winutils.exe`, — поэтому запускайте в Docker (`scripts/docker_run.sh`).
- **В облаке:** каталог в облаке `urfu-ml-automation-2026`, проект DataSphere, бакет Object Storage
  и (для дашборда) кластер Managed ClickHouse. Секреты — в Secrets проекта.

Секреты в репозитории не хранятся: код читает их из переменных окружения (`.env` или Secrets
DataSphere), шаблон — `.env.example`. Тест `tests/test_security.py` проверяет, что в файлах проекта
нет токенов, ключей и паролей.

### 9.2. Быстрый старт на синтетических данных (5 минут, без Kaggle)

```bash
docker build -t clicksentry-dev -f docker/dev/Dockerfile .
bash scripts/docker_run.sh python -m src.synthetic --rows 300000 --profile local
bash scripts/docker_run.sh python -m src.pipeline --profile local --with-optional \
     --steps validate_schema,refresh_dashboard
```

`src.synthetic` пишет в `raw/` архив с кликами той же схемы и с теми же закономерностями, что и в
реальных данных, — пайплайн идёт по всем шагам, кроме загрузки с Kaggle. Уже лежащий в `raw/` файл
синтетика не перезаписывает: для повторной генерации добавьте `--force`.

### 9.3. Локально на реальных данных

Полный датасет — 185 млн строк. Дорогой прогон имеет смысл начинать, когда всё уже проверено на
дешёвом, поэтому порядок такой: **сначала выборка, потом полный объём**.

**Шаг 1 — отладочный прогон на 10 % данных (профиль `small`: 4 ядра, драйвер 4 ГБ, ≈10 минут).**
Выборка — каждая 10-я строка `train.csv` (18,5 млн строк): сохраняет все сутки и часы в исходных
пропорциях. Она лежит отдельно от полного датасета, её результаты — в `results_small/`.

```bash
# архив соревнования уже лежит в data/raw/ (скачан вручную кнопкой «Download all» или по токену)
bash scripts/docker_run.sh python -m src.subset \
     --source data/raw/<имя архива>.zip --member train.csv --every 10
bash scripts/docker_run.sh python -m src.pipeline --profile small --with-optional --reset-run-info
# подобрать гиперпараметры LightGBM: базовая конфигурация и lgbm.sweep (по одному изменению), ≈5 минут
bash scripts/docker_run.sh python -m src.training.sweep --profile small
```

Перебор идёт только по валидации — тест и «новые данные» в подборе не участвуют, иначе итоговые метрики
оказались бы завышены. Найденные значения переносят в `lgbm.params` профиля вручную. На выборке проверяют
пайплайн и гиперпараметры; метрики выборки ниже метрик полного датасета (каждый десятый клик разрежает
счётчики и пары IP), поэтому в отчёт идут числа полного прогона.

Различия между конфигурациями получаются небольшими, и их нужно сравнивать с собственным шумом обучения.
Тот же перебор с другими seed показывает разброс одной конфигурации только от случайности
(`bagging_fraction`, `feature_fraction`, early stopping):

```bash
bash scripts/docker_run.sh python -m src.training.sweep --profile small \
     --set results_dir=results_small/seed_check --set 'lgbm.sweep=[{seed: 1}, {seed: 2}, {seed: 3}, {seed: 4}, {seed: 5}]'
```

На выборке 10 % у базовой конфигурации это разброс 0.0005 по ROC-AUC (лучшие конфигурации перебора
опережают её на 0.0004–0.0010), до 0.03 по PR-AUC и число итераций early stopping от 37 до 68. Изменение
меньше этого разброса переносить в `lgbm.params` нет смысла: ранжирование конфигураций не воспроизводится
от раунда к раунду.

**Шаг 2 — полный прогон (185 млн строк).**

Память на двух частях нужна по-разному: шаги Spark — это куча JVM, а LightGBM и оценка — память процесса
Python. Поэтому прогон состоит из двух запусков; первый делает всё до бейзлайна включительно.

```bash
cp .env.example .env            # заполнить KAGGLE_USERNAME / KAGGLE_KEY (если архив ещё не скачан)
# архив скачан вручную — его имя передаётся в конфиг; без этого шаг ingest_kaggle скачает train.csv сам
# 1) ETL, признаки, витрины, бейзлайн — куча JVM 12 ГБ; зависимости до ingest_kaggle подтянутся сами
CPUS=6 MEMORY=20g bash scripts/docker_run.sh python -m src.pipeline --profile local --reset-run-info --with-optional \
     --set ingestion.file=talkingdata-adtracking-fraud-detection.zip --set spark.driver_memory=12g \
     --steps bench_compression,build_marts,train_baseline
# 2) LightGBM, оценка, дотюнинг, графики — куча JVM 6 ГБ, остальная память остаётся Python
CPUS=6 MEMORY=20g bash scripts/docker_run.sh python -m src.pipeline --profile local --exact \
     --set ingestion.file=talkingdata-adtracking-fraud-detection.zip --set spark.driver_memory=6g \
     --set spark.max_result_size=8g \
     --steps train_lgbm,evaluate,finetune_lgbm,build_visualizations,export_artifacts,refresh_dashboard
```

`scripts/docker_run.sh` ограничивает контейнер (`CPUS`, `MEMORY`; по умолчанию 4 и 8g), чтобы пайплайн
не забирал всю машину. Данные и артефакты — в `data/` (после прогона ≈11 ГБ; до шага `to_parquet` ещё
≈7 ГБ занимает распакованный CSV), результаты — в `results/`. Замеры полного прогона: сумма шагов
60 минут; пик памяти контейнера 19,3 ГБ в первом запуске (процесс JVM занимает в полтора раза больше
кучи) и 13,7 ГБ во втором. Контейнер 20 ГБ выбран впритык — другие контейнеры Docker на время прогона
нужно остановить.

**Память на полном объёме.** Три настройки в `configs/default.yaml`, без которых шаг признаков на
185 млн строк не проходит. `spark.shuffle_partitions` (2048) вместе с `advisory_partition_size` (16m) и
выключенным `coalescePartitions.parallelismFirst` (`src/spark.py`): иначе AQE сливает партиции примерно
до числа ядер, и одна задача сортирует 10–15 млн строк. `page_size` (8m): каждый буфер окна, сортировщик
и хэш-карта занимают страницу целиком. `spark.driver.extraJavaOptions` (`-XX:G1HeapRegionSize=32m`): без
него страница Tungsten — «огромный» объект для G1 с мелкими регионами; на суточном объёме (62 млн строк)
выделение страниц трижды заканчивалось `Java heap space`, с ним — ни разу. На выборке 10 % ничего из этого
не проявляется: группы IP и партиции там в десять раз меньше, поэтому полный объём нельзя выверять только
на выборке.

### 9.4. Yandex DataSphere + Object Storage + ClickHouse

1. **Бакет.** Object Storage → создать бакет (имя глобально уникальное), например `clicksentry-<фамилия>`.
2. **Ключи.** Сервисный аккаунт с ролью `storage.editor` → создать статический ключ доступа
   (Access key ID и Secret key).
3. **Секреты проекта.** В проекте DataSphere создать Secrets с именами из `.env.example`:
   `KAGGLE_USERNAME`, `KAGGLE_KEY`, `YC_ACCESS_KEY_ID`, `YC_SECRET_ACCESS_KEY`, `YC_BUCKET_NAME`.
4. **Запуск.** Подключить репозиторий к проекту (или загрузить в него файлы) и открыть
   `notebooks/clicksentry_datasphere.ipynb` — он ставит зависимости и Java и запускает шаги по очереди.
   То же самое в терминале проекта:
   ```bash
   git clone https://github.com/W1llAnn/clicksentry && cd clicksentry && pip install -r requirements.txt
   python -m src.pipeline --profile datasphere --with-optional
   ```
5. **ClickHouse.** Создать кластер Managed ClickHouse, завести пользователя `dashboard_ro`,
   добавить его хост и учётку в Secrets (`CH_HOST`, `CH_PORT`, `CH_USER`, `CH_PASSWORD`) — шаги
   `build_marts` и `refresh_dashboard` загрузят витрины. Без кластера: `--set clickhouse.enabled=false`.
6. **DataLens.** Подключение к ClickHouse и чарты — по [docs/dashboard.md](docs/dashboard.md).

Перед загрузкой данных на Kaggle нужно принять правила соревнования, иначе API вернёт 403.

Ресурсы: берите узел с 32 ГБ памяти. В профиле задан драйвер с 8 ГБ (`spark.driver_memory=8g`);
если на полном объёме шаг обучения упадёт по памяти, уменьшите `baseline.sample_fraction`
(доля строк train для бейзлайна) и `lgbm.eval_sample_rows`. Сумма шагов полного прогона локально
на 6 CPU — 60 минут; в DataSphere время зависит от узла, точное время каждого шага пайплайн запишет
в `results/run_info.json`.
Диск: пик приходится на шаг `to_parquet` — архив (≈1.1 ГБ при загрузке одного `train.csv.zip` через API;
≈2 ГБ, если скачан весь архив соревнования кнопкой «Download all») и распакованный CSV (≈7.5 ГБ; после
конвертации CSV удаляется, остаются Parquet и промежуточные данные Spark) — ориентируйтесь на
25–35 ГБ. Если в каталоге проекта мало места, укажите `ingestion.work_dir` и `spark.local.dir`
на локальном диске узла.

### 9.5. Airflow

```bash
docker compose -f docker/airflow/docker-compose.yml up            # UI: http://localhost:8080
docker compose -f docker/airflow/docker-compose.yml run --rm airflow airflow dags test clicksentry_fraud_pipeline
```

DAG `clicksentry_fraud_pipeline` строится из реестра шагов; каждая задача вызывает ту же команду
`python -m src.pipeline --steps <шаг> --exact`, что и ручной запуск. Настройки — переменными
окружения (`CLICKSENTRY_PROFILE`, `CLICKSENTRY_EXTRA_ARGS`, …), список — в шапке `dags/fraud_pipeline_dag.py`.
Контейнер ограничен так же, как `scripts/docker_run.sh` (4 CPU, 8 ГБ), а задачи по умолчанию работают
с профилем `local` — это синтетика из §9.2; для выборки задайте `-e CLICKSENTRY_PROFILE=small` в команде
`run`. Полный датасет запускайте через `docker_run.sh` с поднятыми лимитами.

В конце вывода `dags test` Airflow 3 может напечатать трейсбек `Exception closing connection … aiosqlite`:
это он закрывает SQLite-соединение при выходе. На результат запуска он не влияет — смотрите
`state=success` у DagRun и код возврата команды.

### 9.6. Тесты

```bash
bash scripts/docker_run.sh pytest tests -q          # 99 тестов, ≈4 минуты
bash scripts/docker_run.sh bash docker/dev/check_s3.sh   # сквозной прогон всего пайплайна на S3-эмуляторе
```

Проверка S3-пути (`Spark s3a` + `pyarrow`) идёт на локальном эмуляторе [moto](https://github.com/getmoto/moto):
пайплайн отрабатывает от архива в `raw/` до артефактов в `models/`, ничего не скачивая с Kaggle.

## 10. Структура репозитория

```
clicksentry/
├── README.md                      # этот файл
├── requirements.txt               # зафиксированные версии зависимостей
├── .env.example                   # шаблон секретов (без значений)
├── configs/
│   ├── default.yaml               # все параметры пайплайна
│   ├── local.yaml                 # профиль: один узел, данные в data/
│   ├── datasphere.yaml            # профиль: Object Storage + ClickHouse
│   └── small.yaml                 # отладочный профиль: 4 ядра, драйвер 4 ГБ, выборка в data_small/
├── src/
│   ├── pipeline.py                # CLI и реестр шагов (единственный источник DAG)
│   ├── spark.py                   # SparkSession: local[*] или кластер, локальный диск или s3a
│   ├── storage.py                 # зоны хранения поверх локального каталога или S3
│   ├── schemas.py                 # явная схема данных TalkingData
│   ├── synthetic.py               # генератор синтетических кликов
│   ├── subset.py                  # выборка из полного датасета (каждая k-я строка) для профиля small
│   ├── visualize.py               # графики для отчёта
│   ├── summary.py                 # сводка results/summary.md — таблицы для отчёта
│   ├── diagrams.py                # схема архитектуры и DAG (matplotlib)
│   ├── ingestion/kaggle.py        # Kaggle → raw
│   ├── etl/                       # validate, CSV → Parquet, чистка, benchmark кодеков
│   ├── features/build.py          # счётчики, window-фичи, target encoding
│   ├── marts/                     # витрины: расчёт в Spark, DDL, загрузка в ClickHouse
│   ├── training/                  # разбиение, бейзлайн, LightGBM, дотюнинг, подбор гиперпараметров, оценка, экспорт
│   └── results.py                 # метрики, замеры, run_info.json, журнал экспериментов
├── dags/fraud_pipeline_dag.py     # Airflow DAG из реестра шагов
├── notebooks/clicksentry_datasphere.ipynb
├── docker/
│   ├── dev/Dockerfile             # Linux-окружение: Python, Java, Spark, LightGBM
│   ├── dev/check_s3.sh            # сквозная проверка на S3-эмуляторе
│   └── airflow/                   # Airflow: Dockerfile, entrypoint.sh и docker-compose
├── scripts/                       # setup_local.sh, setup_local.ps1, docker_run.sh
├── tests/                         # 99 тестов pytest
├── docs/
│   ├── project_plan.md            # план проекта и роли
│   ├── dashboard.md               # схема дашборда DataLens
│   └── img/                       # architecture.png, pipeline_dag.png
├── data/      (в .gitignore)      # локальное хранилище полного датасета
├── data_small/ (в .gitignore)     # выборка и зоны отладочного прогона (профиль small)
├── results/                       # метрики, замеры, figures/ последнего прогона
└── results_small/ (в .gitignore)  # то же для отладочного прогона
```

## 11. Затраты и удаление ресурсов

Баллы за анализ затрат ставятся по данным биллинга вашего каталога в Yandex Cloud — возьмите их
на странице **Биллинг → Детализация** за период проекта. Что войдёт в таблицу:

| Ресурс | За что платим | Как остановить |
|---|---|---|
| DataSphere | время работы проекта (конфигурация × часы) | остановить проект после прогона |
| Object Storage | хранение данных, операции, исходящий трафик | lifecycle-правило на `raw/`; по окончании — удалить бакет |
| Managed ClickHouse | часы работы кластера | **удалить кластер** сразу после работы с дашбордом |
| DataLens | бесплатно в рамках квот | — |

Скриншоты биллинга и подтверждение удаления (пустой список кластеров, остановленный проект)
прикладываются к отчёту.

## 12. Команда

| Участник | Роль |
|---|---|
| Козлова Анна | ML/MLOps-инженер — модели, метрики, трекинг экспериментов |
| Казанцев Данила | Инфраструктура и хранение — S3, DataSphere, ingestion |
| Друхольский Александр | Spark ETL — схема, Parquet, партиционирование, сжатие |
| Василинич Андрей | Feature Engineering — групповые и временные фичи |
| Ходченков Артем | ClickHouse + DataLens — витрины и дашборды |
| Мандзулашвили Гогита | Оркестрация и релиз — Airflow, отчёт, презентация |

Полный план проекта с графиком и маппингом на критерии оценивания — [docs/project_plan.md](docs/project_plan.md).

## 13. Соответствие критериям ТЗ

| Критерий | Где смотреть |
|---|---|
| Описание проекта | README: разделы 1–3 (задача, данные, обоснование Spark, схема архитектуры) |
| Хранение данных | README: раздел 4; зоны — `src/storage.py`, DDL витрин — `src/marts/spec.py` |
| Обработка данных | README: раздел 5; код — `src/etl/`, DAG — `docs/img/pipeline_dag.png` и `dags/` |
| Обучение модели | README: разделы 6–8; код — `src/training/`, метрики — `results/metrics.json` |
| Ссылки на данные и код | бакет Object Storage (`models/` — артефакты), проект DataSphere, папка на Яндекс.Диске |
| Презентация | 5–7 слайдов: задача → данные → архитектура → модели → результаты → выводы |
