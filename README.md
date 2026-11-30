# ClickSentry ⚑

**Детекция фродового рекламного трафика на больших данных.**
Итоговый командный проект по дисциплине «Автоматизация машинного обучения — 2».

> «Каждый клик под надзором»

## Бизнес-задача

TalkingData — крупнейшая мобильная аналитическая платформа Китая (~3 млрд кликов в день).
Рекламодатель платит за клики, которые приводят к скачиванию приложения; остальной
трафик (боты, кликфармы, случайные касания) — фрод, за который платить не нужно.

**Задача ML:** по признакам клика (`ip, app, device, os, channel, click_time`)
предсказать, приведёт ли он к установке приложения (`is_attributed`).
Сильный дисбаланс классов (~0.2% позитивов) · метрика **ROC-AUC**.

## Данные

| Параметр | Значение |
|---|---|
| Источник | [TalkingData AdTracking Fraud Detection (Kaggle)](https://www.kaggle.com/c/talkingdata-adtracking-fraud-detection) |
| Объём | train ~185 млн строк (~7.5 ГБ CSV) · test ~19 млн строк |
| Период | 4 дня рекламной кампании |
| Признаки | `ip, app, device, os, channel, click_time, attributed_time, is_attributed` |

## Архитектура

```
Kaggle (CSV, 185 млн кликов)
        │  kagglehub из DataSphere (токен в Secrets)
        ▼
┌─ Yandex Object Storage ────────────────────────────┐
│  /raw/        — исходные CSV (immutable)           │
│  /processed/  — Parquet+Snappy,                    │
│                 партиции click_date/hour           │
│  /features/   — датасеты для модели                │
│  /models/     — артефакты и метрики                │
└──────────────┬─────────────────────────────────────┘
               ▼
┌─ Yandex DataSphere ────────────────────────────────┐
│  Spark ETL · Feature Engineering · Airflow DAG     │
│  Обучение: Spark MLlib (бейзлайн) + LightGBM       │
└──────────────┬─────────────────────┬───────────────┘
               ▼                     ▼
     Managed ClickHouse        GitHub · Яндекс.Диск
     (витрины) → DataLens     (отчёт, презентация)
```

**DAG пайплайна:**

```
ingest_kaggle → validate_schema → to_parquet → clean_dedup → build_marts
                                                    │
                                                    ▼
                     build_features → train_baseline → train_lgbm
                                                    │
                                                    ▼
                     evaluate → export_artifacts → refresh_dashboard
```

## Стек

| Слой | Технология | Назначение |
|---|---|---|
| Хранение | Yandex Object Storage (S3) | зональное хранение raw/processed/features |
| Аналитика | Managed ClickHouse | колоночные витрины для дашбордов |
| Обработка | Apache Spark (PySpark) в Yandex DataSphere | ETL и фичи на 185 млн строк |
| ML | Spark MLlib + LightGBM | распределённый бейзлайн и финальная модель |
| Оркестрация | Airflow | DAG пайплайна |
| Визуализация | Yandex DataLens | дашборды по витринам ClickHouse |

## Команда

| Участник | Роль |
|---|---|
| Козлова Анна | ML/MLOps-инженер — модели, метрики, трекинг экспериментов |
| Казанцев Данила | Инфраструктура и хранение — S3, DataSphere, ingestion |
| Друхольский Александр | Spark ETL — схема, Parquet, партиционирование, сжатие |
| Василинич Андрей | Feature Engineering — групповые и временные фичи |
| Ходченков Артем | ClickHouse + DataLens — витрины и дашборды |
| Мандзулашвили Гогита | Оркестрация и релиз — Airflow, отчёт, презентация |

## Структура репозитория

```
clicksentry/
├── README.md              # этот файл
├── .env.example           # шаблон секретов (без значений!)
├── dags/                  # Airflow DAG пайплайна
├── src/
│   ├── ingestion/         # kagglehub → S3 /raw/
│   ├── etl/               # Spark: чистка, Parquet, партиционирование
│   ├── features/          # Spark: генерация фич
│   ├── marts/             # ClickHouse DDL + загрузка витрин
│   ├── training/          # бейзлайн, LightGBM, оценка
│   └── dashboard/         # настройка DataLens
├── notebooks/             # ноутбуки DataSphere
├── configs/               # конфиги Spark/LightGBM/ClickHouse
├── tests/                 # проверки схемы и фич
└── docs/                  # план проекта, отчёт, графики
```

## Статус

- [x] Проектирование, архитектура, распределение ролей
- [ ] Инфраструктура: бакет S3, проект DataSphere, кластер ClickHouse
- [ ] Ingestion: Kaggle → S3 `/raw/`
- [ ] Spark ETL: `/processed/` (Parquet+Snappy, партиции)
- [ ] Feature Engineering: `/features/`
- [ ] Витрины ClickHouse + дашборды DataLens
- [ ] Обучение: бейзлайн MLlib → LightGBM, метрики ROC-AUC/PR-AUC
- [ ] Airflow DAG — полный пайплайн одним запуском
- [ ] Отчёт, презентация, анализ затрат, удаление ресурсов

## Воспроизведение

Инструкция появится вместе с кодом. Секреты (Kaggle-токен, ключи Yandex Cloud)
хранятся **только** в DataSphere Secrets / `.env` (см. `.env.example`) — в репозиторий
не попадают никогда.

Полный план проекта с графиком и маппингом на критерии оценивания — [docs/project_plan.md](docs/project_plan.md).
