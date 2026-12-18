# Дашборд DataLens

Дашборд строится поверх витрин ClickHouse, которые загружает шаг `build_marts` (и `refresh_dashboard`
для предсказаний). SQL каждого чарта можно выполнить и без DataLens — в консоли кластера.

## 1. Подключение

**Connections → Create → ClickHouse**

| Параметр | Значение |
|---|---|
| Host | `<FQDN>` любого хоста кластера Managed ClickHouse |
| Port | `8443` (TLS) или `9440` — смотрите порт в карточке кластера |
| Username / Password | пользователь `dashboard_ro` (чтение только базы `clicksentry`) |
| TLS | включено |
| Database | `clicksentry` |

Пользователю нужен доступ с адресов DataLens: в Managed ClickHouse выдайте ему доступ
с группы безопасности, разрешающей вход с CIDR DataLens (инструкция Yandex Cloud —
«Подключение к ClickHouse из DataLens»). Для проверки откройте **Preview** любой таблицы.

## 2. Датасеты

По датасету на витрину (SQL-режим), имена таблиц — из `configs/default.yaml`:

| Датасет | Таблица |
|---|---|
| hourly | `mart_hourly_clicks` |
| funnel | `mart_hour_funnel` |
| channel | `mart_channel_rate` |
| device_os | `mart_device_os` |
| top_ip | `mart_top_ip` |
| predictions | `mart_predictions` |

## 3. Чарты

| № | Что показываем | Тип | Датасет / поля |
|---|---|---|---|
| 1 | Клики по часам за весь период | Line chart | `hourly`: X `ts`, Y `clicks`, Color `click_date` |
| 2 | Конверсия клика в установку по часам | Line chart | `hourly`: X `ts`, Y `download_rate` (формат Percent, 2 знака) |
| 3 | Топ-20 каналов: клики и конверсия | Column chart + Line chart | `channel`: X `channel`, Y `clicks` / `download_rate`; фильтр топ-20 по `clicks` |
| 4 | Устройства и ОС | Pie chart | `device_os`: Dimension `device` (или `os`), Measure `SUM(clicks)`; фильтр топ-10 |
| 5 | Топ-100 подозрительных IP | Flat table | `top_ip`: `ip`, `clicks`, `downloads`, `download_rate`, `uniq_app`, `uniq_channel`, `first_click`, `last_click`; сортировка `clicks DESC` |
| 6 | Воронка по часам | Line chart | `funnel`: X `ts`, Y `clicks`, `uniq_ip`, `uniq_app`, `downloads` |
| 7 | Распределение скора LightGBM на тесте | Column chart | `predictions`: X `INT([score_lgbm] * 20) / 20`, Y `COUNT()`, Color `is_attributed`; фильтр `period = 'test'` |
| 8 | Какая доля трафика отсекается как фрод | Indicator + Pie chart | `predictions`: Indicator `AVG(is_fraud)`; Pie по `is_attributed` с мерой `COUNT()` внутри фильтра `is_fraud = 1` |
| 9 | Скор дотюненной модели на новых данных | Column chart | `predictions`: X `INT([score_lgbm_finetuned] * 20) / 20`, Y `COUNT()`, Color `is_attributed`; фильтр `period = 'new_check'` |
| 10 | Установки и конверсия по периодам | Column chart + Line chart | `predictions`: X `period`, Y `SUM([is_attributed])` и `SUM([is_attributed]) / COUNT()` (формат Percent); порядок `test, new_fit, new_stop, new_check` |

Витрина предсказаний содержит последние сутки — тест и «новые данные» (колонка `period`). Скор
дотюненной модели (`score_lgbm_finetuned`) заполнен только на периоде проверки `new_check`; на остальных
периодах поле пустое. Селектор на листе «Модель» — по полю `period`.

Поле `ts` (Datetime) в датасетах `hourly` и `funnel` — формула DataLens:

```
DATEADD(DATETIME([click_date]), "hour", [hour])
```

Готовый дашборд «ClickSentry»: лист «Трафик» (1, 2, 4, 6), лист «Каналы и IP» (3, 5),
лист «Модель» (7–10). Скриншоты листов — в отчёт (раздел «Визуализации»).
