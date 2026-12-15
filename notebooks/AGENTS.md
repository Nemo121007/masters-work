# Блокноты: оформление и workflow

Эталон — `notebooks/example_model.ipynb` (8 детекторов: MPCT, AR(2), ARIMA(2,1,1), фильтр Калмана, Gaussian process, Isolation Forest, One-Class SVM, Robust PCA + 2 baseline: фильтр по скорости и эвристический каскад; остальные исключены). Новые детекторы
повторяют структуру блока ARIMA, меняя только обучение и score.
При расхождениях ориентир — `example_model.ipynb`; отчётные файлы — `report/report.tex` и `report/example_model.ipynb` (`AGENTS.md`, «Канон»).

## Структура блокнота

1. Гиперпараметры (общие): `TEST_SPLIT`, `TRAIN_BLOCK_START`, `TRAIN_BLOCK_LENGTH`, `MCC_BAND`, `PLOT_TAIL`, `SHOW_PLOTS`,
   `MAP_FIGSIZE`, `ALLOWED_STATUS`; для оконных torch-моделей — `N_WINDOWS`,
   `N_EPOCHS`, `TORCH_BATCH_SIZE`, `TORCH_INFER_BATCH`, `TORCH_LR`.
2. Импорты: одна code-ячейка сразу после констант; все `import` / `from`
   только там.
3. Предобработка: одна функция = один шаг, цепочка вызовов в конце ячейки.
4. Общая markdown-ячейка «Используемые метрики» (MCC для порога, DL;
   positive class = **anomaly**, `label` 0).
5. Общая code-ячейка хелперов: метрики, порог, operational DL,
   `fmt_num` / `nfmt`, окна и кинематика — всё, что используется двумя
   и более моделями.
6. На модель: markdown (теория) + code (константы модели, её функции
   и классы, эксперимент на `dataset` — обучающий блок и тестовая выборка).

Обучение модели (параметры, выбор порога, оценки train для печати медиан) — функция `train_model` в ячейке модели,
вызов через `load_or_train(имя, train, train_model)`: модель сохраняется в `notebooks/trained_models/<имя>.pt` и при
`FORCE_TRAIN = False` загружается, если обучена на той же обучающей выборке (отпечаток в файле). После правок кода
модели — `FORCE_TRAIN = True`. Папка моделей не коммитится.

Карты (`plot_track_maps`) — только под `if SHOW_PLOTS:`; текст и таблицы, в том числе таблица метрик после
каждой модели, выводятся всегда.

Логику эксперимента держать в блокноте, не выносить в `app/` без явной
просьбы. Google docstrings, около 120 символов в строке.

## Константы и код модели

- Константа одной модели (`MPCT_*`, `LSTM_*`, …) объявляется в начале
  code-ячейки этой модели, не в общей ячейке гиперпараметров.
- Функция или класс, вызываемые только из одной модели, объявляются в той же
  ячейке перед циклом сценариев. Общие хелперы (`evaluate_test`,
  `window_starts`, `track_shape_index`, …) остаются в общей ячейке.
- Не дублировать объявления: если константа уже задана в ячейке модели,
  второе присваивание — ошибка.

## Markdown моделей

Правила текста — `report/manuals/style.md`: разделы «Общее для md-ячеек и отчёта»
и «Только markdown-ячейки блокнотов».

## Метрики test (только «Список метрик» в Отчёте)

`TEST_REPORT_METRICS` — фиксированный порядок:

- Гео: `rmse_m`, `max_deviation_m`, `distance_loss_m`
- Время: `delay_median`, `delay_mean`, `delay_p95`, `delay_max`,
  `delay_n_on_time`, `delay_n_late_or_missed`
- Классификация: `precision`, `recall`, `f1`, `mcc`
- Покрытие (доли, в таблице — %): `unscored_share`, `unscored_anomaly_share`,
  `anomaly_unscored_share`

Счёт: `evaluate_test` → `TrajectoryMetrics.compute_all`.

Точки без оценки: score модели — `NaN`, маска `scored` передаётся в
`evaluate_test` и `trajectory_series_pair` (в предсказании — метка `NaN`).
`select_anomaly_threshold` и `_threshold_record` исключают такие точки из MCC
и из ломаной операционного DL. Правила — `report/manuals/rewrite_plan.md`,
«Принятые решения». В итоговых таблицах
test не показывать: DLR, train-метрики, порог, время, heatmap метрик (MCC на test показывается — решение 2026-10-30).
MCC, operational DL и подобранный порог выводятся в `print` при подборе
порога на train.

## Таблицы

- `test_report_row` + `display_test_report_table`.
- Формат чисел: `fmt_num` (при |x| ≥ 1000 — `_`), `nfmt` для целых
  с пробелом.
- Перед `display` столбцы метрик прогонять через
  `.map(lambda v, k=key: _format_metric_value(k, v))`, не полагаться
  на `Styler.format` с lambda на два аргумента.

## Порог (train)

Сетка по score (`threshold_candidates`: 180 квантилей и `THRESHOLD_LOG_POINTS` значений,
равномерных в логарифмической шкале) → максимум MCC; в полосе `MCC_BAND` от лучшего MCC → минимум
operational distance loss (move-цепочка ENU). На test тот же порог
без подгонки.

## Вывод code-ячейки модели (4 шага, без дублирования карт)

1. Сводная таблица метрик test.
2. Одна карта эталона: `plot_track_maps(..., map_panel="ground_truth")`
   на хвосте test (`PLOT_TAIL`).
3. Карта модели
   `map_panel="model"`.
4. Не дублировать карту эталона и таблицу метрик.

Карты: `app/viz/track_osm.plot_track_maps`, `annotate=False`,
`figsize=MAP_FIGSIZE`, `slice_trajectory_series`.

BBox: по истинным **move** (`label == 1`) на отображаемом участке плюс 5 %
размаха с каждой стороны; обрезка линий по окну — ожидаемо. `bbox=None` →
авто через `bbox_from_move_points`.

## Разметка

`l == "anomaly"` → `label 1`; предсказание anomaly → `1.0`, move → `0.0`, точка без оценки → `NaN`
в `TrajectorySeries`.

## Гигиена ячеек

- Докстринги без пустых `Args` / `Returns`: либо описать параметры, либо
  убрать секцию.
- Удалять неиспользуемые импорты и константы.
- Правки стиля и массовые переносы делать по одной модели за раз, чтобы
  при сбое пострадал один блок.

## Завершение работы над моделью (только после подтверждения)

Когда модель в блокноте готова и пользователь явно подтвердил завершение
(не раньше):

1. Предложить абзацы для `report/report.tex` и ячейки для `report/example_model.ipynb` по одному блоку: описание метода, параметры, порядок
   эксперимента, согласованность со списком метрик.
2. Актуализировать `docs/notes/methods.md`: формулы, score, обучение, порог,
   отличия от других методов, ссылка на блокнот.

Без явного подтверждения правки в Отчёт и `methods.md` не делать проактивно
по ходу черновой работы в блокноте.
