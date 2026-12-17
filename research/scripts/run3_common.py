"""Общие функции третьего захода: финалисты второго прогона на произвольном ряду и запись результатов.

Финалисты считаются на части разработки судна; режим ``own`` настраивается на обучающей выборке (время меньше
0.4 наибольшего времени набора), метрики — на выборке ``val``. Ряд может быть прорежен (удалены дубли координат):
метрики тогда считаются на полном ряду с маской оставшихся точек.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_filters import DUAL_GRID, dual_with_water  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import PROJECT_ROOT, Track  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.features import (  # noqa: E402  pylint: disable=wrong-import-position
    automaton_features,
    build_features,
)
from app.anomaly_research.metrics import (  # noqa: E402  pylint: disable=wrong-import-position
    confusion_counts,
    mcc_from_counts,
)
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    _mcc_curve,
    evaluate_track,
    sample_mask,
)

RESULTS_DIR = PROJECT_ROOT / "research" / "results" / "run_3"
FIGURES_DIR = PROJECT_ROOT / "research" / "figures" / "run_3"
SEED = 0
MAX_TRAIN_POINTS = 150_000
DECISION_LAG_S = 300.0
BOUNDED_DELAY_GRID = (3, 5, 8, 12, 16, 20)
DUAL_DEFAULT = {"switch_points": 30}
DUAL_ZERO = "Двойной фильтр Калмана"
DUAL_WATER = "Двойной фильтр Калмана + вода на уровне кандидата"
DUAL_GRID_OWN = "Двойной фильтр Калмана с признаком воды, выбор по сетке"
BOUNDED = "Фильтр Калмана с интервалами, ограниченная задержка"
BOOSTING = "Градиентный бустинг (задержка 5 мин, спутники и вода)"
REPORT_COLUMNS = [
    "mcc",
    "precision",
    "recall",
    "fp_share",
    "fp_stand_share",
    "recall_short",
    "recall_frozen",
    "recall_displaced",
    "recall_disputed",
    "mcc_no_disputed",
    "episode_recall_5min",
    "false_episodes_per_day",
    "decision_lag_max",
    "lag_ok",
]


def mcc_of(predicted: np.ndarray, truth: np.ndarray) -> float:
    """MCC маски аномалий."""
    return mcc_from_counts(*confusion_counts(predicted, truth))


def save_table(rows: list[dict[str, object]], experiment: str) -> Path:
    """Записывает строки результатов в ``research/results/run_3/<experiment>.csv`` (файл перезаписывается).

    Args:
        rows: Строки таблицы.
        experiment: Имя эксперимента.

    Returns:
        Путь к файлу.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{experiment}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    return path


def dual_zero(track: Track, water_mode: str = "none", **options: object) -> tuple[np.ndarray, np.ndarray, str]:
    """Двойной фильтр Калмана без настройки.

    Args:
        track: Ряд судна.
        water_mode: Способ учёта воды (``dual_with_water``).
        **options: Дополнительные параметры ``dual_kalman_detector``.

    Returns:
        Маска аномалий, моменты решения (с) и пояснение.
    """
    params = {**DUAL_DEFAULT, **options, "water_mode": water_mode}
    predicted, decided = dual_with_water(track, params)
    return predicted, decided, str(params)


def dual_grid_own(track: Track, train: np.ndarray, **options: object) -> tuple[np.ndarray, np.ndarray, str]:
    """Двойной фильтр Калмана с признаком воды: параметры по сетке с наибольшим MCC на обучающей выборке.

    Args:
        track: Ряд судна.
        train: Маска обучающей выборки.
        **options: Дополнительные параметры ``dual_kalman_detector`` для всех узлов сетки.

    Returns:
        Маска аномалий, моменты решения (с) и пояснение (выбранные параметры).
    """
    best_value, best = -np.inf, None
    for params in DUAL_GRID:
        merged = {**params, **options}
        predicted, decided = dual_with_water(track, merged)
        value = mcc_of(predicted[train], track.truth[train])
        if value > best_value:
            best_value, best = value, (predicted, decided, str(merged))
    return best


def bounded_own(
    track: Track, train: np.ndarray, change_of: Optional[Callable[[Track, dict[str, float]], np.ndarray]] = None
) -> tuple[np.ndarray, np.ndarray, str]:
    """Фильтр Калмана с интервалами при ограниченной задержке, настроенный на обучающей выборке судна.

    Args:
        track: Ряд судна.
        train: Маска обучающей выборки.
        change_of: Функция точек смены режима по ряду и параметрам; ``None`` — ``kalman_change_points``.

    Returns:
        Маска аномалий, моменты решения (с) и пояснение (параметры).
    """
    params = baselines.fit_kalman_baseline([track.subset(train)])
    if change_of is None:
        change = baselines.kalman_change_points(track, params["sigma_acc"], params["sigma_meas"], params["tau"])
    else:
        change = change_of(track, params)
    points = max(
        BOUNDED_DELAY_GRID,
        key=lambda d: mcc_of(baselines.bounded_interval_mask(track.time_s, change, d)[0][train], track.truth[train]),
    )
    predicted, decided = baselines.bounded_interval_mask(track.time_s, change, points)
    note = {key: round(value, 3) for key, value in params.items()}
    return predicted, decided, f"D = {points}; {note}"


def boosting_own(
    track: Track, train: np.ndarray, extra: Optional[pd.DataFrame] = None
) -> tuple[np.ndarray, np.ndarray, str]:
    """Градиентный бустинг по причинным признакам (будущее окно 5 минут, спутники, вода), обученный на судне.

    Args:
        track: Ряд судна.
        train: Маска обучающей выборки.
        extra: Дополнительные признаки (N, F); ``None`` — без них.

    Returns:
        Маска аномалий, моменты решения (с) и пояснение (порог).
    """
    parts = [build_features(track, lookahead=True, sensors=True), automaton_features(track)]
    if extra is not None:
        parts.append(extra.reset_index(drop=True))
    frame = pd.concat(parts, axis=1)
    rows = np.flatnonzero(train)
    if rows.size > MAX_TRAIN_POINTS:
        rows = np.sort(np.random.default_rng(SEED).choice(rows, MAX_TRAIN_POINTS, replace=False))
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=SEED)
    model.fit(frame.iloc[rows], track.truth[rows])
    grid = np.linspace(0.02, 0.98, 49)
    tau = float(grid[int(np.argmax(_mcc_curve(model.predict_proba(frame.iloc[rows])[:, 1], track.truth[rows], grid)))])
    probability = model.predict_proba(frame)[:, 1]
    return probability > tau, track.time_s + DECISION_LAG_S, f"порог {tau:.2f}"


def expand(values: np.ndarray, keep: np.ndarray, fill: object) -> np.ndarray:
    """Переносит массив прореженного ряда на полный ряд; удалённые точки получают ``fill``.

    Args:
        values: Значения по оставшимся точкам.
        keep: Маска оставшихся точек полного ряда.
        fill: Значение для удалённых точек.

    Returns:
        Массив длины полного ряда.
    """
    full = np.full(keep.size, fill, dtype=np.asarray(values).dtype)
    full[keep] = values
    return full


def val_row(
    method: str,
    regime: str,
    variant: str,
    track: Track,
    predicted: np.ndarray,
    decided: Optional[np.ndarray],
    scored: Optional[np.ndarray] = None,
    note: str = "",
) -> dict[str, object]:
    """Строка результатов метода на выборке ``val`` части разработки судна.

    Args:
        method: Название метода.
        regime: Режим настройки.
        variant: Проверяемый вариант (фактор третьего захода).
        track: Полный ряд части разработки.
        predicted: Маска аномалий, длина ряда.
        decided: Моменты решения, с; ``None`` — в момент точки.
        scored: Маска точек с оценкой; ``None`` — все.
        note: Пояснение.

    Returns:
        Строка с описанием и метриками.
    """
    row = {"method": method, "regime": regime, "variant": variant, "vessel": track.name, "sample": "val"}
    row.update(evaluate_track(track, predicted, scored, decided, "val"))
    row["note"] = note
    return row


def summary(rows: list[dict[str, object]], values: tuple[str, ...] = ("mcc",)) -> pd.DataFrame:
    """Сводка: строка — метод, режим и вариант; столбцы — суда и среднее.

    Args:
        rows: Строки ``val_row``.
        values: Метрики сводки.

    Returns:
        Таблица, округлённая до 3 знаков.
    """
    frame = pd.DataFrame(rows)
    wide = frame.pivot_table(index=["method", "regime", "variant"], columns="vessel", values=list(values), sort=False)
    for value in values:
        wide[(value, "mean")] = wide[value].mean(axis=1)
    wide[("lag", "ok")] = frame.groupby(["method", "regime", "variant"], sort=False)["lag_ok"].min()
    return wide.round(3)


def train_mask(track: Track) -> np.ndarray:
    """Маска обучающей выборки ряда части разработки."""
    return sample_mask(track, "train")
