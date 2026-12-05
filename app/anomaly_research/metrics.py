"""Полный набор метрик проекта для маски аномалий: перенос определений ``notebooks/baseline_cascade.ipynb``."""

from __future__ import annotations

from typing import Optional

import numpy as np

SHORT_EPISODE_POINTS = 5
FROZEN_WINDOW_POINTS = 11
FROZEN_SPEED_MPS = 0.5
DISPUTED_SPEED_MPS = 15.0
DISPUTED_MARGIN_M = 500.0
METRIC_KEYS = (
    "mcc",
    "precision",
    "recall",
    "f1",
    "fp_n",
    "fp_share",
    "rmse_m",
    "max_deviation_m",
    "distance_loss_m",
    "delay_mean",
    "delay_median",
    "delay_p95",
    "delay_max",
    "delay_n_on_time",
    "delay_n_late_or_missed",
    "decision_delay_mean",
    "decision_delay_p95",
    "decision_lag_max",
    "unscored_share",
    "unscored_anomaly_share",
    "anomaly_unscored_share",
    "episodes_n",
    "episode_recall_5min",
    "false_episodes_per_day",
)
EVENT_DEADLINE_S = 300.0
SECONDS_PER_DAY = 86_400.0


def mcc_from_counts(tp: float, fp: float, fn: float, tn: float) -> float:
    """MCC по таблице сопряжённости; 0, если знаменатель равен нулю.

    Args:
        tp: Истинно положительные.
        fp: Ложно положительные.
        fn: Ложно отрицательные.
        tn: Истинно отрицательные.

    Returns:
        MCC в [-1, 1].
    """
    denominator = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    if denominator <= 0.0:
        return 0.0
    return float((tp * tn - fp * fn) / denominator)


def confusion_counts(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, float, float, float]:
    """TP, FP, FN, TN; положительный класс — аномалия.

    Args:
        predicted: Маска точек, отнесённых к аномалии.
        truth: Маска эталонных аномалий.

    Returns:
        Числа (TP, FP, FN, TN).

    Raises:
        ValueError: Длины масок не совпадают.
    """
    predicted = np.asarray(predicted, dtype=bool).ravel()
    truth = np.asarray(truth, dtype=bool).ravel()
    if predicted.shape != truth.shape:
        raise ValueError("Маски предсказания и эталона должны иметь одинаковую длину.")
    return (
        float(np.count_nonzero(predicted & truth)),
        float(np.count_nonzero(predicted & ~truth)),
        float(np.count_nonzero(~predicted & truth)),
        float(np.count_nonzero(~predicted & ~truth)),
    )


def fill_anomalies(
    time_s: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, is_anomaly: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Заполненная траектория: точки маски заменяются интерполяцией по времени между остальными точками.

    Точка без принятой точки с одной из сторон сохраняет исходные координаты.

    Args:
        time_s: Время точек, с; не убывает.
        x_m: Координата на восток, м.
        y_m: Координата на север, м.
        is_anomaly: Маска заменяемых точек.

    Returns:
        Координаты заполненной траектории, м.
    """
    anomaly = np.asarray(is_anomaly, dtype=bool)
    x_filled = np.array(x_m, dtype=np.float64)
    y_filled = np.array(y_m, dtype=np.float64)
    move = ~anomaly
    if np.count_nonzero(move) < 2:
        return x_filled, y_filled
    move_time = time_s[move]
    inside = anomaly & (time_s >= move_time[0]) & (time_s <= move_time[-1])
    x_filled[inside] = np.interp(time_s[inside], move_time, x_filled[move])
    y_filled[inside] = np.interp(time_s[inside], move_time, y_filled[move])
    return x_filled, y_filled


def anomaly_episodes(is_anomaly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Эпизоды аномалии: номера первых и последних точек максимальных участков маски.

    Args:
        is_anomaly: Маска эталонных аномалий.

    Returns:
        Массивы начал и концов (включительно).
    """
    padded = np.concatenate(([False], np.asarray(is_anomaly, dtype=bool), [False]))
    changes = np.diff(padded.astype(np.int8))
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1


def detection_delays_s(
    time_s: np.ndarray, truth: np.ndarray, detected_points: np.ndarray, decided_at_s: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Задержки обнаружения по эпизодам аномалии, с.

    Задержка — от начала эпизода до первой его точки, отнесённой к аномалии (с ``decided_at_s`` — до момента,
    когда решение по этой точке известно; берётся самое раннее решение в эпизоде). У пропущенного эпизода —
    время до первой точки после него.

    Args:
        time_s: Время точек, с.
        truth: Маска эталонных аномалий.
        detected_points: Маска точек с оценкой, отнесённых к аномалии.
        decided_at_s: Моменты, когда решение по точке известно, с; ``None`` — в момент самой точки.

    Returns:
        Задержки и маска обнаруженных эпизодов.
    """
    starts, ends = anomaly_episodes(truth)
    delays = np.empty(starts.size, dtype=np.float64)
    detected = np.zeros(starts.size, dtype=bool)
    moments = time_s if decided_at_s is None else decided_at_s
    for k, (start, end) in enumerate(zip(starts, ends)):
        hits = np.flatnonzero(detected_points[start : end + 1])
        detected[k] = hits.size > 0
        if detected[k]:
            moment = moments[start + hits[0]] if decided_at_s is None else np.min(moments[start + hits])
        else:
            moment = time_s[min(end + 1, time_s.size - 1)]
        delays[k] = moment - time_s[start]
    return delays, detected


def evaluate_mask(
    time_s: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    truth: np.ndarray,
    predicted: np.ndarray,
    scored: Optional[np.ndarray] = None,
    decided_at_s: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Полный набор метрик проекта для маски аномалий на выборке.

    Классификация — по точкам с оценкой; в траекториях точка без оценки заполняется как отвергнутая.

    Args:
        time_s: Время точек, с; не убывает.
        x_m: Координата на восток, м.
        y_m: Координата на север, м.
        truth: Маска эталонных аномалий.
        predicted: Маска точек, отнесённых моделью к аномалии.
        scored: Маска точек с оценкой аномальности; ``None`` — оценка во всех точках.
        decided_at_s: Моменты, когда решение по точке известно, с; ``None`` — в момент точки.

    Returns:
        Словарь с ключами ``METRIC_KEYS``.

    Raises:
        ValueError: Длины массивов не совпадают.
    """
    truth = np.asarray(truth, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    if not time_s.shape == x_m.shape == y_m.shape == truth.shape == predicted.shape:
        raise ValueError("Время, координаты и маски должны иметь одинаковую длину.")
    scored_mask = np.ones(truth.size, dtype=bool) if scored is None else np.asarray(scored, dtype=bool)
    tp, fp, fn, tn = confusion_counts(predicted[scored_mask], truth[scored_mask])
    rejected = predicted | ~scored_mask
    x_ref, y_ref = fill_anomalies(time_s, x_m, y_m, truth)
    x_pred, y_pred = fill_anomalies(time_s, x_m, y_m, rejected)
    deviation = np.hypot(x_pred - x_ref, y_pred - y_ref)
    length_ref = float(np.sum(np.hypot(np.diff(x_ref), np.diff(y_ref))))
    length_pred = float(np.sum(np.hypot(np.diff(x_pred), np.diff(y_pred))))
    detected_points = predicted & scored_mask
    delays, detected = detection_delays_s(time_s, truth, detected_points)
    on_time = detected & (delays == 0.0)
    empty = delays.size == 0
    if decided_at_s is None:
        decision_delays, lag_max = delays, 0.0
    else:
        decision_delays, _ = detection_delays_s(time_s, truth, detected_points, decided_at_s)
        lag_max = float(np.max(decided_at_s - time_s)) if time_s.size else float("nan")
    n_unscored = float(np.count_nonzero(~scored_mask))
    n_anomaly = float(np.count_nonzero(truth))
    n_both = float(np.count_nonzero(~scored_mask & truth))
    nan = float("nan")
    return {
        "mcc": mcc_from_counts(tp, fp, fn, tn),
        "precision": tp / (tp + fp) if tp + fp > 0 else nan,
        "recall": tp / (tp + fn) if tp + fn > 0 else nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else nan,
        "fp_n": fp,
        "fp_share": fp / (fp + tn) if fp + tn > 0 else nan,
        "rmse_m": float(np.sqrt(np.mean(deviation**2))) if deviation.size else nan,
        "max_deviation_m": float(np.max(deviation)) if deviation.size else nan,
        "distance_loss_m": abs(length_pred - length_ref),
        "delay_mean": nan if empty else float(np.mean(delays)),
        "delay_median": nan if empty else float(np.median(delays)),
        "delay_p95": nan if empty else float(np.percentile(delays, 95)),
        "delay_max": nan if empty else float(np.max(delays)),
        "delay_n_on_time": float(np.count_nonzero(on_time)),
        "delay_n_late_or_missed": float(delays.size - np.count_nonzero(on_time)),
        "decision_delay_mean": nan if empty else float(np.mean(decision_delays)),
        "decision_delay_p95": nan if empty else float(np.percentile(decision_delays, 95)),
        "decision_lag_max": lag_max,
        "unscored_share": n_unscored / truth.size if truth.size else nan,
        "unscored_anomaly_share": n_both / n_unscored if n_unscored else nan,
        "anomaly_unscored_share": n_both / n_anomaly if n_anomaly else nan,
        **event_metrics(time_s, truth, detected_points, decision_delays, detected),
    }


def event_metrics(
    time_s: np.ndarray,
    truth: np.ndarray,
    detected_points: np.ndarray,
    decision_delays: np.ndarray,
    detected: np.ndarray,
) -> dict[str, float]:
    """Событийные метрики: доля эпизодов, найденных за 5 минут, и ложные эпизоды срабатывания в сутки.

    Эпизод найден вовремя, если решение об аномалии по одной из его точек известно не позже 300 с от его начала.
    Ложный эпизод — максимальная серия подряд идущих срабатываний без единой эталонной аномалии.

    Args:
        time_s: Время точек, с.
        truth: Маска эталонных аномалий.
        detected_points: Маска точек с оценкой, отнесённых к аномалии.
        decision_delays: Задержки обнаружения эпизодов с учётом момента решения, с.
        detected: Маска обнаруженных эпизодов.

    Returns:
        Словарь: ``episodes_n``, ``episode_recall_5min`` (NaN без эпизодов), ``false_episodes_per_day``.
    """
    starts, ends = anomaly_episodes(detected_points)
    hits = np.concatenate(([0], np.cumsum(truth)))
    false_runs = int(np.count_nonzero(hits[ends + 1] - hits[starts] == 0)) if starts.size else 0
    days = (time_s[-1] - time_s[0]) / SECONDS_PER_DAY if time_s.size > 1 else 0.0
    in_time = detected & (decision_delays <= EVENT_DEADLINE_S)
    return {
        "episodes_n": float(decision_delays.size),
        "episode_recall_5min": float(np.mean(in_time)) if decision_delays.size else float("nan"),
        "false_episodes_per_day": false_runs / days if days > 0 else float("nan"),
    }


def anomaly_type_masks(
    time_s: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, truth: np.ndarray, water: np.ndarray
) -> dict[str, np.ndarray]:
    """Виды эталонных аномальных точек для разбивки полноты.

    Правило отнесения: точка эпизода не длиннее ``SHORT_EPISODE_POINTS`` — «короткая серия»; точка более
    длинного эпизода — «застывшая», если медиана скоростей между соседними точками в окне из
    ``FROZEN_WINDOW_POINTS`` точек вокруг неё меньше ``FROZEN_SPEED_MPS``, иначе «смещённый эпизод». Независимо
    от этого точка относится к видам «вне воды» или «в воде» по признаку воды.

    Args:
        time_s: Время точек, с.
        x_m: Координата на восток, м.
        y_m: Координата на север, м.
        truth: Маска эталонных аномалий.
        water: Признак «в воде».

    Returns:
        Маски точек по видам: ``short``, ``frozen``, ``displaced``, ``out_water``, ``in_water``, ``disputed``.
    """
    starts, ends = anomaly_episodes(truth)
    length = np.zeros(truth.size, dtype=np.int64)
    for start, end in zip(starts, ends):
        length[start : end + 1] = end - start + 1
    step_s = np.diff(time_s, prepend=time_s[0])
    step_m = np.hypot(np.diff(x_m, prepend=x_m[0]), np.diff(y_m, prepend=y_m[0]))
    speed = np.where(step_s > 0, step_m / np.where(step_s > 0, step_s, 1.0), 0.0)
    half = FROZEN_WINDOW_POINTS // 2
    index = np.clip(np.arange(truth.size)[:, None] + np.arange(-half, half + 1)[None, :], 0, truth.size - 1)
    local_speed = np.median(speed[index], axis=1)
    short = truth & (length <= SHORT_EPISODE_POINTS)
    frozen = truth & ~short & (local_speed < FROZEN_SPEED_MPS)
    # Спорная точка: застывшая, в воде и достижимая от последней штатной точки перед эпизодом со скоростью не
    # выше DISPUTED_SPEED_MPS — кинематически это может быть стоянка судна, попавшая в размеченный эпизод.
    before = np.maximum.accumulate(np.where(~truth, np.arange(truth.size), -1))
    has_before = before >= 0
    before = np.where(has_before, before, 0)
    offset = np.hypot(x_m - x_m[before], y_m - y_m[before])
    reachable = has_before & (offset <= DISPUTED_SPEED_MPS * (time_s - time_s[before]) + DISPUTED_MARGIN_M)
    return {
        "short": short,
        "frozen": frozen,
        "displaced": truth & ~short & ~frozen,
        "out_water": truth & ~water,
        "in_water": truth & water,
        "disputed": frozen & water & reachable,
    }


def type_recalls(predicted: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Полнота по видам аномалий и число точек каждого вида.

    Args:
        predicted: Маска точек, отнесённых к аномалии (точка без оценки — не срабатывание).
        masks: Маски ``anomaly_type_masks``.

    Returns:
        Словарь: ``recall_<вид>`` (NaN без точек вида) и ``n_<вид>``.
    """
    result = {}
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask))
        result[f"recall_{name}"] = float(np.mean(predicted[mask])) if count else float("nan")
        result[f"n_{name}"] = float(count)
    return result
