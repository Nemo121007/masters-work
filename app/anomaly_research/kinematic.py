"""Кинематические правила: скорость до соседних точек, поддержка точки соседями, автомат доверия."""

from __future__ import annotations

import numpy as np

from app.anomaly_research.data import Track

MAX_LOOKAHEAD_S = 300.0
MAX_LAG_POINTS = 45


def neighbor_speeds(track: Track, lags: np.ndarray, window_s: float = MAX_LOOKAHEAD_S) -> tuple[np.ndarray, np.ndarray]:
    """Скорость перехода от точки к соседям через ``lags`` точек, м/с.

    Положительный сдвиг — будущая точка, отрицательный — прошлая. Сосед дальше ``window_s`` по времени или за
    краем ряда даёт NaN.

    Args:
        track: Ряд судна.
        lags: Сдвиги в точках, ненулевые целые.
        window_s: Наибольший интервал времени до соседа, с.

    Returns:
        Скорости (N, L), м/с, и интервалы времени до соседей (N, L), с (NaN там же).

    Raises:
        ValueError: Среди сдвигов есть ноль.
    """
    lags = np.asarray(lags, dtype=np.int64)
    if np.any(lags == 0):
        raise ValueError("Сдвиг должен быть ненулевым.")
    count = len(track)
    speeds = np.full((count, lags.size), np.nan)
    gaps = np.full((count, lags.size), np.nan)
    for column, lag in enumerate(lags.tolist()):
        step = abs(lag)
        if step >= count:
            continue
        near, far = slice(0, count - step), slice(step, count)
        dt = track.time_s[far] - track.time_s[near]
        distance = np.hypot(track.x_m[far] - track.x_m[near], track.y_m[far] - track.y_m[near])
        valid = (dt > 0.0) & (dt <= window_s)
        speed = np.where(valid, distance / np.where(valid, dt, 1.0), np.nan)
        target = near if lag > 0 else far
        speeds[target, column] = speed
        gaps[target, column] = np.where(valid, dt, np.nan)
    return speeds, gaps


def support_share(
    track: Track,
    speed_limit_mps: float,
    margin_m: float,
    window_s: float,
    forward: bool = True,
    max_points: int = MAX_LAG_POINTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Поддержка точки соседями: доля соседей в окне, достижимых от точки со скоростью не выше предела.

    Сосед ``j`` поддерживает точку ``i``, если расстояние между ними не больше
    ``speed_limit_mps``·|t_j − t_i| + ``margin_m``.

    Args:
        track: Ряд судна.
        speed_limit_mps: Предел скорости, м/с.
        margin_m: Допуск на шум положения, м.
        window_s: Длина окна по времени, с.
        forward: ``True`` — будущие соседи, ``False`` — прошлые.
        max_points: Наибольшее число соседей.

    Returns:
        Доля поддерживающих соседей (NaN без соседей), число соседей в окне и время самого дальнего
        использованного соседа, с (для точки без соседей — её время).
    """
    lags = np.arange(1, max_points + 1) * (1 if forward else -1)
    speeds, gaps = neighbor_speeds(track, lags, window_s)
    valid = np.isfinite(speeds)
    distance = speeds * gaps
    supported = valid & (distance <= speed_limit_mps * gaps + margin_m)
    n_valid = valid.sum(axis=1)
    share = np.where(n_valid > 0, supported.sum(axis=1) / np.maximum(n_valid, 1), np.nan)
    farthest = np.nanmax(np.where(valid, gaps, 0.0), axis=1)
    edge_time = track.time_s + (farthest if forward else -farthest)
    return share, n_valid, edge_time


def speed_previous_mask(track: Track, speed_limit_mps: float) -> np.ndarray:
    """Простейшее правило: точка — аномалия, если скорость от предыдущей точки ряда выше предела.

    Args:
        track: Ряд судна.
        speed_limit_mps: Предел скорости, м/с.

    Returns:
        Маска точек, отнесённых к аномалии.
    """
    dt = np.diff(track.time_s)
    distance = np.hypot(np.diff(track.x_m), np.diff(track.y_m))
    speed = np.where(dt > 0, distance / np.where(dt > 0, dt, 1.0), 0.0)
    return np.r_[False, speed > speed_limit_mps]


def forward_spread_m(
    track: Track, speed_limit_mps: float, margin_m: float, window_s: float, max_points: int = MAX_LAG_POINTS
) -> np.ndarray:
    """Наибольшее расстояние от точки до поддерживающих её будущих точек окна, м; 0 без таких точек.

    Учитываются только соседи, достижимые от точки: одиночная далёкая точка не делает окно подвижным.

    Args:
        track: Ряд судна.
        speed_limit_mps: Предел скорости, м/с.
        margin_m: Допуск на шум положения, м.
        window_s: Длина окна по времени, с.
        max_points: Наибольшее число соседей.

    Returns:
        Размах будущего окна относительно точки, м.
    """
    speeds, gaps = neighbor_speeds(track, np.arange(1, max_points + 1), window_s)
    distance = speeds * gaps
    supported = np.isfinite(speeds) & (distance <= speed_limit_mps * gaps + margin_m)
    return np.max(np.where(supported, distance, 0.0), axis=1)


def trust_automaton(
    track: Track,
    speed_limit_mps: float = 25.0,
    margin_m: float = 100.0,
    window_s: float = 120.0,
    support_in: float = 0.3,
    support_reacquire: float = 0.8,
    lost_after_s: float = 60.0,
    min_support_points: int = 3,
    frozen_offset_m: float = np.inf,
    moving_spread_m: float = 100.0,
    switch_support: float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """Автомат доверия: последняя доверенная точка, достижимость и подтверждение будущими точками.

    Точка принимается, если она достижима от последней доверенной точки (расстояние не больше
    ``speed_limit_mps``·Δt + ``margin_m``) и её поддерживает достаточная доля будущих точек окна ``window_s``:
    ``support_in``, пока доверенная точка свежая, и ``support_reacquire``, если с неё прошло больше
    ``lost_after_s`` (повторный захват после эпизода аномалии). Точка с числом будущих соседей меньше
    ``min_support_points`` проверяется только на достижимость.

    Два дополнительных правила (выключены значениями по умолчанию):

    - застывшая позиция: при повторном захвате не принимается точка дальше ``frozen_offset_m`` от доверенной,
      если будущее окно неподвижно (размах меньше ``moving_spread_m``);
    - смена доверенной точки: недостижимая точка принимается, если её поддержка не меньше ``switch_support``
      и будущее окно подвижно, — выход из ошибочного захвата аномального участка.

    Args:
        track: Ряд судна.
        speed_limit_mps: Предел скорости, м/с.
        margin_m: Допуск на шум положения, м.
        window_s: Окно подтверждения, с; не больше допустимой задержки решения.
        support_in: Наименьшая поддержка при свежей доверенной точке.
        support_reacquire: Наименьшая поддержка при повторном захвате.
        lost_after_s: Время с последней доверенной точки, после которого действует порог повторного захвата, с.
        min_support_points: Наименьшее число будущих соседей для проверки поддержки.
        frozen_offset_m: Удаление от доверенной точки, с которого действует правило застывшей позиции, м.
        moving_spread_m: Размах будущего окна, с которого оно считается подвижным, м.
        switch_support: Поддержка, с которой недостижимая подвижная точка становится доверенной.

    Returns:
        Маска точек, отнесённых к аномалии, и моменты решения по точкам, с.
    """
    share, n_valid, decided_at = support_share(track, speed_limit_mps, margin_m, window_s, forward=True)
    has_support = n_valid >= min_support_points
    share_list = np.where(has_support, share, 1.0).tolist()
    moving = (forward_spread_m(track, speed_limit_mps, margin_m, window_s) >= moving_spread_m).tolist()
    confirmed = has_support.tolist()
    xs, ys, times = track.x_m.tolist(), track.y_m.tolist(), track.time_s.tolist()
    rejected = np.zeros(len(times), dtype=bool)
    if not times:
        return rejected, decided_at
    anchor = None
    frozen_sq = frozen_offset_m**2
    for index, moment in enumerate(times):
        if anchor is None:
            # Первая доверенная точка — первая с поддержкой повторного захвата.
            if share_list[index] >= support_reacquire:
                anchor = (xs[index], ys[index], moment)
            else:
                rejected[index] = True
            continue
        elapsed = moment - anchor[2]
        reach = speed_limit_mps * elapsed + margin_m
        dx, dy = xs[index] - anchor[0], ys[index] - anchor[1]
        distance_sq = dx * dx + dy * dy
        lost = elapsed > lost_after_s
        if distance_sq <= reach * reach:
            accept = share_list[index] >= (support_reacquire if lost else support_in)
            if accept and lost and distance_sq > frozen_sq and not moving[index]:
                accept = False
        else:
            accept = confirmed[index] and moving[index] and share_list[index] >= switch_support
        if accept:
            anchor = (xs[index], ys[index], moment)
        else:
            rejected[index] = True
    return rejected, np.where(has_support, decided_at, track.time_s)
