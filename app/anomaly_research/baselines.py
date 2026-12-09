"""Базовые линии: фильтры информационной системы и фильтры Калмана проекта.

Перенос кода ``notebooks/baseline_cascade.ipynb`` на массивы ряда (``Track``): логика моделей не меняется.
Отличия: время — секунды с плавающей точкой, маска «квадрат 1° вокруг (0, 0)» медианного фильтра отключена
(на анонимизированных координатах она вырезает реальные точки).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from app.anomaly_research.data import Track
from app.anomaly_research.metrics import confusion_counts, mcc_from_counts

TIME_GAP_S = 180.0
MCC_BAND = 0.02
MEDIAN_EARTH_RADIUS_M = 6_372_795.0
HEURISTIC_EARTH_RADIUS_M = 6_371_000.0
MEDIAN_MAX_SPEED_MPS = 70.0 / 3.6
MEDIAN_MAX_GAP_S = 86_400.0
HEURISTIC_MAX_STEP_M = 500.0
HEURISTIC_MAX_STEP_SPEED_MPS = 25.0
HEURISTIC_MAX_SEGMENT_POINTS = 180
HEURISTIC_MIN_SEGMENT_POINTS = 30
HEURISTIC_MIN_SPAN_M = 500.0
HEURISTIC_MAX_EDGE_SPEED_MPS = 25.0
MIN_SATELLITES = 3
KALMAN_SIGMA_ACC_START, KALMAN_SIGMA_MEAS_START = 0.35, 40.0
KALMAN_SIGMA_ACC_BOUNDS, KALMAN_SIGMA_MEAS_BOUNDS = (1e-3, 10.0), (0.5, 1000.0)
KALMAN_CHI999 = float(chi2.ppf(0.999, 2))
REFERENCE_KALMAN = {"sigma_acc": 0.017, "sigma_meas": 1.6, "speed_limit": 14.24, "tau": 11.047, "min_points": 34}
DELAY_GRID = np.unique(np.round(np.geomspace(1, 200, 40)).astype(np.int64))
FROZEN_MAX_SPEED_MPS = 0.5
FROZEN_MIN_OFFSET_M = 1000.0
PHASE_FIRST, PHASE_SECOND, PHASE_ACTIVE = 0, 1, 2


def haversine_m(
    lat1_deg: np.ndarray, lon1_deg: np.ndarray, lat2_deg: np.ndarray, lon2_deg: np.ndarray, radius_m: float
) -> np.ndarray:
    """Длина дуги большого круга между парами точек, м.

    Args:
        lat1_deg: Широты первых точек, градусы.
        lon1_deg: Долготы первых точек, градусы.
        lat2_deg: Широты вторых точек, градусы.
        lon2_deg: Долготы вторых точек, градусы.
        radius_m: Радиус сферы, м.

    Returns:
        Расстояния, м.
    """
    lat1, lat2 = np.deg2rad(lat1_deg), np.deg2rad(lat2_deg)
    half_dlat = (lat2 - lat1) / 2.0
    half_dlon = np.deg2rad(np.asarray(lon2_deg) - np.asarray(lon1_deg)) / 2.0
    chord = np.sin(half_dlat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(half_dlon) ** 2
    return 2.0 * radius_m * np.arcsin(np.sqrt(np.clip(chord, 0.0, 1.0)))


def sat_water_removed(track: Track) -> np.ndarray:
    """Маска точек, которые удаляют фильтры спутников (меньше 3 или не задано) и воды.

    Args:
        track: Ряд судна.

    Returns:
        Маска удаляемых точек.
    """
    return ~(track.sat >= MIN_SATELLITES) | ~track.water


def median_filter_mask(track: Track, max_speed_mps: float = MEDIAN_MAX_SPEED_MPS) -> np.ndarray:
    """Медианный фильтр ИС: точки, отвергнутые фильтром скорости от последней принятой точки.

    Отвергнутая точка получает координаты предыдущей; шаг не меньше суток принимается без проверки. Медианное
    сглаживание разметку не меняет и здесь не выполняется.

    Args:
        track: Ряд судна (без фильтров спутников и воды).
        max_speed_mps: Предел скорости от последней принятой точки, м/с.

    Returns:
        Маска точек, отнесённых к аномалии.
    """
    lat, lon = track.lat_deg, track.lon_deg
    time_s = np.floor(track.time_s)
    rejected = np.zeros(len(track), dtype=bool)
    cos_lat = np.cos(np.deg2rad(lat)).tolist()
    lat_rad, lon_rad = np.deg2rad(lat).tolist(), np.deg2rad(lon).tolist()
    times = time_s.tolist()
    held_s = 0.0
    prev_lat, prev_lon, prev_cos = lat_rad[0], lon_rad[0], cos_lat[0]
    sin, asin, sqrt = np.sin, np.arcsin, np.sqrt
    for k in range(1, len(times)):
        dt_s = times[k] - times[k - 1]
        if dt_s == 0:
            # Как в ИС: точка с тем же временем принимается без проверки и становится опорной.
            prev_lat, prev_lon, prev_cos = lat_rad[k], lon_rad[k], cos_lat[k]
            continue
        chord = (
            sin((lat_rad[k] - prev_lat) / 2.0) ** 2 + prev_cos * cos_lat[k] * sin((lon_rad[k] - prev_lon) / 2.0) ** 2
        )
        distance_m = 2.0 * MEDIAN_EARTH_RADIUS_M * asin(sqrt(min(max(chord, 0.0), 1.0)))
        if distance_m / (dt_s + held_s) > max_speed_mps and dt_s < MEDIAN_MAX_GAP_S:
            rejected[k] = True
            held_s += dt_s
        else:
            held_s = 0.0
            prev_lat, prev_lon, prev_cos = lat_rad[k], lon_rad[k], cos_lat[k]
    return rejected


def heuristic_filter_mask(track: Track) -> np.ndarray:
    """Эвристический фильтр ИС: участки, три фильтра участков; точки отброшенных участков — аномалии.

    Args:
        track: Ряд судна (в ИС — после фильтров спутников и воды).

    Returns:
        Маска точек, отнесённых к аномалии.
    """
    lat, lon, time_s = track.lat_deg, track.lon_deg, track.time_s
    count = len(track)
    if count == 0:
        return np.zeros(0, dtype=bool)
    radius = HEURISTIC_EARTH_RADIUS_M
    step_m = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:], radius)
    dt_s = np.diff(time_s)
    step_speed = np.where(dt_s > 0, step_m / np.where(dt_s > 0, dt_s, 1.0), 0.0)
    breaks = np.flatnonzero((step_m > HEURISTIC_MAX_STEP_M) | (step_speed > HEURISTIC_MAX_STEP_SPEED_MPS)) + 1
    piece_starts, piece_ends = np.concatenate(([0], breaks)), np.concatenate((breaks, [count]))
    max_points = HEURISTIC_MAX_SEGMENT_POINTS
    starts = np.concatenate([np.arange(first, end, max_points) for first, end in zip(piece_starts, piece_ends)])
    pieces_per_part = -(-(piece_ends - piece_starts) // max_points)
    ends = np.minimum(starts + max_points, np.repeat(piece_ends, pieces_per_part)) - 1
    keep = (ends - starts + 1) >= HEURISTIC_MIN_SEGMENT_POINTS
    keep &= haversine_m(lat[starts], lon[starts], lat[ends], lon[ends], radius) >= HEURISTIC_MIN_SPAN_M
    kept = np.flatnonzero(keep)
    alive = np.ones(kept.size, dtype=bool)
    while True:
        alive_idx = np.flatnonzero(alive)
        if alive_idx.size < 2:
            break
        left, right = kept[alive_idx[:-1]], kept[alive_idx[1:]]
        pair_m = haversine_m(lat[ends[left]], lon[ends[left]], lat[starts[right]], lon[starts[right]], radius)
        pair_dt = time_s[starts[right]] - time_s[ends[left]]
        too_fast = (
            np.where(pair_dt > 0, pair_m / np.where(pair_dt > 0, pair_dt, 1.0), 0.0) > HEURISTIC_MAX_EDGE_SPEED_MPS
        )
        exceeded = np.zeros(alive_idx.size, dtype=bool)
        exceeded[1:] |= too_fast
        exceeded[:-1] |= too_fast
        if not exceeded.any():
            break
        alive[alive_idx[exceeded]] = False
    rejected = np.ones(count, dtype=bool)
    for first, last in zip(starts[kept[alive]], ends[kept[alive]]):
        rejected[first : last + 1] = False
    return rejected


def move_segments(track: Track) -> list[np.ndarray]:
    """Обучающие отрезки: подряд идущие точки без аномалий между разрывами по времени больше 180 с.

    Args:
        track: Размеченный ряд.

    Returns:
        Номера точек каждого отрезка (точки с неубывшим временем отброшены).
    """
    time_s, normal = track.time_s, ~track.truth
    index = np.flatnonzero(np.r_[True, np.diff(time_s) > 0.0])
    parts = np.split(index, np.flatnonzero(np.diff(time_s[index]) > TIME_GAP_S) + 1)
    segments = []
    for segment in parts:
        cuts = np.flatnonzero(np.diff(normal[segment].astype(np.int8)) != 0) + 1
        segments.extend(part for part in np.split(segment, cuts) if normal[part[0]])
    return segments


def restart_speed_limit(tracks: list[Track]) -> float:
    """Предел скорости перезапуска: наибольшая скорость между соседними точками обучающих отрезков, м/с.

    Args:
        tracks: Размеченные обучающие ряды.

    Returns:
        Предел скорости, м/с.
    """
    best = 0.0
    for track in tracks:
        for segment in move_segments(track):
            if len(segment) > 1:
                step = np.hypot(np.diff(track.x_m[segment]), np.diff(track.y_m[segment]))
                best = max(best, float(np.max(step / np.diff(track.time_s[segment]))))
    return best


def kalman_loglike(tracks: list[Track], sigma_acc: float, sigma_meas: float, max_points: int = 60_000) -> float:
    """Средний логарифм плотности инноваций фильтра постоянной скорости на обучающих отрезках.

    Args:
        tracks: Размеченные обучающие ряды.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        max_points: Наибольшее число точек одного ряда в оценке (первые отрезки подряд) — ограничение времени.

    Returns:
        Среднее по точкам, начиная с третьей в каждом отрезке.
    """
    acc_var, meas_var = sigma_acc**2, sigma_meas**2
    log_two_pi = float(np.log(2.0 * np.pi))
    total, n_points = 0.0, 0
    log = np.log
    for track in tracks:
        used = 0
        for segment in move_segments(track):
            if len(segment) < 3:
                continue
            if used >= max_points:
                break
            used += len(segment)
            times = track.time_s[segment].tolist()
            xs, ys = track.x_m[segment].tolist(), track.y_m[segment].tolist()
            dt = times[1] - times[0]
            pos_x, vel_x = xs[1], (xs[1] - xs[0]) / dt
            pos_y, vel_y = ys[1], (ys[1] - ys[0]) / dt
            p11, p12, p22 = meas_var, meas_var / dt, 2.0 * meas_var / dt**2
            for k in range(2, len(times)):
                dt = times[k] - times[k - 1]
                pos_x += dt * vel_x
                pos_y += dt * vel_y
                p11, p12, p22 = (
                    p11 + 2.0 * dt * p12 + dt * dt * p22 + acc_var * dt**4 / 4.0,
                    p12 + dt * p22 + acc_var * dt**3 / 2.0,
                    p22 + acc_var * dt * dt,
                )
                inn_x, inn_y = xs[k] - pos_x, ys[k] - pos_y
                inn_var = p11 + meas_var
                total -= log(inn_var) + log_two_pi + 0.5 * (inn_x * inn_x + inn_y * inn_y) / inn_var
                gain_pos, gain_vel = p11 / inn_var, p12 / inn_var
                pos_x += gain_pos * inn_x
                vel_x += gain_vel * inn_x
                pos_y += gain_pos * inn_y
                vel_y += gain_vel * inn_y
                p11, p12, p22 = p11 * (1.0 - gain_pos), p12 * (1.0 - gain_pos), p22 - gain_vel * p12
            n_points += len(times) - 2
    return total / max(n_points, 1)


def fit_kalman(tracks: list[Track]) -> tuple[float, float]:
    """Оценка σ_acc, м/с², и σ_meas, м, по максимуму условного правдоподобия на обучающих отрезках.

    Args:
        tracks: Размеченные обучающие ряды.

    Returns:
        Пара (σ_acc, σ_meas) в границах поиска.
    """
    bounds = [tuple(np.log(KALMAN_SIGMA_ACC_BOUNDS)), tuple(np.log(KALMAN_SIGMA_MEAS_BOUNDS))]
    result = minimize(
        lambda log_sigma: -kalman_loglike(tracks, *np.exp(log_sigma)),
        np.log([KALMAN_SIGMA_ACC_START, KALMAN_SIGMA_MEAS_START]),
        method="L-BFGS-B",
        bounds=bounds,
    )
    sigma_acc, sigma_meas = np.exp(result.x)
    return float(sigma_acc), float(sigma_meas)


def kalman_detect(
    track: Track, sigma_acc: float, sigma_meas: float, speed_limit: float, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Фильтр Калмана постоянной скорости с отвержением точек, сразу для нескольких порогов.

    Отвергнутая точка состояние не обновляет. Прогноз начинается заново после разрыва по времени больше 180 с
    и после серии отвергнутых точек длиннее 180 с, если точка достижима от последней принятой со скоростью не
    выше ``speed_limit``.

    Args:
        track: Ряд судна.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        speed_limit: Предел скорости перезапуска, м/с.
        taus: Пороги; ``np.inf`` — без отвержения точек.

    Returns:
        Оценки (C, N), NaN — точка без оценки, и маска отвергнутых точек (C, N).
    """
    xy = np.column_stack([track.x_m, track.y_m])
    time_s = track.time_s
    thresholds = np.atleast_1d(np.asarray(taus, dtype=np.float64))
    n_cand, count = thresholds.size, len(xy)
    acc_var, meas_var = sigma_acc**2, sigma_meas**2
    scores = np.full((n_cand, count), np.nan, dtype=np.float32)
    rejected = np.zeros((n_cand, count), dtype=bool)
    pos, vel = np.zeros((n_cand, 2)), np.zeros((n_cand, 2))
    p11, p12, p22 = np.zeros(n_cand), np.zeros(n_cand), np.zeros(n_cand)
    phase = np.full(n_cand, PHASE_FIRST)
    first_xy, first_time = np.zeros((n_cand, 2)), np.zeros(n_cand)
    last_xy, last_time = np.zeros((n_cand, 2)), np.zeros(n_cand)
    run_start = np.full(n_cand, np.nan)
    prev_time = None
    for index in range(count):
        moment, point = time_s[index], xy[index]
        if prev_time is not None and moment <= prev_time:
            continue
        if prev_time is None or moment - prev_time > TIME_GAP_S:
            restart = np.ones(n_cand, dtype=bool)
        else:
            step = point[None, :] - last_xy
            speed = np.hypot(step[:, 0], step[:, 1]) / np.maximum(moment - last_time, 1e-9)
            restart = (moment - run_start > TIME_GAP_S) & (speed <= speed_limit)
            dt = moment - prev_time
            pos = pos + dt * vel
            p11, p12, p22 = (
                p11 + 2.0 * dt * p12 + dt * dt * p22 + acc_var * dt**4 / 4.0,
                p12 + dt * p22 + acc_var * dt**3 / 2.0,
                p22 + acc_var * dt * dt,
            )
        phase[restart] = PHASE_FIRST
        run_start[restart] = np.nan
        is_first, is_second, active = phase == PHASE_FIRST, phase == PHASE_SECOND, phase == PHASE_ACTIVE
        first_xy[is_first], first_time[is_first] = point, moment
        if np.any(is_second):
            pair_dt = moment - first_time[is_second]
            pos[is_second] = point
            vel[is_second] = (point - first_xy[is_second]) / pair_dt[:, None]
            p11[is_second], p12[is_second], p22[is_second] = meas_var, meas_var / pair_dt, 2.0 * meas_var / pair_dt**2
        innovation = point - pos
        innovation_var = p11 + meas_var
        nis = np.sum(innovation**2, axis=1) / innovation_var
        reject = active & (nis > thresholds)
        scores[:, index] = np.where(active, nis, np.nan)
        rejected[:, index] = reject
        update = active & ~reject
        gain_pos = np.where(update, p11 / innovation_var, 0.0)
        gain_vel = np.where(update, p12 / innovation_var, 0.0)
        pos = pos + gain_pos[:, None] * innovation
        vel = vel + gain_vel[:, None] * innovation
        p11, p12, p22 = p11 * (1.0 - gain_pos), p12 * (1.0 - gain_pos), p22 - gain_vel * p12
        phase[is_first | is_second] += 1
        last_xy[~reject], last_time[~reject] = point, moment
        run_start[reject & np.isnan(run_start)] = moment
        run_start[update] = np.nan
        prev_time = moment
    return scores, rejected


def kalman_change_points(
    track: Track, sigma_acc: float, sigma_meas: float, tau: float, start_speed_limit: Optional[float] = None
) -> np.ndarray:
    """Фильтр постоянной скорости с перезапуском в точке смены режима (оценка выше ``tau``).

    Достоверный старт (``start_speed_limit`` задан): интервал начинается с пары точек, скорость между которыми
    не выше предела и с прогнозом по которой согласована третья точка. Иначе первая точка пары выделяется
    в отдельный интервал из одной точки (точка смены режима ставится на вторую), и старт повторяется со второй.

    Args:
        track: Ряд судна.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        tau: Порог оценки аномальности.
        start_speed_limit: Предел скорости стартовой пары, м/с; ``None`` — старт без проверки.

    Returns:
        Маска точек смены режима.
    """
    xs, ys, times = track.x_m.tolist(), track.y_m.tolist(), track.time_s.tolist()
    acc_var, meas_var = sigma_acc**2, sigma_meas**2
    change = np.zeros(len(times), dtype=bool)
    verified = start_speed_limit is not None
    limit_sq = start_speed_limit**2 if verified else np.inf
    active = False
    # Проверка старта: пока третья точка интервала не согласована с прогнозом, стартовая пара не подтверждена.
    pending, second_index = False, -1
    first_index = None
    prev_time = None
    pos_x = pos_y = vel_x = vel_y = p11 = p12 = p22 = 0.0
    for index, moment in enumerate(times):
        if prev_time is not None and moment <= prev_time:
            continue
        if prev_time is None or moment - prev_time > TIME_GAP_S:
            active, first_index = False, None
        if not active:
            if first_index is None:
                first_index = index
            else:
                dt = moment - times[first_index]
                pos_x, pos_y = xs[index], ys[index]
                vel_x, vel_y = (xs[index] - xs[first_index]) / dt, (ys[index] - ys[first_index]) / dt
                if vel_x * vel_x + vel_y * vel_y > limit_sq:
                    change[index] = True
                    first_index = index
                else:
                    p11, p12, p22 = meas_var, meas_var / dt, 2.0 * meas_var / dt**2
                    active, pending, second_index = True, verified, index
            prev_time = moment
            continue
        dt = moment - prev_time
        pos_x += dt * vel_x
        pos_y += dt * vel_y
        p11, p12, p22 = (
            p11 + 2.0 * dt * p12 + dt * dt * p22 + acc_var * dt**4 / 4.0,
            p12 + dt * p22 + acc_var * dt**3 / 2.0,
            p22 + acc_var * dt * dt,
        )
        inn_x, inn_y = xs[index] - pos_x, ys[index] - pos_y
        inn_var = p11 + meas_var
        if (inn_x * inn_x + inn_y * inn_y) / inn_var > tau:
            if pending:
                # Третья точка не согласована со стартовой парой: первая точка пары — отдельный интервал,
                # старт повторяется со второй точки и текущей.
                change[second_index] = True
                dt = moment - times[second_index]
                pos_x, pos_y = xs[index], ys[index]
                vel_x, vel_y = (xs[index] - xs[second_index]) / dt, (ys[index] - ys[second_index]) / dt
                if vel_x * vel_x + vel_y * vel_y > limit_sq:
                    change[index] = True
                    active, first_index = False, index
                else:
                    p11, p12, p22 = meas_var, meas_var / dt, 2.0 * meas_var / dt**2
                    second_index = index
            else:
                change[index] = True
                active, first_index = False, index
        else:
            pending = False
            gain_pos, gain_vel = p11 / inn_var, p12 / inn_var
            pos_x += gain_pos * inn_x
            vel_x += gain_vel * inn_x
            pos_y += gain_pos * inn_y
            vel_y += gain_vel * inn_y
            p11, p12, p22 = p11 * (1.0 - gain_pos), p12 * (1.0 - gain_pos), p22 - gain_vel * p12
        prev_time = moment
    return change


def interval_ids(change: np.ndarray) -> np.ndarray:
    """Номер интервала каждой точки: интервал начинается в точке смены режима."""
    ids = np.cumsum(np.asarray(change, dtype=np.int64))
    return ids - ids[0]


def short_interval_mask(change: np.ndarray, min_points: int) -> np.ndarray:
    """Маска точек в интервалах короче ``min_points`` точек.

    Args:
        change: Маска точек смены режима.
        min_points: Наименьшая длина штатного интервала, точки.

    Returns:
        Маска точек, отнесённых к аномалии.
    """
    ids = interval_ids(change)
    return np.bincount(ids)[ids] < min_points


def interval_decided_at(time_s: np.ndarray, change: np.ndarray) -> np.ndarray:
    """Момент, когда известно решение по длине интервала: время следующей точки смены режима, с.

    Args:
        time_s: Время точек, с.
        change: Маска точек смены режима.

    Returns:
        Моменты решения по точкам, с.
    """
    ids = interval_ids(change)
    interval_end = np.r_[np.flatnonzero(np.diff(ids)), ids.size - 1]
    return time_s[np.minimum(interval_end[ids] + 1, time_s.size - 1)]


def bounded_interval_mask(
    time_s: np.ndarray, change: np.ndarray, min_points: int, max_lag_s: float = 300.0
) -> tuple[np.ndarray, np.ndarray]:
    """Разметка по длине интервала с ограниченной задержкой решения.

    Точка — штатная, если её интервал набрал ``min_points`` точек не позже ``max_lag_s`` после неё; иначе —
    аномалия. Решение известно в момент ``min_points``-й точки интервала, в момент обрыва интервала или через
    ``max_lag_s`` — что раньше; поэтому задержка решения не превышает ``max_lag_s`` и на разрывах по времени.

    Args:
        time_s: Время точек, с.
        change: Маска точек смены режима.
        min_points: Наименьшая длина штатного интервала, точки.
        max_lag_s: Наибольшая задержка решения, с.

    Returns:
        Маска точек, отнесённых к аномалии, и моменты решения, с.
    """
    ids = interval_ids(change)
    starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
    length = np.bincount(ids)[ids]
    confirm = np.minimum(starts[ids] + min_points - 1, time_s.size - 1)
    deadline = time_s + max_lag_s
    confirmed = (length >= min_points) & (time_s[confirm] <= deadline)
    ended = interval_decided_at(time_s, change)
    decided = np.where(confirmed, np.maximum(time_s[confirm], time_s), np.minimum(np.maximum(ended, time_s), deadline))
    return ~confirmed, decided


# pylint: disable=unsubscriptable-object
def frozen_interval_mask(track: Track, change: np.ndarray, min_points: int) -> np.ndarray:
    """Разметка по длине интервала с правилом застывшей позиции.

    Длинный интервал — аномалия, если медиана скоростей между его соседними точками меньше 0.5 м/с и первая
    точка дальше 1 км от последней точки последнего штатного интервала.

    Args:
        track: Ряд судна.
        change: Маска точек смены режима.
        min_points: Наименьшая длина штатного интервала, точки.

    Returns:
        Маска точек, отнесённых к аномалии.
    """
    ids = interval_ids(change)
    predicted = short_interval_mask(change, min_points)
    step_dt = np.diff(track.time_s)
    inside = (np.diff(ids) == 0) & (step_dt > 0)
    step_speed = np.hypot(np.diff(track.x_m), np.diff(track.y_m))[inside] / step_dt[inside]
    order = np.argsort(ids[1:][inside], kind="stable")
    groups, first_pos = np.unique(ids[1:][inside][order], return_index=True)
    medians = dict(zip(groups.tolist(), (np.median(part) for part in np.split(step_speed[order], first_pos[1:]))))
    starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
    ends = np.r_[starts[1:] - 1, ids.size - 1]
    reference = None
    for j, (first, last) in enumerate(zip(starts, ends)):
        if predicted[first]:
            continue
        speed = medians.get(j, np.nan)
        if (
            reference is not None
            and speed < FROZEN_MAX_SPEED_MPS
            and np.hypot(track.x_m[first] - reference[0], track.y_m[first] - reference[1]) > FROZEN_MIN_OFFSET_M
        ):
            predicted[first : last + 1] = True
            continue
        reference = (track.x_m[last], track.y_m[last])
    return predicted


def threshold_candidates(scores: np.ndarray, n_quantiles: int = 180, n_log: int = 60) -> np.ndarray:
    """Сетка кандидатов порога: квантили оценки и значения, равномерные в логарифмической шкале.

    Args:
        scores: Конечные оценки аномальности.
        n_quantiles: Число квантилей на уровнях от 0.01 до 0.995.
        n_log: Число значений между 1-м перцентилем и максимумом.

    Returns:
        Отсортированные уникальные кандидаты.
    """
    values = np.asarray(scores, dtype=np.float64)
    quantiles = np.quantile(values, np.linspace(0.01, 0.995, n_quantiles))
    low, high = float(np.quantile(values, 0.01)), float(np.max(values))
    if high <= low:
        return np.unique(quantiles)
    spread = np.geomspace(low, high, n_log) if low > 0.0 else np.linspace(low, high, n_log)
    return np.unique(np.concatenate([quantiles, spread]))


def operational_loss_m(track: Track, predicted: np.ndarray) -> float:
    """Операционная ошибка длины: разность длин ломаных по принятым точкам предсказания и разметки, м.

    Args:
        track: Размеченный ряд.
        predicted: Маска точек, не вошедших в ломаную предсказания.

    Returns:
        Операционная ошибка длины, м.
    """

    def length(mask: np.ndarray) -> float:
        return float(np.sum(np.hypot(np.diff(track.x_m[mask]), np.diff(track.y_m[mask]))))

    return abs(length(~np.asarray(predicted, dtype=bool)) - length(~track.truth))


def select_by_band(
    candidates: np.ndarray, tracks: list[Track], masks: list[np.ndarray], scored: Optional[list[np.ndarray]] = None
) -> tuple[float, float]:
    """Правило проекта: лучший MCC, в полосе 0.02 от него — наименьшая операционная ошибка длины.

    Таблица сопряжённости и операционная ошибка складываются по обучающим рядам.

    Args:
        candidates: Кандидаты (C,).
        tracks: Размеченные обучающие ряды.
        masks: По рядам — маски отвергнутых точек (C, N).
        scored: По рядам — маски точек с оценкой (C, N); ``None`` — оценка во всех точках.

    Returns:
        Выбранный кандидат и его MCC на обучающих рядах.
    """
    records = []
    for row, candidate in enumerate(candidates):
        counts, loss = np.zeros(4), 0.0
        for index, track in enumerate(tracks):
            predicted = masks[index][row]
            has_score = np.ones(len(track), dtype=bool) if scored is None else scored[index][row]
            counts += confusion_counts(predicted[has_score], track.truth[has_score])
            loss += operational_loss_m(track, predicted | ~has_score)
        records.append((float(candidate), mcc_from_counts(*counts), loss))
    best = max(record[1] for record in records)
    band = [record for record in records if record[1] >= best - MCC_BAND - 1e-12]
    chosen = min(band, key=lambda record: (record[2], -record[1], record[0]))
    return chosen[0], chosen[1]


def fit_kalman_baseline(tracks: list[Track], max_candidates: int = 80) -> dict[str, float]:
    """Подбор параметров фильтра Калмана и фильтра Калмана с интервалами на обучающих рядах.

    Args:
        tracks: Размеченные обучающие ряды (без фильтров спутников и воды).
        max_candidates: Наибольшее число кандидатов порога (сетка прореживается равномерно) — ограничение
            времени расчёта.

    Returns:
        Словарь: ``sigma_acc``, ``sigma_meas``, ``speed_limit``, ``tau``, ``min_points``.
    """
    sigma_acc, sigma_meas = fit_kalman(tracks)
    speed_limit = restart_speed_limit(tracks)
    base = [kalman_detect(track, sigma_acc, sigma_meas, speed_limit, np.array([np.inf]))[0][0] for track in tracks]
    finite = np.concatenate([scores[np.isfinite(scores)] for scores in base])
    candidates = threshold_candidates(finite)
    if candidates.size > max_candidates:
        candidates = candidates[np.round(np.linspace(0, candidates.size - 1, max_candidates)).astype(int)]
    candidates = np.unique(np.r_[candidates, KALMAN_CHI999])
    runs = [kalman_detect(track, sigma_acc, sigma_meas, speed_limit, candidates) for track in tracks]
    tau, _ = select_by_band(candidates, tracks, [run[1] for run in runs], [~np.isnan(run[0]) for run in runs])
    changes = [kalman_change_points(track, sigma_acc, sigma_meas, tau) for track in tracks]
    delay_masks = [np.stack([short_interval_mask(change, int(d)) for d in DELAY_GRID]) for change in changes]
    min_points, _ = select_by_band(DELAY_GRID.astype(float), tracks, delay_masks)
    return {
        "sigma_acc": sigma_acc,
        "sigma_meas": sigma_meas,
        "speed_limit": speed_limit,
        "tau": float(tau),
        "min_points": int(min_points),
    }


def baseline_masks(
    track: Track, params: dict[str, float]
) -> dict[str, tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    """Маски всех базовых линий на ряду: полные конвейеры ``notebooks/baseline_cascade.ipynb``.

    Args:
        track: Ряд судна без фильтров спутников и воды.
        params: Параметры фильтров Калмана (``fit_kalman_baseline`` или ``REFERENCE_KALMAN``).

    Returns:
        По названию модели — маска аномалий, маска точек с оценкой (``None`` — все) и моменты решения
        (``None`` — в момент точки).
    """
    removed = sat_water_removed(track)
    kept = ~removed
    heuristic = np.ones(len(track), dtype=bool)
    if kept.any():
        heuristic[kept] = heuristic_filter_mask(track.subset(kept))
    scores, rejected = kalman_detect(
        track, params["sigma_acc"], params["sigma_meas"], params["speed_limit"], np.array([params["tau"]])
    )
    kalman_scored = ~np.isnan(scores[0])
    change = kalman_change_points(track, params["sigma_acc"], params["sigma_meas"], params["tau"])
    min_points = int(params["min_points"])
    intervals = short_interval_mask(change, min_points)
    frozen = frozen_interval_mask(track, change, min_points)
    decided = interval_decided_at(track.time_s, change)
    return {
        "Фильтры спутников и воды": (removed, None, None),
        "Медианный фильтр": (median_filter_mask(track), None, None),
        "Эвристический фильтр": (heuristic, None, None),
        "Фильтр Калмана": (rejected[0], kalman_scored, None),
        "Фильтр Калмана с интервалами": (intervals, None, decided),
        "Фильтр Калмана с интервалами и правилом застывшей позиции": (frozen, None, decided),
        "Фильтр Калмана + фильтры спутников и воды": (rejected[0] | removed, kalman_scored | removed, None),
        "Фильтр Калмана с интервалами + фильтры спутников и воды": (intervals | removed, None, decided),
        "Фильтр Калмана с интервалами и правилом застывшей позиции + фильтры спутников и воды": (
            frozen | removed,
            None,
            decided,
        ),
    }


ROBUST_ITERATIONS = 4
ROBUST_SIGMA_START = (0.03, 3.0)


def prepare_segments(
    track: Track, segments: Optional[list[np.ndarray]] = None
) -> list[tuple[np.ndarray, list, list, list]]:
    """Отрезки ряда для оценки шумов: номера точек и списки времени и координат.

    Args:
        track: Ряд судна.
        segments: Номера точек отрезков; ``None`` — обучающие отрезки ``move_segments``.

    Returns:
        По отрезкам длиной не меньше трёх точек — номера точек, время (с), координаты x и y (м).
    """
    parts = move_segments(track) if segments is None else segments
    return [
        (part, track.time_s[part].tolist(), track.x_m[part].tolist(), track.y_m[part].tolist())
        for part in parts
        if len(part) >= 3
    ]


def segment_innovations(
    prepared: list[tuple[np.ndarray, list, list, list]],
    sigma_acc: float,
    sigma_meas: float,
    skip: Optional[np.ndarray] = None,
    size: int = 0,
) -> tuple[float, int, np.ndarray, np.ndarray]:
    """Проход фильтра постоянной скорости по отрезкам: правдоподобие и невязки точек.

    Пропускаемая точка (``skip``) не входит в правдоподобие и не обновляет состояние: прогноз продолжается.

    Args:
        prepared: Отрезки ``prepare_segments``.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        skip: Маска пропускаемых точек ряда; ``None`` — пропусков нет.
        size: Длина ряда для массивов невязок; 0 — невязки не записываются.

    Returns:
        Сумма логарифмов плотности невязок, число точек в сумме, невязки по осям (N, 2), м, и их дисперсия (N,),
        м²; точки без прогноза — NaN.
    """
    acc_var, meas_var = sigma_acc**2, sigma_meas**2
    log_two_pi = float(np.log(2.0 * np.pi))
    log = np.log
    total, count = 0.0, 0
    innovation = np.full((size, 2), np.nan)
    variance = np.full(size, np.nan)
    for index, times, xs, ys in prepared:
        numbers = index.tolist()
        skipped = skip[index].tolist() if skip is not None else None
        dt = times[1] - times[0]
        pos_x, vel_x = xs[1], (xs[1] - xs[0]) / dt
        pos_y, vel_y = ys[1], (ys[1] - ys[0]) / dt
        p11, p12, p22 = meas_var, meas_var / dt, 2.0 * meas_var / dt**2
        for k in range(2, len(times)):
            dt = times[k] - times[k - 1]
            pos_x += dt * vel_x
            pos_y += dt * vel_y
            p11, p12, p22 = (
                p11 + 2.0 * dt * p12 + dt * dt * p22 + acc_var * dt**4 / 4.0,
                p12 + dt * p22 + acc_var * dt**3 / 2.0,
                p22 + acc_var * dt * dt,
            )
            inn_x, inn_y = xs[k] - pos_x, ys[k] - pos_y
            inn_var = p11 + meas_var
            if size:
                point = numbers[k]
                innovation[point, 0], innovation[point, 1], variance[point] = inn_x, inn_y, inn_var
            if skipped is not None and skipped[k]:
                continue
            total -= log(inn_var) + log_two_pi + 0.5 * (inn_x * inn_x + inn_y * inn_y) / inn_var
            count += 1
            gain_pos, gain_vel = p11 / inn_var, p12 / inn_var
            pos_x += gain_pos * inn_x
            vel_x += gain_vel * inn_x
            pos_y += gain_pos * inn_y
            vel_y += gain_vel * inn_y
            p11, p12, p22 = p11 * (1.0 - gain_pos), p12 * (1.0 - gain_pos), p22 - gain_vel * p12
    return total, count, innovation, variance


def fit_kalman_robust(
    tracks: list[Track],
    segments: Optional[list[list[np.ndarray]]] = None,
    gate: float = KALMAN_CHI999,
    iterations: int = ROBUST_ITERATIONS,
) -> dict[str, object]:
    """Устойчивая оценка σ_acc и σ_meas: правдоподобие с итеративным отбросом выбросов невязки.

    На каждой итерации параметры оцениваются по максимуму правдоподобия без точек-выбросов, затем выбросы
    переопределяются: точка с нормированным квадратом невязки выше ``gate`` при текущих параметрах (в проходе,
    где выбросы прошлой итерации не обновляют состояние). Нулевая итерация — оценка по всем точкам. Ряды входят
    в правдоподобие с равным весом (среднее по точкам ряда).

    Args:
        tracks: Размеченные ряды.
        segments: По рядам — номера точек отрезков; ``None`` — обучающие отрезки ``move_segments``.
        gate: Порог нормированного квадрата невязки для выброса; ``np.inf`` — без отброса.
        iterations: Число итераций отброса.

    Returns:
        Словарь: ``sigma_acc`` (м/с²), ``sigma_meas`` (м), ``plain`` — оценка по всем точкам (пара), ``outliers`` —
        по рядам маски выбросов, ``n_points`` — по рядам число точек в оценке.
    """
    prepared = [prepare_segments(track, None if segments is None else segments[n]) for n, track in enumerate(tracks)]
    skips = [np.zeros(len(track), dtype=bool) for track in tracks]
    bounds = [tuple(np.log(KALMAN_SIGMA_ACC_BOUNDS)), tuple(np.log(KALMAN_SIGMA_MEAS_BOUNDS))]

    def negative(log_sigma: np.ndarray) -> float:
        value = 0.0
        for part, skip in zip(prepared, skips):
            total, count, _, _ = segment_innovations(part, *np.exp(log_sigma), skip)
            value -= total / max(count, 1)
        return value

    start = np.log(ROBUST_SIGMA_START)
    plain = None
    rounds = iterations + 1 if np.isfinite(gate) else 1
    for _ in range(rounds):
        result = minimize(negative, start, method="L-BFGS-B", bounds=bounds)
        start = result.x
        sigma_acc, sigma_meas = (float(value) for value in np.exp(result.x))
        if plain is None:
            plain = (sigma_acc, sigma_meas)
        if not np.isfinite(gate):
            break
        changed = 0
        for n, (track, part) in enumerate(zip(tracks, prepared)):
            _, _, innovation, variance = segment_innovations(part, sigma_acc, sigma_meas, skips[n], len(track))
            nis = np.sum(innovation**2, axis=1) / variance
            outliers = np.nan_to_num(nis, nan=0.0) > gate
            changed += int(np.count_nonzero(outliers != skips[n]))
            skips[n] = outliers
        if changed == 0:
            break
    counts = [segment_innovations(part, sigma_acc, sigma_meas, skip)[1] for part, skip in zip(prepared, skips)]
    return {"sigma_acc": sigma_acc, "sigma_meas": sigma_meas, "plain": plain, "outliers": skips, "n_points": counts}
