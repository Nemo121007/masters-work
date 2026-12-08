"""Причинные признаки точки для моделей машинного обучения: прошлое окно и будущее окно не длиннее 5 минут."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.anomaly_research.data import Track
from app.anomaly_research.filters import dual_kalman_detector, kalman_scores
from app.anomaly_research.kinematic import MAX_LOOKAHEAD_S, neighbor_speeds, support_share, trust_automaton

LAGS = (1, 2, 3, 5, 10, 20, 30)
ROLL_WINDOWS = (10, 30)
FORWARD_WINDOWS = (10, 20)
SENSOR_FORWARD_WINDOW = 20
SUPPORT_LIMITS_MPS = (10.0, 25.0)
SUPPORT_MARGIN_M = 100.0
MISSING_VALUE = -1.0
SENSOR_PREFIXES = ("sat", "water")
FUTURE_MARK = "_fwd"


def _rolling(values: np.ndarray, window: int, how: str, forward: bool) -> np.ndarray:
    """Скользящая статистика по ``window`` точкам: прошлое окно включает точку, будущее — начинается с неё."""
    series = pd.Series(values[::-1] if forward else values)
    result = getattr(series.rolling(window, min_periods=1), how)().to_numpy()
    return result[::-1] if forward else result


def _run_length(flags: np.ndarray) -> np.ndarray:
    """Длина текущей серии подряд идущих ``True`` (0 для ``False``)."""
    flags = np.asarray(flags, dtype=bool)
    index = np.arange(flags.size)
    last_false = np.maximum.accumulate(np.where(~flags, index, -1))
    return np.where(flags, index - last_false, 0).astype(np.float64)


def _within_lookahead(time_s: np.ndarray, window: int) -> np.ndarray:
    """Маска точек, у которых будущее окно из ``window`` точек укладывается в 5 минут (у края ряда — до края)."""
    edge = np.minimum(np.arange(time_s.size) + window - 1, time_s.size - 1)
    return time_s[edge] - time_s <= MAX_LOOKAHEAD_S


def build_features(track: Track, lookahead: bool = True, sensors: bool = True) -> pd.DataFrame:
    """Таблица признаков точек ряда.

    Признаки не используют абсолютные координаты и время. Будущее окно ограничено 5 минутами; время между
    точками в оконных статистиках по числу точек не ограничивается, но переход через разрыв больше 5 минут
    даёт пропуск скорости.

    Args:
        track: Ряд судна.
        lookahead: Добавлять признаки будущего окна (решение с задержкой до 5 минут).
        sensors: Добавлять число спутников и признак воды.

    Returns:
        Таблица (N, F), ``np.float32``; пропуски заменены на −1.
    """
    count = len(track)
    lags = np.array([-lag for lag in LAGS] + (list(LAGS) if lookahead else []))
    speeds, _ = neighbor_speeds(track, lags, MAX_LOOKAHEAD_S)
    columns: dict[str, np.ndarray] = {}
    for column, lag in enumerate(lags.tolist()):
        name = f"speed_lag{abs(lag)}" + (FUTURE_MARK if lag > 0 else "")
        columns[name] = np.log1p(speeds[:, column])
    dt_prev = np.diff(track.time_s, prepend=track.time_s[0])
    columns["dt_prev"] = np.log1p(dt_prev)
    columns["missing_before"] = np.log1p(track.missing_before.astype(np.float64))
    step_x = np.diff(track.x_m, prepend=track.x_m[0])
    step_y = np.diff(track.y_m, prepend=track.y_m[0])
    step_m = np.hypot(step_x, step_y)
    speed = np.where(dt_prev > 0, step_m / np.where(dt_prev > 0, dt_prev, 1.0), 0.0)
    speed_capped = np.where(dt_prev <= MAX_LOOKAHEAD_S, speed, np.nan)
    heading = np.arctan2(step_y, step_x)
    turn = np.abs(np.angle(np.exp(1j * np.diff(heading, prepend=heading[0]))))
    turn = np.where(step_m > 0, turn, 0.0)
    columns["accel"] = np.log1p(np.abs(np.diff(speed, prepend=speed[0])) / np.maximum(dt_prev, 1.0))
    columns["turn"] = turn
    repeat = np.r_[False, (step_m[1:] == 0.0)]
    columns["repeat_run"] = np.log1p(_run_length(repeat))
    directions = (False, True) if lookahead else (False,)
    for forward in directions:
        mark = FUTURE_MARK if forward else ""
        if forward:
            # Статистики будущего окна считаются по шагам после точки.
            dt_part, speed_part = np.r_[dt_prev[1:], np.nan], np.r_[speed_capped[1:], np.nan]
            step_part, turn_part, repeat_part = np.r_[step_m[1:], 0.0], np.r_[turn[1:], 0.0], np.r_[repeat[1:], False]
            in_window = np.nan_to_num(dt_part, nan=np.inf) <= MAX_LOOKAHEAD_S
            speed_part = np.where(in_window, speed_part, np.nan)
        else:
            speed_part, step_part, turn_part, repeat_part = speed_capped, step_m, turn, repeat
        log_speed = np.log1p(speed_part)
        for window in FORWARD_WINDOWS if forward else ROLL_WINDOWS:
            columns[f"speed_med{window}{mark}"] = _rolling(log_speed, window, "median", forward)
            columns[f"speed_max{window}{mark}"] = _rolling(log_speed, window, "max", forward)
            columns[f"speed_std{window}{mark}"] = _rolling(log_speed, window, "std", forward)
            columns[f"turn_mean{window}{mark}"] = _rolling(turn_part, window, "mean", forward)
            columns[f"repeat_share{window}{mark}"] = _rolling(repeat_part.astype(np.float64), window, "mean", forward)
            path = _rolling(np.nan_to_num(step_part), window, "sum", forward)
            shift = window if forward else -window
            other_x, other_y = np.roll(track.x_m, -shift), np.roll(track.y_m, -shift)
            edge = np.arange(count) + shift
            net = np.where((edge >= 0) & (edge < count), np.hypot(other_x - track.x_m, other_y - track.y_m), np.nan)
            columns[f"net_m{window}{mark}"] = np.log1p(net)
            columns[f"shape{window}{mark}"] = np.log1p(path / np.maximum(net, 1.0))
            if forward:
                # Будущее окно длиннее 5 минут нарушает допустимую задержку решения: его статистики — пропуск.
                too_long = ~_within_lookahead(track.time_s, window)
                for name in ("speed_med", "speed_max", "speed_std", "turn_mean", "repeat_share", "net_m", "shape"):
                    columns[f"{name}{window}{mark}"] = np.where(too_long, np.nan, columns[f"{name}{window}{mark}"])
        for limit in SUPPORT_LIMITS_MPS:
            share, n_valid, _ = support_share(track, limit, SUPPORT_MARGIN_M, MAX_LOOKAHEAD_S, forward=forward)
            columns[f"support_v{int(limit)}{mark}"] = share
            if limit == SUPPORT_LIMITS_MPS[0]:
                columns[f"neighbors{mark}"] = n_valid.astype(np.float64)
    if sensors:
        sat = track.sat
        columns["sat"] = sat
        columns["sat_diff"] = np.diff(sat, prepend=sat[0])
        columns["sat_min30"] = _rolling(sat, 30, "min", False)
        columns["sat_mean30"] = _rolling(sat, 30, "mean", False)
        water = track.water.astype(np.float64)
        columns["water"] = water
        columns["water_mean30"] = _rolling(water, 30, "mean", False)
        if lookahead:
            window = SENSOR_FORWARD_WINDOW
            too_long = ~_within_lookahead(track.time_s, window)
            columns[f"sat_min{window}{FUTURE_MARK}"] = np.where(too_long, np.nan, _rolling(sat, window, "min", True))
            columns[f"water_mean{window}{FUTURE_MARK}"] = np.where(
                too_long, np.nan, _rolling(water, window, "mean", True)
            )
    frame = pd.DataFrame(columns)
    return frame.fillna(MISSING_VALUE).astype(np.float32)


def _detector_features(track: Track, rejected: np.ndarray, prefix: str) -> pd.DataFrame:
    """Признаки по решению детектора: решение, время, расстояние и скорость от последней принятой точки."""
    index = np.arange(len(track))
    last_accepted = np.maximum.accumulate(np.where(~rejected, index, -1))
    previous = np.r_[-1, last_accepted[:-1]]
    valid = previous >= 0
    anchor = np.where(valid, previous, 0)
    elapsed = np.where(valid, track.time_s - track.time_s[anchor], np.nan)
    distance = np.where(valid, np.hypot(track.x_m - track.x_m[anchor], track.y_m - track.y_m[anchor]), np.nan)
    frame = pd.DataFrame(
        {
            f"{prefix}_rejected": rejected.astype(np.float64),
            f"{prefix}_elapsed": np.log1p(elapsed),
            f"{prefix}_speed": np.log1p(distance / np.maximum(elapsed, 1.0)),
            f"{prefix}_distance": np.log1p(distance),
            f"{prefix}_share30": pd.Series(rejected.astype(np.float64)).rolling(30, min_periods=1).mean().to_numpy(),
        }
    )
    return frame.fillna(MISSING_VALUE).astype(np.float32)


def automaton_features(track: Track) -> pd.DataFrame:
    """Признаки автомата доверия: решение, время и скорость от последней доверенной точки.

    Автомат использует будущее окно 120 с, поэтому признаки относятся к группе с задержкой решения.

    Args:
        track: Ряд судна.

    Returns:
        Таблица (N, 5), ``np.float32``.
    """
    rejected, _ = trust_automaton(track)
    return _detector_features(track, rejected, "auto")


def dual_features(track: Track) -> pd.DataFrame:
    """Признаки двойного фильтра Калмана (параметры по умолчанию, смена доверенного состояния после 30 точек).

    Решение двойного фильтра по точке уточняется задним числом в пределах 5 минут, поэтому признаки относятся
    к группе с задержкой решения.

    Args:
        track: Ряд судна.

    Returns:
        Таблица (N, 5), ``np.float32``.
    """
    rejected, _ = dual_kalman_detector(track, switch_points=30)
    return _detector_features(track, rejected, "dual")


def kalman_features(track: Track) -> pd.DataFrame:
    """Признаки фильтров Калмана для комбинации с моделями по признакам (причинные, без задержки решения).

    Квадрат нормированной инновации и логарифм правдоподобия точки у обычного фильтра и у робастного фильтра
    WoLF (IMQ), их скользящие среднее и максимум по 10 прошлым точкам.

    Args:
        track: Ряд судна.

    Returns:
        Таблица (N, 8), ``np.float32``; точка без оценки — −1.
    """
    columns = {}
    for name, weighting in (("plain", "plain"), ("imq", "imq")):
        loglike = np.full(len(track), np.nan)
        nis = np.log1p(kalman_scores(track, weighting=weighting, loglike=loglike))
        columns[f"kalman_{name}_nis"] = nis
        columns[f"kalman_{name}_loglike"] = np.maximum(loglike, -1e4)
        series = pd.Series(nis)
        columns[f"kalman_{name}_nis_mean10"] = series.rolling(10, min_periods=1).mean().to_numpy()
        columns[f"kalman_{name}_nis_max10"] = series.rolling(10, min_periods=1).max().to_numpy()
    frame = pd.DataFrame(columns)
    # Правдоподобие отрицательно: пропуск кодируется значением ниже любого возможного.
    for name in ("plain", "imq"):
        frame[f"kalman_{name}_loglike"] = frame[f"kalman_{name}_loglike"].fillna(-2e4)
    return frame.fillna(MISSING_VALUE).astype(np.float32)


INNOVATION_WINDOWS = (10, 30)
INNOVATION_MAX_ABS = 10.0


def innovation_statistics(track: Track, windows: tuple[int, ...] = INNOVATION_WINDOWS, **dual: object) -> pd.DataFrame:
    """Оконные статистики нормированных невязок доверенного фильтра двойного фильтра Калмана (причинные).

    По прошлому окну из ``w`` точек, включая текущую (окно из 30 точек при шаге 10 с — 300 с): средний квадрат
    невязки (при согласованной модели — 2), статистика смещения ``n·|среднее|²`` (при независимых невязках —
    χ² с двумя степенями свободы), автокорреляция с лагом 1 и доля точек окна с невязкой. Невязки точек,
    отвергнутых доверенным фильтром, ограничены по модулю ``INNOVATION_MAX_ABS``.

    Args:
        track: Ряд судна.
        windows: Длины окон, точки.
        **dual: Параметры ``dual_kalman_detector``; по умолчанию смена доверенного состояния после 30 точек.

    Returns:
        Таблица (N, 4·len(windows)), ``np.float64``; NaN — в окне меньше трёх невязок.
    """
    buffer = np.full((len(track), 2), np.nan)
    dual_kalman_detector(track, **{"switch_points": 30, **dual, "innovations": buffer})
    z = pd.DataFrame(np.clip(buffer, -INNOVATION_MAX_ABS, INNOVATION_MAX_ABS), columns=["x", "y"])
    square = z["x"] ** 2 + z["y"] ** 2
    lagged = z["x"] * z["x"].shift(1) + z["y"] * z["y"].shift(1)
    columns = {}
    for window in windows:
        count = square.rolling(window, min_periods=1).count()
        enough = count >= 3
        mean_x = z["x"].rolling(window, min_periods=1).mean()
        mean_y = z["y"].rolling(window, min_periods=1).mean()
        energy = square.rolling(window, min_periods=1).sum()
        columns[f"inn_nis{window}"] = (energy / count).where(enough)
        columns[f"inn_bias{window}"] = (count * (mean_x**2 + mean_y**2)).where(enough)
        columns[f"inn_acf{window}"] = (lagged.rolling(window, min_periods=1).sum() / energy.where(energy > 0)).where(
            enough
        )
        columns[f"inn_share{window}"] = count / window
    return pd.DataFrame(columns)


def innovation_features(track: Track) -> pd.DataFrame:
    """Признаки оконных тестов невязок доверенного фильтра для моделей по признакам (пропуск — −1).

    Args:
        track: Ряд судна.

    Returns:
        Таблица ``innovation_statistics``, ``np.float32``.
    """
    return innovation_statistics(track).fillna(MISSING_VALUE).astype(np.float32)
