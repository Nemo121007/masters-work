"""Разметка стоянок и штатного хода по кинематике для data/Александр Нестеров_labeled.csv.

Запуск из корня проекта: ``python research/scripts/label_moves_stands.py``. Скрипт не меняет
исходный CSV и метки anomaly; для всех остальных строк проставляет ``stand`` или ``move``.
Стоянка определяется по устойчивому пребыванию судна около одной точки: размах 5–95 %
координат в окне ±15 минут не превышает 150 м. Параметры откалиброваны на размеченных
рядах data/1.csv, data/2.csv и data/3.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
LABELED_PATH = DATA_DIR / "Александр Нестеров_labeled.csv"
REFERENCE_FILES = ("1.csv", "2.csv", "3.csv")

STAND_WINDOW_S = 1800.0
STAND_RADIUS_M = 150.0
SPREAD_QUANTILE = 0.05
METERS_PER_DEGREE = 111_320.0

STATUS_ANOMALY = "anomaly"
STATUS_MOVE = "move"
STATUS_STAND = "stand"


def classify_stand(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    times: pd.Series | pd.DatetimeIndex | np.ndarray,
    window_s: float = STAND_WINDOW_S,
    radius_m: float = STAND_RADIUS_M,
    spread_quantile: float = SPREAD_QUANTILE,
) -> np.ndarray:
    """Маска стоянок по локальному размаху координат в скользящем временном окне.

    Args:
        lat_deg: Широты точек, градусы WGS-84.
        lon_deg: Долготы точек, градусы WGS-84.
        times: Моменты точек; должны быть неубывающими.
        window_s: Ширина окна, с.
        radius_m: Предельный размах координат для стоянки, м.
        spread_quantile: Нижняя квантиль размаха по каждой оси (например, 0.05 даёт 5–95 %).

    Returns:
        Булева маска длины ряда: True — точка отнесена к стоянке.

    Raises:
        ValueError: Разная длина массивов, недопустимые координаты, неубывающие моменты
            или неверные параметры окна.
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    index = pd.DatetimeIndex(pd.to_datetime(times))
    if lat.ndim != 1 or lon.shape != lat.shape or index.size != lat.size:
        raise ValueError("Массивы координат и времени должны быть одномерными и одинаковой длины.")
    if lat.size == 0:
        return np.zeros(0, dtype=bool)
    if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
        raise ValueError("Координаты должны быть конечными.")
    if not index.is_monotonic_increasing:
        raise ValueError("Моменты времени должны быть неубывающими.")
    if window_s <= 0.0 or radius_m <= 0.0 or not 0.0 < spread_quantile < 0.5:
        raise ValueError("Параметры окна должны быть положительными, квантиль — в (0, 0.5).")

    lat0_rad = np.deg2rad(float(np.median(lat)))
    x_m = lon * METERS_PER_DEGREE * np.cos(lat0_rad)
    y_m = lat * METERS_PER_DEGREE
    x_series = pd.Series(x_m, index=index)
    y_series = pd.Series(y_m, index=index)
    window = f"{int(round(window_s))}s"
    x_low = x_series.rolling(window, center=True, min_periods=2).quantile(spread_quantile).to_numpy()
    x_high = x_series.rolling(window, center=True, min_periods=2).quantile(1.0 - spread_quantile).to_numpy()
    y_low = y_series.rolling(window, center=True, min_periods=2).quantile(spread_quantile).to_numpy()
    y_high = y_series.rolling(window, center=True, min_periods=2).quantile(1.0 - spread_quantile).to_numpy()
    spread_m = np.hypot(x_high - x_low, y_high - y_low)
    return np.asarray(np.isfinite(spread_m) & (spread_m <= radius_m), dtype=bool)


def reference_metrics(path: Path) -> dict[str, float]:
    """Считает согласие правила с разметкой эталонного ряда (move/stand).

    Args:
        path: Путь к размеченному CSV со столбцами time, lat, lon, status.

    Returns:
        Словарь с числом точек, долей стоянок, F1 и MCC для класса stand.
    """
    frame = pd.read_csv(path, usecols=["time", "lat", "lon", "status"], low_memory=False)
    status = frame["status"].fillna("").astype(str).str.strip().str.lower()
    lat = pd.to_numeric(frame["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(frame["lon"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon) & ~((lat == 0.0) & (lon == 0.0))
    use = valid & status.isin([STATUS_MOVE, STATUS_STAND]).to_numpy()
    times = pd.to_datetime(frame.loc[use, "time"], errors="raise")
    predicted = classify_stand(lat[use], lon[use], times)
    truth = status.loc[use].eq(STATUS_STAND).to_numpy()
    tp = float(np.count_nonzero(predicted & truth))
    fp = float(np.count_nonzero(predicted & ~truth))
    fn = float(np.count_nonzero(~predicted & truth))
    tn = float(np.count_nonzero(~predicted & ~truth))
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": float(use.sum()),
        "stand_share": float(truth.mean()) if truth.size else float("nan"),
        "f1": 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0,
        "mcc": (tp * tn - fp * fn) / denominator if denominator > 0 else 0.0,
    }


def _write_statuses(path: Path, new_status: np.ndarray) -> None:
    """Перезаписывает последнюю колонку status, сохраняя остальные байты строк."""
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) != new_status.size + 1:
        raise ValueError(f"Число строк CSV не совпадает с данными: {len(lines)} != {new_status.size + 1}")
    header_body = lines[0].rstrip(b"\r\n")
    if not header_body.rsplit(b",", 1)[-1] == b"status":
        raise ValueError("В размеченном CSV последняя колонка должна называться status.")
    result = bytearray(lines[0])
    for status, line in zip(new_status, lines[1:]):
        body = line.rstrip(b"\r\n")
        ending = line[len(body):]
        prefix, separator, old_field = body.rpartition(b",")
        if not separator or old_field not in {b"", b"anomaly", b"move", b"stand"}:
            raise ValueError(f"Неожиданное значение колонки status: {old_field!r}.")
        result.extend(prefix + b"," + str(status).encode("ascii") + ending)
    path.write_bytes(bytes(result))


def apply_labeled(path: Path = LABELED_PATH) -> dict[str, int]:
    """Проставляет stand/move в размеченной копии, сохраняя anomaly.

    Args:
        path: Путь к размеченному CSV с колонкой status.

    Returns:
        Словарь с числом строк anomaly, stand и move.
    """
    frame = pd.read_csv(path, usecols=["time", "lat", "lon", "status"], low_memory=False)
    status = frame["status"].fillna("").astype(str).str.strip().to_numpy()
    unknown = set(status) - {"", STATUS_ANOMALY, STATUS_MOVE, STATUS_STAND}
    if unknown:
        raise ValueError(f"Неизвестные значения status: {sorted(unknown)}.")
    anomaly = status == STATUS_ANOMALY
    use = ~anomaly
    lat = pd.to_numeric(frame["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(frame["lon"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon) & ~((lat == 0.0) & (lon == 0.0))
    if not np.all(valid[use]):
        raise ValueError("Среди не-аномальных строк есть точки с недопустимыми координатами.")
    times = pd.to_datetime(frame.loc[use, "time"], errors="raise")
    stand = classify_stand(lat[use], lon[use], times)
    new_status = status.astype(object)
    new_status[use] = np.where(stand, STATUS_STAND, STATUS_MOVE)
    _write_statuses(path, new_status)
    return {
        "anomaly": int(anomaly.sum()),
        "stand": int((new_status == STATUS_STAND).sum()),
        "move": int((new_status == STATUS_MOVE).sum()),
    }


def main() -> None:
    """Печатает калибровку на эталонах и размечает стоянки/ход в целевом файле."""
    print("Калибровка правила на размеченных рядах:")
    for name in REFERENCE_FILES:
        metrics = reference_metrics(DATA_DIR / name)
        print(
            f"  {name}: n={int(metrics['n'])}, stand_share={metrics['stand_share']:.3f}, "
            f"f1={metrics['f1']:.3f}, mcc={metrics['mcc']:.3f}"
        )
    counts = apply_labeled()
    print(
        f"Готово: anomaly={counts['anomaly']}, stand={counts['stand']}, move={counts['move']}"
    )


if __name__ == "__main__":
    main()
