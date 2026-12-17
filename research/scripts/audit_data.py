"""Аудит анонимизированных наборов второго прогона: профиль каждого файла до экспериментов.

Запуск из корня проекта: ``python research/scripts/audit_data.py``. Результат — ``research/results/run_2/audit.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research.data import (
    DATA_DIR,
    EARTH_RADIUS_M,
    LABELED_SETS,
    UNLABELED_SETS,
)  # noqa: E402  pylint: disable=wrong-import-position

GAP_CAP_S = 600.0
MOVING_SPEED_MPS = 1.0
STILL_SPEED_MPS = 0.3
SPEED_LAG_POINTS = 6
SPEED_WINDOW_S = 600.0
RESULT_PATH = Path(__file__).resolve().parents[1] / "results" / "run_2" / "audit.csv"


def window_speed_mps(time_s: np.ndarray, lat: np.ndarray, lon: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Скорость по смещению за 6 точек с координатами, м/с; NaN, если окно длиннее 10 минут или точки нет.

    Args:
        time_s: Время записей, с.
        lat: Широты, градусы (NaN — нет координат).
        lon: Долготы, градусы.
        valid: Маска записей с координатами.

    Returns:
        Скорости по записям.
    """
    speed = np.full(time_s.size, np.nan)
    index = np.flatnonzero(valid)
    if index.size <= SPEED_LAG_POINTS:
        return speed
    late, early = index[SPEED_LAG_POINTS:], index[:-SPEED_LAG_POINTS]
    scale = EARTH_RADIUS_M * np.pi / 180.0
    distance = np.hypot((lon[late] - lon[early]) * scale, (lat[late] - lat[early]) * scale)
    elapsed = time_s[late] - time_s[early]
    inside = (elapsed > 0) & (elapsed < SPEED_WINDOW_S)
    speed[late] = np.where(inside, distance / np.where(inside, elapsed, 1.0), np.nan)
    return speed


def profile(name: str) -> dict[str, object]:
    """Профиль одного набора.

    Args:
        name: Имя набора без суффикса.

    Returns:
        Словарь показателей набора.
    """
    frame = pd.read_csv(DATA_DIR / f"{name}_anom.csv")
    water_column = "is_water" if "is_water" in frame.columns else "in_water"
    water = frame[water_column].astype(str).str.lower().eq("true").to_numpy()
    time_s = frame["time"].to_numpy(dtype=np.float64)
    lat = pd.to_numeric(frame["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(frame["lon"], errors="coerce").to_numpy(dtype=np.float64)
    sat = pd.to_numeric(frame["sat"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon)
    step_s = np.diff(time_s, append=time_s[-1])
    weight = np.minimum(step_s, GAP_CAP_S)
    speed = window_speed_mps(time_s, lat, lon, valid)
    moving, still = speed > MOVING_SPEED_MPS, speed < STILL_SPEED_MPS
    zero = valid & (lat == 0.0) & (lon == 0.0)

    def share(mask: np.ndarray) -> float:
        total = weight[mask].sum()
        return float(weight[mask & water].sum() / total) if total > 0 else float("nan")

    row = {
        "набор": name,
        "строк": len(frame),
        "время отсортировано": bool(np.all(np.diff(time_s) >= 0)),
        "суток": time_s[-1] / 86_400.0,
        "записано, ч": weight.sum() / 3600.0,
        "разрывов > 10 мин": int(np.count_nonzero(step_s > GAP_CAP_S)),
        "шаг, медиана, с": float(np.median(step_s[:-1])),
        "доля с координатами": float(valid.mean()),
        "первая запись с координатами": int(np.flatnonzero(valid)[0]) if valid.any() else -1,
        "точек (0, 0)": int(zero.sum()),
        "широта мин": float(np.nanmin(lat)),
        "широта макс": float(np.nanmax(lat)),
        "долгота мин": float(np.nanmin(lon)),
        "долгота макс": float(np.nanmax(lon)),
        "широта: доля целых": float(np.mean(lat[valid] % 1 == 0)),
        "спутники: медиана": float(np.nanmedian(sat)),
        "спутники: макс": float(np.nanmax(sat)),
        "спутники: доля целых": float(np.mean(sat[np.isfinite(sat)] % 1 == 0)),
        "в воде, доля времени": share(np.ones(len(frame), dtype=bool)),
        "ход, ч": weight[moving].sum() / 3600.0,
        "в воде на ходу": share(moving),
        "стоянка, ч": weight[still].sum() / 3600.0,
        "в воде на стоянке": share(still),
    }
    if "status" in frame.columns:
        for status in ("move", "stand", "anomaly"):
            mask = frame["status"].astype(str).eq(status).to_numpy()
            row[f"{status}: строк"] = int(mask.sum())
            row[f"{status}: доля времени"] = float(weight[mask].sum() / weight.sum())
            row[f"{status}: с координатами"] = float(valid[mask].mean()) if mask.any() else float("nan")
            row[f"{status}: в воде"] = share(mask)
            row[f"{status}: скорость p50"] = float(np.nanmedian(speed[mask])) if mask.any() else float("nan")
            row[f"{status}: скорость p99"] = float(np.nanquantile(speed[mask], 0.99)) if mask.any() else float("nan")
    return row


def main() -> None:
    """Считает профили всех наборов, сохраняет и печатает таблицу."""
    table = pd.DataFrame([profile(name) for name in LABELED_SETS + UNLABELED_SETS]).set_index("набор")
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULT_PATH, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    print(table.T.round(3).to_string())


if __name__ == "__main__":
    main()
