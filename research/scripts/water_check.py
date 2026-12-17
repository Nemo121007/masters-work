"""Проверка признака воды по судам: что происходит на участках «вне воды».

Запуск из корня проекта: ``python research/scripts/water_check.py``. Результат —
``research/results/run_2/water_check.csv`` и карты ``research/figures/run_2/water_<набор>.png``.

Идея: аномалии — случайные прыжки и хаотичное дрожание; гладкий ход с обычной скоростью — штатный. Двойной фильтр
Калмана (без признака воды) отделяет кинематически правдоподобные точки. Если правдоподобный ход большей частью
«вне воды», признак для судна непригоден (вероятно, для района нет полигонов воды).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  pylint: disable=wrong-import-position
import numpy as np  # noqa: E402  pylint: disable=wrong-import-position
import pandas as pd  # noqa: E402  pylint: disable=wrong-import-position

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (
    LABELED_SETS,
    UNLABELED_SETS,
    Track,
    load_track,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.kinematic import neighbor_speeds  # noqa: E402  pylint: disable=wrong-import-position

RESEARCH_DIR = Path(__file__).resolve().parents[1]
CELL_DEG = 0.05
MIN_CELL_POINTS = 50
SMOOTH_SPEED_MPS = (1.0, 15.0)
SMOOTH_WINDOW = 30


def smooth_moving_mask(track: Track, rejected: np.ndarray) -> np.ndarray:
    """Точки гладкого хода: приняты двойным фильтром вместе с 30 соседями с каждой стороны, скорость 1–15 м/с.

    Args:
        track: Ряд судна.
        rejected: Маска точек, отвергнутых двойным фильтром Калмана.

    Returns:
        Маска точек гладкого хода.
    """
    speeds, _ = neighbor_speeds(track, np.array([-6]), 600.0)
    speed = speeds[:, 0]
    clean = pd.Series((~rejected).astype(np.float64)).rolling(2 * SMOOTH_WINDOW + 1, center=True, min_periods=1).min()
    return (clean.to_numpy() == 1.0) & (speed >= SMOOTH_SPEED_MPS[0]) & (speed <= SMOOTH_SPEED_MPS[1])


def check(name: str) -> dict[str, object]:
    """Показатели признака воды на судне и карта гладкого хода.

    Args:
        name: Имя набора.

    Returns:
        Строка таблицы.
    """
    labeled = name in LABELED_SETS
    track = load_track(name, part="dev") if labeled else load_track(name)
    rejected, _ = filters.dual_kalman_detector(track, switch_points=30)
    smooth = smooth_moving_mask(track, rejected)
    water = track.water
    cell = np.floor(track.lat_deg / CELL_DEG).astype(np.int64) * 100_003 + np.floor(track.lon_deg / CELL_DEG).astype(
        np.int64
    )
    cells = pd.DataFrame({"cell": cell[smooth], "water": water[smooth]}).groupby("cell")["water"].agg(["mean", "size"])
    cells = cells[cells["size"] >= MIN_CELL_POINTS]
    switches = np.count_nonzero(np.diff(water[smooth].astype(np.int8)) != 0)
    row = {
        "набор": name,
        "точек": len(track),
        "отвергнуто двойным фильтром": float(rejected.mean()),
        "гладкий ход, доля точек": float(smooth.mean()),
        "гладкий ход: в воде": float(water[smooth].mean()) if smooth.any() else float("nan"),
        "отвергнутые: в воде": float(water[rejected].mean()) if rejected.any() else float("nan"),
        "ячеек с ходом": len(cells),
        "ячеек, где в воде > 0.9": float((cells["mean"] > 0.9).mean()) if len(cells) else float("nan"),
        "ячеек, где в воде < 0.1": float((cells["mean"] < 0.1).mean()) if len(cells) else float("nan"),
        "смен признака на 1000 точек гладкого хода": 1000.0 * switches / max(int(smooth.sum()), 1),
    }
    if labeled:
        row["гладкий ход: аномалий по разметке"] = float(track.truth[smooth].mean()) if smooth.any() else float("nan")
    figure, axis = plt.subplots(figsize=(9, 8))
    step = max(int(smooth.sum()) // 60_000, 1)
    index = np.flatnonzero(smooth)[::step]
    in_water = water[index]
    axis.plot(
        track.x_m[index][~in_water] / 1000,
        track.y_m[index][~in_water] / 1000,
        ".",
        ms=1.5,
        color="tab:orange",
        label="вне воды",
    )
    axis.plot(
        track.x_m[index][in_water] / 1000,
        track.y_m[index][in_water] / 1000,
        ".",
        ms=1.5,
        color="tab:blue",
        label="в воде",
    )
    axis.set_title(f"{name}: гладкий ход (принят двойным фильтром, 1–15 м/с); в воде {row['гладкий ход: в воде']:.3f}")
    axis.set_xlabel("Восток, км (масштаб оси искажён анонимизацией)")
    axis.set_ylabel("Север, км")
    axis.legend(markerscale=8)
    axis.set_aspect("equal", adjustable="datalim")
    figure.tight_layout()
    (RESEARCH_DIR / "figures" / "run_2").mkdir(parents=True, exist_ok=True)
    figure.savefig(RESEARCH_DIR / "figures" / "run_2" / f"water_{name}.png", dpi=70)
    plt.close(figure)
    return row


def main() -> None:
    """Считает показатели по всем наборам и печатает таблицу."""
    table = pd.DataFrame([check(name) for name in LABELED_SETS + UNLABELED_SETS]).set_index("набор")
    table.to_csv(RESEARCH_DIR / "results" / "run_2" / "water_check.csv", float_format="%.6g")
    pd.set_option("display.width", 250)
    print(table.T.round(3).to_string())


if __name__ == "__main__":
    main()
