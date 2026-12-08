"""Загрузка анонимизированных наборов, деление на часть разработки и отложенную часть, перевод в метры."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
LABELED_SETS = ("1", "2", "3")
# Отсутствующий набор пропускается: test_5 удалён из data/ (сдвиг столбцов в источнике).
UNLABELED_SETS = tuple(f"test_{k}" for k in range(1, 8) if (DATA_DIR / f"test_{k}_anom.csv").is_file())
HOLDOUT_START_SHARE = 0.7
EARTH_RADIUS_M = 6_371_000.0
STATUS_MOVE, STATUS_ANOMALY, STATUS_STAND, STATUS_UNKNOWN = 0, 1, 2, -1
STATUS_CODES = {"move": STATUS_MOVE, "anomaly": STATUS_ANOMALY, "stand": STATUS_STAND}
WATER_FLAGS = {"true": True, "false": False}
PARTS = ("dev", "holdout", "all")
STAND_MODES = ("keep", "drop")


@dataclass
class Track:
    """Ряд одного судна после предобработки.

    Attributes:
        name: Имя набора (``"1"``, ``"test_3"``).
        time_s: Время точек, с; не убывает.
        lat_deg: Анонимизированная широта, градусы.
        lon_deg: Анонимизированная долгота, градусы.
        x_m: Координата на восток, м (равнопромежуточная проекция анонимизированных координат).
        y_m: Координата на север, м.
        sat: Число спутников; NaN — не задано.
        water: Признак «в воде»; ``False`` и для нераспознанных значений.
        status: Код статуса: 0 — штатный ход, 1 — аномалия, 2 — стоянка, −1 — разметки нет.
        missing_before: Число записей без координат между предыдущей точкой ряда и этой.
    """

    name: str
    time_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    sat: np.ndarray
    water: np.ndarray
    status: np.ndarray
    missing_before: np.ndarray

    def __len__(self) -> int:
        return int(self.time_s.size)

    @property
    def labeled(self) -> bool:
        """Есть ли разметка."""
        return bool(np.any(self.status != STATUS_UNKNOWN))

    @property
    def truth(self) -> np.ndarray:
        """Маска эталонных аномалий (стоянки и штатный ход — ``False``)."""
        return self.status == STATUS_ANOMALY

    def subset(self, mask: np.ndarray) -> "Track":
        """Часть ряда по маске или срезу точек.

        Args:
            mask: Булева маска длины ряда или срез.

        Returns:
            Новый ряд с теми же полями.
        """
        return Track(
            self.name,
            self.time_s[mask],
            self.lat_deg[mask],
            self.lon_deg[mask],
            self.x_m[mask],
            self.y_m[mask],
            self.sat[mask],
            self.water[mask],
            self.status[mask],
            self.missing_before[mask],
        )


def project_m(lat_deg: np.ndarray, lon_deg: np.ndarray, x_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Равнопромежуточная проекция анонимизированных координат в метры.

    Истинная широта после анонимизации неизвестна (искажение — часть анонимизации), поэтому по умолчанию градус
    долготы равен градусу широты. ``x_scale`` сжимает ось восток–запад — для проверки чувствительности методов
    к неизвестному масштабу (истинный множитель — косинус широты, от 0.5 до 1).

    Args:
        lat_deg: Широты, градусы.
        lon_deg: Долготы, градусы.
        x_scale: Множитель оси восток–запад.

    Returns:
        Координаты на восток и на север, м.
    """
    scale = EARTH_RADIUS_M * np.pi / 180.0
    return np.asarray(lon_deg, dtype=np.float64) * scale * x_scale, np.asarray(lat_deg, dtype=np.float64) * scale


def holdout_start_s(name: str) -> float:
    """Граница отложенной части размеченного набора: 0.7 наибольшего времени набора, с.

    Args:
        name: Имя размеченного набора.

    Returns:
        Время начала отложенной части, с.

    Raises:
        ValueError: Набор не размеченный.
    """
    if name not in LABELED_SETS:
        raise ValueError(f"Отложенная часть есть только у размеченных наборов: {LABELED_SETS}.")
    time = pd.read_csv(DATA_DIR / f"{name}_anom.csv", usecols=["time"])["time"]
    return HOLDOUT_START_SHARE * float(time.max())


def load_track(
    name: str,
    part: str = "dev",
    stands: str = "keep",
    allow_holdout: bool = False,
    max_rows: Optional[int] = None,
    x_scale: float = 1.0,
) -> Track:
    """Читает набор и готовит ряд: строки с координатами, по возрастанию времени.

    Записи без координат удаляются, их число переносится в ``missing_before`` следующей точки. Правила
    «(0, 0)» и пределов WGS-84 не применяются: на анонимизированных координатах они задевают другие точки.

    Args:
        name: Имя набора: ``"1"``, ``"2"``, ``"3"`` или ``"test_1"`` … ``"test_7"``.
        part: Часть размеченного набора: ``"dev"`` (время меньше границы), ``"holdout"`` или ``"all"``;
            для неразмеченных наборов не используется.
        stands: ``"keep"`` — стоянки остаются в ряду, ``"drop"`` — удаляются, как в прежних блокнотах.
        allow_holdout: Явное разрешение читать отложенную часть (``part`` — ``"holdout"`` или ``"all"``).
        max_rows: Читать только первые ``max_rows`` строк файла; ``None`` — весь файл.
        x_scale: Множитель оси восток–запад в проекции (проверка чувствительности к масштабу).

    Returns:
        Ряд судна.

    Raises:
        ValueError: Неизвестные набор, часть или режим стоянок; отложенная часть без разрешения.
    """
    if name not in LABELED_SETS + UNLABELED_SETS:
        raise ValueError(f"Неизвестный набор: {name}.")
    if part not in PARTS or stands not in STAND_MODES:
        raise ValueError(f"Часть — одна из {PARTS}, режим стоянок — один из {STAND_MODES}.")
    labeled = name in LABELED_SETS
    if labeled and part != "dev" and not allow_holdout:
        raise ValueError("Отложенная часть читается только с allow_holdout=True (один раз, для финалистов).")
    frame = pd.read_csv(DATA_DIR / f"{name}_anom.csv", nrows=max_rows)
    water_column = "is_water" if "is_water" in frame.columns else "in_water"
    frame = frame.sort_values("time", kind="mergesort").reset_index(drop=True)
    if labeled and part != "all":
        boundary = holdout_start_s(name)
        frame = frame.loc[frame["time"] < boundary if part == "dev" else frame["time"] >= boundary]
    if labeled:
        status = frame["status"].astype(str).map(STATUS_CODES).fillna(STATUS_UNKNOWN).to_numpy(dtype=np.int64)
    else:
        status = np.full(len(frame), STATUS_UNKNOWN, dtype=np.int64)
    lat = pd.to_numeric(frame["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(frame["lon"], errors="coerce").to_numpy(dtype=np.float64)
    keep = np.isfinite(lat) & np.isfinite(lon)
    if labeled and stands == "drop":
        keep &= status != STATUS_STAND
    if labeled:
        keep &= status != STATUS_UNKNOWN
    no_coordinates = ~(np.isfinite(lat) & np.isfinite(lon))
    missing_cumulative = np.cumsum(no_coordinates)
    kept_index = np.flatnonzero(keep)
    missing_before = np.diff(np.r_[0, missing_cumulative[kept_index]]).astype(np.int64)
    water_raw = frame[water_column]
    if water_raw.dtype != bool:
        water_raw = water_raw.astype(str).str.strip().str.lower().map(WATER_FLAGS)
    water = water_raw.fillna(False).to_numpy(dtype=bool)
    x_m, y_m = project_m(lat[keep], lon[keep], x_scale)
    return Track(
        name=name,
        time_s=frame["time"].to_numpy(dtype=np.float64)[keep],
        lat_deg=lat[keep],
        lon_deg=lon[keep],
        x_m=x_m,
        y_m=y_m,
        sat=pd.to_numeric(frame["sat"], errors="coerce").to_numpy(dtype=np.float64)[keep],
        water=water[keep],
        status=status[keep],
        missing_before=missing_before,
    )


DUPLICATE_RULES = ("all", "repeats", "jump")


def duplicate_keep_mask(track: Track, rule: str = "repeats", jump_speed_mps: float = 25.0) -> np.ndarray:
    """Маска точек, остающихся в ряду после удаления подряд идущих дублей координат.

    Серия дублей — подряд идущие точки с точно совпадающими широтой и долготой. Правила: ``"all"`` — удаляется
    вся серия; ``"repeats"`` — удаляются повторы, первая точка серии остаётся; ``"jump"`` — серия удаляется
    целиком, только если скорость перехода от предыдущей точки ряда к первой точке серии выше
    ``jump_speed_mps``. Решение о точке известно не позже прихода следующей точки ряда.

    Args:
        track: Ряд судна.
        rule: Правило удаления из ``DUPLICATE_RULES``.
        jump_speed_mps: Предел скорости входа в серию для правила ``"jump"``, м/с.

    Returns:
        Булева маска длины ряда: ``True`` — точка остаётся.

    Raises:
        ValueError: Неизвестное правило.
    """
    if rule not in DUPLICATE_RULES:
        raise ValueError(f"Правило удаления дублей — одно из {DUPLICATE_RULES}.")
    repeat = np.r_[False, (np.diff(track.lat_deg) == 0.0) & (np.diff(track.lon_deg) == 0.0)]
    if rule == "repeats":
        return ~repeat
    member = repeat | np.r_[repeat[1:], False]
    if rule == "all":
        return ~member
    step_m = np.r_[0.0, np.hypot(np.diff(track.x_m), np.diff(track.y_m))]
    step_s = np.r_[1.0, np.maximum(np.diff(track.time_s), 1e-9)]
    first = member & ~repeat
    # Признак скачка первой точки серии распространяется на всю серию.
    series_id = np.cumsum(first)
    jumped = np.zeros(int(series_id.max()) + 1, dtype=bool)
    jumped[series_id[first]] = (step_m / step_s)[first] > jump_speed_mps
    return ~(member & jumped[series_id])
