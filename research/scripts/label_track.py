"""Подготовка разметки нового судна: аудит CSV, кандидаты на аномалии и карточки для просмотра.

Запуск из корня проекта: ``python research/scripts/label_track.py data/<файл>.csv
--out research/labeling/<имя>``. Исходный CSV не изменяется. Скрипт создаёт:
- ``audit.md`` — сводку проверки файла и найденных признаков;
- ``zero_blocks.csv`` — блоки нулевых координат ``(0, 0)``;
- ``candidates.csv`` — сгруппированные эпизоды-кандидаты на аномалию;
- ``cases/case_XXX.png`` — карточки первых кандидатов (карта + скорость/спутники);
- ``overview.png`` — обзор траектории с кандидатами и нулевыми точками.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import app.viz.track_osm as osm_mod  # noqa: E402  pylint: disable=wrong-import-position
from app.viz.track_osm import (  # noqa: E402  pylint: disable=wrong-import-position
    _draw_basemap,
    _limits_from_bbox,
    _load_basemap,
)
from PIL import Image  # noqa: E402  pylint: disable=wrong-import-position

EARTH_RADIUS_M = 6_371_000.0
REGION_DISTANCE_M = 2_000_000.0
SPATIAL_SPLIT_M = 200_000.0
SPEED_LIMIT_MPS = 15.0
ACCEL_LIMIT_MPS2 = 1.5
LOW_SAT = 3.0
EPISODE_GAP_S = 1800.0
CONTEXT_S = 1800.0
PLOT_DPI = 120
OSM_RETRIES = 3
TILE_CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "osm_tiles"
TILE_ATTEMPTS = 12


def install_robust_tile_downloader() -> None:
    """Оборачивает загрузку тайла: дисковый кэш и повторы при обрывах сети."""
    original = osm_mod._download_tile

    def download(zoom: int, x_tile: int, y_tile: int) -> np.ndarray:
        key = (zoom, x_tile, y_tile)
        cached = osm_mod._TILE_MEMORY.get(key)
        if cached is not None:
            return cached
        path = TILE_CACHE_DIR / str(zoom) / str(x_tile) / f"{y_tile}.png"
        if path.is_file():
            image = np.asarray(Image.open(path).convert("RGB"))
            osm_mod._TILE_MEMORY[key] = image
            return image
        last_error: Optional[BaseException] = None
        for attempt in range(TILE_ATTEMPTS):
            try:
                time.sleep(0.05)
                image = original(zoom, x_tile, y_tile)
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(path)
                return image
            except Exception as error:  # noqa: BLE001
                last_error = error
                time.sleep(min(0.5 * (1.5 ** attempt), 4.0))
        raise OSError(f"OSM tile {zoom}/{x_tile}/{y_tile} unavailable: {last_error}")

    osm_mod._download_tile = download


def haversine_m(lat1_deg: np.ndarray, lon1_deg: np.ndarray, lat2_deg: np.ndarray, lon2_deg: np.ndarray) -> np.ndarray:
    """Расстояние по большой окружности, м."""
    lat1, lat2 = np.deg2rad(lat1_deg), np.deg2rad(lat2_deg)
    half_lat = (lat2 - lat1) / 2.0
    half_lon = np.deg2rad(np.asarray(lon2_deg) - np.asarray(lon1_deg)) / 2.0
    chord = np.sin(half_lat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(half_lon) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(chord, 0.0, 1.0)))


def load_dataset(path: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Читает CSV и считает базовые массивы."""
    frame = pd.read_csv(path, low_memory=False)
    lower = {column.lower(): column for column in frame.columns}
    time_column = next((lower[name] for name in ("time", "timestamp") if name in lower), None)
    lat_column = next((lower[name] for name in ("lat", "latitude") if name in lower), None)
    lon_column = next((lower[name] for name in ("lon", "lng", "longitude") if name in lower), None)
    if time_column is None or lat_column is None or lon_column is None:
        raise ValueError(f"{path}: нужны колонки time, lat, lon; есть {list(frame.columns)}")
    timestamps = pd.to_datetime(frame[time_column], errors="coerce")
    sec = (timestamps - timestamps.min()).dt.total_seconds().to_numpy(dtype=np.float64)
    lat = pd.to_numeric(frame[lat_column], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(frame[lon_column], errors="coerce").to_numpy(dtype=np.float64)
    sat = (
        pd.to_numeric(frame[lower["sat"]], errors="coerce").to_numpy(dtype=np.float64)
        if "sat" in lower
        else np.full(len(frame), np.nan)
    )
    water_column = next((lower[name] for name in ("in_water", "is_water", "water") if name in lower), None)
    if water_column is None:
        water = np.zeros(len(frame), dtype=bool)
    else:
        values = frame[water_column]
        if values.dtype != bool:
            values = values.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
        water = values.fillna(False).to_numpy(dtype=bool)
    arrays = {
        "time": timestamps.to_numpy(),
        "sec": sec,
        "lat": lat,
        "lon": lon,
        "sat": sat,
        "water": water,
    }
    return frame, arrays


def zero_mask(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Маска недопустимых координат (NaN или (0, 0))."""
    lat, lon = arrays["lat"], arrays["lon"]
    return ~np.isfinite(lat) | ~np.isfinite(lon) | ((lat == 0.0) & (lon == 0.0))


def kinematic_flags(arrays: dict[str, np.ndarray], valid: np.ndarray) -> dict[str, np.ndarray]:
    """Признаки нестабильной кинематики на последовательных валидных точках."""
    idx = np.flatnonzero(valid)
    lat, lon, sec = arrays["lat"][idx], arrays["lon"][idx], arrays["sec"][idx]
    lat0 = np.deg2rad(float(np.median(lat)))
    x = lon * 111_320.0 * np.cos(lat0)
    y = lat * 111_320.0
    dt = np.diff(sec)
    distance = np.hypot(np.diff(x), np.diff(y))
    speed = np.full(len(dt), np.nan, dtype=np.float64)
    positive = dt > 0
    speed[positive] = distance[positive] / dt[positive]
    vx = np.full(len(dt), np.nan, dtype=np.float64)
    vy = np.full(len(dt), np.nan, dtype=np.float64)
    vx[positive] = np.diff(x)[positive] / dt[positive]
    vy[positive] = np.diff(y)[positive] / dt[positive]
    acceleration = np.full(len(dt), np.nan, dtype=np.float64)
    if len(dt) > 1:
        acc_dt = np.maximum(dt[1:], 1e-6)
        acc_raw = np.hypot(vx[1:] - vx[:-1], vy[1:] - vy[:-1]) / acc_dt
        acceleration[1:] = np.where((dt[:-1] <= 180.0) & (dt[1:] <= 180.0), acc_raw, np.nan)
    speed_edge = np.zeros(len(arrays["lat"]), dtype=bool)
    accel_point = np.zeros(len(arrays["lat"]), dtype=bool)
    fast = np.isfinite(speed) & (speed > SPEED_LIMIT_MPS)
    speed_edge[idx[:-1][fast]] = True
    speed_edge[idx[1:][fast]] = True
    acc_high = np.isfinite(acceleration) & (acceleration > ACCEL_LIMIT_MPS2)
    accel_point[idx[1:-1][acc_high[1:]]] = True
    return {
        "speed_edge": speed_edge,
        "accel_point": accel_point,
        "speed": speed,
        "acceleration": acceleration,
        "idx": idx,
    }


def region_flags(arrays: dict[str, np.ndarray], valid: np.ndarray, bbox: Optional[tuple[float, float, float, float]]) -> np.ndarray:
    """Точки вне основного района (bbox: запад, юг, восток, север)."""
    if bbox is None:
        lat, lon = arrays["lat"][valid], arrays["lon"][valid]
        med_lat, med_lon = float(np.median(lat)), float(np.median(lon))
        distance = haversine_m(lat, lon, med_lat, med_lon)
        flagged = np.zeros(len(valid), dtype=bool)
        flagged[np.flatnonzero(valid)] = distance > REGION_DISTANCE_M
        return flagged
    west, south, east, north = bbox
    inside = (
        valid
        & (arrays["lon"] >= west)
        & (arrays["lon"] <= east)
        & (arrays["lat"] >= south)
        & (arrays["lat"] <= north)
    )
    return valid & ~inside


def episodes(mask: np.ndarray, sec: np.ndarray, gap_s: Optional[float]) -> list[tuple[int, int, int]]:
    """Непрерывные по индексу или по времени эпизоды маски: (первый, последний, число точек)."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    if gap_s is None:
        splits = np.flatnonzero(np.diff(idx) > 1) + 1
    else:
        splits = np.flatnonzero(np.diff(sec[idx]) > gap_s) + 1
    groups = np.split(idx, splits)
    return [(int(group[0]), int(group[-1]), int(group.size)) for group in groups]


def write_audit(
    path: Path,
    csv_path: Path,
    arrays: dict[str, np.ndarray],
    valid: np.ndarray,
    flags: dict[str, Any],
    bbox: Optional[tuple[float, float, float, float]],
) -> None:
    """Записывает текстовую сводку аудита."""
    sec, sat, water = (arrays[key] for key in ("sec", "sat", "water"))
    zero = zero_mask(arrays)
    dt = np.diff(sec)
    region_text = (
        f"bbox lon {bbox[0]:g}–{bbox[2]:g}, lat {bbox[1]:g}–{bbox[3]:g}"
        if bbox is not None
        else f"расстояние >{REGION_DISTANCE_M / 1000:.0f} км от медианы"
    )
    auto_anomaly = zero | flags["region"]
    text = f"""# Аудит `{csv_path.name}`

- Строк: {len(sec):,}; период: {arrays['time'][0]} — {arrays['time'][-1]} ({(sec[-1] - sec[0]) / 86400:.2f} сут).
- Время монотонно: {bool(np.all(dt >= 0))}; дубликатов времени: {int((dt == 0).sum())}; разрывов >180 с: {int((dt > 180).sum())}.
- Координаты: валидных {int(valid.sum()):,}, нулевых/пропущенных {int(zero.sum()):,} ({zero.mean():.2%}).
- `in_water=False`: {int((~water).sum()):,}; из них валидных координат: {int(((~water) & valid).sum()):,}.
- Спутники: медиана {np.nanmedian(sat):.0f}; <3: {int((sat < 3).sum()):,} (в т.ч. нулевые координаты).
- Шаг времени (с): медиана {np.median(dt):.2f}, 95% {np.percentile(dt, 95):.2f}, максимум {dt.max():.1f}.
- Основной район: {region_text}; вне него валидных точек {int(flags['region'].sum()):,} — априорно `anomaly`.
- Нулевые координаты `(0,0)`: {int(zero.sum()):,} — априорно `anomaly`. Итого априорных аномалий: {int(auto_anomaly.sum()):,} ({auto_anomaly.mean():.2%}).
- Кандидаты кинематики: скорость >{SPEED_LIMIT_MPS:g} м/с — {int(flags['speed_edge'].sum()):,} точек; ускорение >{ACCEL_LIMIT_MPS2:g} м/с² — {int(flags['accel_point'].sum()):,}.
- Низкие спутники (0 < sat < {LOW_SAT:g}) среди валидных: {int((valid & (sat > 0) & (sat < LOW_SAT)).sum()):,}.
- Блоки нулевых координат: {len(flags['zero_groups']):,}; кандидаты-эпизоды (без нулевых): {len(flags['candidate_groups']):,}.
"""
    path.write_text(text, encoding="utf-8")


def write_marked_dataset(
    source: Path,
    output: Path,
    arrays: dict[str, np.ndarray],
    region: np.ndarray,
) -> None:
    """Копирует CSV и добавляет колонку ``status``: anomaly для (0,0) и вне региона, пусто для остальных."""
    zero = zero_mask(arrays)
    anomaly = zero | region
    source_lines = source.read_bytes().splitlines(keepends=True)
    if len(source_lines) != len(arrays["lat"]) + 1:
        raise ValueError(f"Число строк CSV не совпадает с данными: {len(source_lines)} != {len(arrays['lat']) + 1}")
    header = source_lines[0]
    header_body = header.rstrip(b"\r\n")
    header_end = header[len(header_body):]
    result = bytearray(header_body + b",status" + header_end)
    for index, line in enumerate(source_lines[1:]):
        body = line.rstrip(b"\r\n")
        ending = line[len(body):]
        suffix = b",anomaly" if anomaly[index] else b","
        result.extend(body + suffix + ending)
    output.write_bytes(bytes(result))


def save_zero_blocks(path: Path, arrays: dict[str, np.ndarray], zero: np.ndarray) -> pd.DataFrame:
    """Сохраняет эпизоды нулевых координат."""
    rows = []
    for number, (first, last, count) in enumerate(episodes(zero, arrays["sec"], None), start=1):
        rows.append(
            {
                "zero_id": number,
                "row_start_0": first,
                "row_end_0": last,
                "csv_line_start": first + 2,
                "csv_line_end": last + 2,
                "time_start": str(arrays["time"][first]),
                "time_end": str(arrays["time"][last]),
                "duration_s": float(arrays["sec"][last] - arrays["sec"][first]),
                "n_points": count,
                "sat_median": float(np.nanmedian(arrays["sat"][first : last + 1])),
                "water_share": float(arrays["water"][first : last + 1].mean()),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame


def spatial_episodes(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> list[tuple[int, int, int]]:
    """Эпизоды кандидатов: разрыв по времени >30 мин или по расстоянию >200 км."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    if idx.size == 1:
        return [(int(idx[0]), int(idx[0]), 1)]
    sec = arrays["sec"][idx]
    distance = haversine_m(
        arrays["lat"][idx[:-1]], arrays["lon"][idx[:-1]], arrays["lat"][idx[1:]], arrays["lon"][idx[1:]]
    )
    splits = np.flatnonzero((np.diff(sec) > EPISODE_GAP_S) | (distance > SPATIAL_SPLIT_M)) + 1
    groups = np.split(idx, splits)
    return [(int(group[0]), int(group[-1]), int(group.size)) for group in groups]


def build_candidates(arrays: dict[str, np.ndarray], valid: np.ndarray, flags: dict[str, Any]) -> pd.DataFrame:
    """Строит таблицу сгруппированных кандидатов-эпизодов."""
    zero = zero_mask(arrays)
    region = flags["region"]
    speed_edge = flags["speed_edge"]
    accel_point = flags["accel_point"]
    any_flag = (region | speed_edge | accel_point) & ~zero
    groups = spatial_episodes(any_flag, arrays)
    rows = []
    for number, (first, last, count) in enumerate(groups, start=1):
        section = slice(first, last + 1)
        rows.append(
            {
                "case_id": f"case_{number:03d}",
                "row_start_0": first,
                "row_end_0": last,
                "csv_line_start": first + 2,
                "csv_line_end": last + 2,
                "time_start": str(arrays["time"][first]),
                "time_end": str(arrays["time"][last]),
                "duration_s": float(arrays["sec"][last] - arrays["sec"][first]),
                "n_flagged": count,
                "n_region": int(region[section].sum()),
                "n_speed": int(speed_edge[section].sum()),
                "n_accel": int(accel_point[section].sum()),
                "n_zero_inside": int(zero[section].sum()),
                "lat_min": float(np.nanmin(arrays["lat"][section][~zero[section]])) if (~zero[section]).any() else np.nan,
                "lat_max": float(np.nanmax(arrays["lat"][section][~zero[section]])) if (~zero[section]).any() else np.nan,
                "lon_min": float(np.nanmin(arrays["lon"][section][~zero[section]])) if (~zero[section]).any() else np.nan,
                "lon_max": float(np.nanmax(arrays["lon"][section][~zero[section]])) if (~zero[section]).any() else np.nan,
                "sat_median": float(np.nanmedian(arrays["sat"][section])),
                "water_share": float(arrays["water"][section].mean()),
            }
        )
    frame = pd.DataFrame(rows)
    return frame


def load_basemap(west: float, south: float, east: float, north: float) -> Optional[tuple[np.ndarray, tuple]]:
    """Загружает OSM-подложку с повторами; None — сеть недоступна."""
    for attempt in range(OSM_RETRIES):
        basemap = _load_basemap(west, south, east, north)
        if basemap is not None:
            return basemap
        time.sleep(1.0 + attempt)
    return None


def _expand_bbox(lon: np.ndarray, lat: np.ndarray, margin: float = 0.15, min_span: float = 0.04) -> tuple[float, float, float, float]:
    """Границы карты вокруг точек: (запад, юг, восток, север) с запасом."""
    west, east = float(np.min(lon)), float(np.max(lon))
    south, north = float(np.min(lat)), float(np.max(lat))
    lon_span = max(east - west, min_span)
    lat_span = max(north - south, min_span)
    if east - west < min_span:
        mid = (east + west) / 2.0
        west, east = mid - min_span / 2.0, mid + min_span / 2.0
    if north - south < min_span:
        mid = (north + south) / 2.0
        south, north = mid - min_span / 2.0, mid + min_span / 2.0
    return (
        west - margin * lon_span,
        south - margin * lat_span,
        east + margin * lon_span,
        north + margin * lat_span,
    )


def plot_overview(
    path: Path,
    arrays: dict[str, np.ndarray],
    valid: np.ndarray,
    flags: dict[str, Any],
    bbox: Optional[tuple[float, float, float, float]] = None,
) -> None:
    """Обзорный график траектории на OSM-подложке: норма, кандидаты, нулевые точки."""
    zero = zero_mask(arrays)
    anomaly = (flags["region"] | flags["speed_edge"] | flags["accel_point"]) & ~zero
    normal = valid & ~zero & ~anomaly
    if bbox is None:
        west, south, east, north = _expand_bbox(arrays["lon"][valid], arrays["lat"][valid], margin=0.05, min_span=0.1)
    else:
        west, south, east, north = bbox
        west, south, east, north = _expand_bbox(
            np.array([west, east]), np.array([south, north]), margin=0.05, min_span=0.1
        )
    figure, axis = plt.subplots(figsize=(11, 8))
    basemap = load_basemap(west, south, east, north)
    _draw_basemap(axis, basemap, _limits_from_bbox([south, west, north, east]))
    inside = valid & (arrays["lon"] >= west) & (arrays["lon"] <= east) & (arrays["lat"] >= south) & (arrays["lat"] <= north)
    step = max(1, int(normal.sum() // 80_000))
    normal_idx = np.flatnonzero(normal & inside)[::step]
    axis.scatter(arrays["lon"][normal_idx], arrays["lat"][normal_idx], s=1, color="#1f4e79", alpha=0.35, label="точки")
    zero_idx = np.flatnonzero(zero & inside)
    if zero_idx.size:
        zero_idx = zero_idx[:: max(1, zero_idx.size // 10_000)]
        axis.scatter(arrays["lon"][zero_idx], arrays["lat"][zero_idx], s=2, color="#616161", alpha=0.45, label="(0,0)")
    anomaly_idx = np.flatnonzero(anomaly & inside)
    axis.scatter(arrays["lon"][anomaly_idx], arrays["lat"][anomaly_idx], s=10, color="#d62728", alpha=0.85, label="кандидаты")
    axis.set_title(f"Обзор траектории {arrays['time'][0].astype('datetime64[D]')} — {arrays['time'][-1].astype('datetime64[D]')}")
    axis.grid(alpha=0.15)
    axis.legend(markerscale=2, fontsize=8)
    axis.text(1.0, 0.0, "Подложка: OpenStreetMap" if basemap is not None else "OSM недоступна", transform=axis.transAxes, ha="right", va="bottom", fontsize=6, bbox={"facecolor": "white", "alpha": 0.6, "edgecolor": "none"})
    figure.tight_layout()
    figure.savefig(path, dpi=PLOT_DPI)
    plt.close(figure)


def plot_case(
    path: Path,
    arrays: dict[str, np.ndarray],
    valid: np.ndarray,
    flags: dict[str, Any],
    first: int,
    last: int,
    title: str,
    context_s: float = CONTEXT_S,
    bbox_from_context: bool = False,
    min_span: float = 0.04,
) -> None:
    """Карточка кандидата: карта OSM вокруг кластера и график скорости/спутников."""
    zero = zero_mask(arrays)
    region = flags["region"]
    speed_edge = flags["speed_edge"]
    accel_point = flags["accel_point"]
    sec = arrays["sec"]
    anomaly = (region | speed_edge | accel_point) & ~zero
    section = np.zeros(len(sec), dtype=bool)
    section[first : last + 1] = True
    window = (sec >= sec[first] - context_s) & (sec <= sec[last] + context_s)
    flagged_section = section & anomaly
    focus = np.flatnonzero(flagged_section) if flagged_section.any() else np.flatnonzero(section & valid & ~zero)
    if focus.size == 0:
        focus = np.arange(first, last + 1)
    if bbox_from_context:
        context_focus = np.flatnonzero(window & valid & ~zero & ~region)
        if context_focus.size:
            focus = context_focus
    west, south, east, north = _expand_bbox(arrays["lon"][focus], arrays["lat"][focus], min_span=min_span)
    in_bbox = (
        valid
        & (arrays["lon"] >= west)
        & (arrays["lon"] <= east)
        & (arrays["lat"] >= south)
        & (arrays["lat"] <= north)
    )
    context = window & in_bbox & ~zero
    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    basemap = load_basemap(west, south, east, north)
    _draw_basemap(axes[0], basemap, _limits_from_bbox([south, west, north, east]))
    if context.any():
        axes[0].plot(arrays["lon"][context], arrays["lat"][context], color="#3182bd", lw=0.7, alpha=0.55)
        axes[0].scatter(arrays["lon"][context], arrays["lat"][context], s=12, color="#6baed6", alpha=0.7, label="контекст")
    if (context & section).any():
        axes[0].scatter(arrays["lon"][context & section], arrays["lat"][context & section], s=22, color="#fdae6b", alpha=0.85, label="эпизод")
    if (context & section & anomaly).any():
        axes[0].scatter(arrays["lon"][context & section & anomaly], arrays["lat"][context & section & anomaly], s=32, color="#d62728", label="кандидат")
    if (in_bbox & section & zero).any():
        axes[0].scatter(arrays["lon"][in_bbox & section & zero], arrays["lat"][in_bbox & section & zero], s=16, color="#7f7f7f", label="(0,0)")
    axes[0].set_title("Карта OSM вокруг кластера")
    axes[0].legend(fontsize=7, markerscale=1.5, loc="best")
    axes[0].text(
        1.0,
        0.0,
        "Подложка: OpenStreetMap" if basemap is not None else "OSM недоступна",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
        bbox={"facecolor": "white", "alpha": 0.6, "edgecolor": "none"},
    )
    # Скорость по валидным соседним точкам внутри окна и карты (без прыжков через границы).
    idx = flags["idx"]
    speed = flags["speed"]
    edge_ok = in_bbox[idx[:-1]] & in_bbox[idx[1:]] & window[idx[:-1]] & window[idx[1:]]
    speed_plot = np.where(edge_ok, speed, np.nan)
    axes[1].plot((sec[idx[1:]] - sec[first]) / 60.0, speed_plot, color="#4c78a8", lw=0.8, label="скорость, м/с")
    axes[1].axhline(SPEED_LIMIT_MPS, color="#d62728", ls="--", lw=0.8, label=f"{SPEED_LIMIT_MPS:g} м/с")
    window_idx = np.flatnonzero(window & in_bbox)
    axes[1].plot(
        (sec[window_idx] - sec[first]) / 60.0,
        arrays["sat"][window_idx] / 10.0,
        color="#2ca02c",
        lw=0.6,
        alpha=0.6,
        label="sat / 10",
    )
    axes[1].set_xlabel("Время от начала эпизода, мин")
    axes[1].set_ylabel("Скорость, м/с; sat / 10")
    axes[1].set_title("Скорость и спутники")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=PLOT_DPI)
    plt.close(figure)


def main() -> None:
    """Точка входа."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=30, help="Сколько карточек кандидатов построить")
    parser.add_argument(
        "--region-bbox",
        nargs=4,
        type=float,
        default=(125.0, 40.0, 150.0, 62.0),
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="Основной район: запад, юг, восток, север; вне него координаты → anomaly",
    )
    parser.add_argument("--labeled-out", type=Path, help="Куда записать копию CSV с колонкой status")
    args = parser.parse_args()
    install_robust_tile_downloader()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cases_dir = out / "cases_east"
    cases_dir.mkdir(exist_ok=True)
    frame, arrays = load_dataset(args.csv)
    zero = zero_mask(arrays)
    valid = ~zero
    flags = kinematic_flags(arrays, valid)
    bbox = tuple(args.region_bbox)
    flags["region"] = region_flags(arrays, valid, bbox)
    zero_groups = episodes(zero, arrays["sec"], None)
    candidate_mask = (flags["region"] | flags["speed_edge"] | flags["accel_point"]) & valid
    candidate_groups = spatial_episodes(candidate_mask, arrays)
    flags["zero_groups"] = zero_groups
    flags["candidate_groups"] = candidate_groups
    write_audit(out / "audit.md", args.csv, arrays, valid, flags, bbox)
    if args.labeled_out is not None:
        write_marked_dataset(args.csv, args.labeled_out, arrays, flags["region"])
    zero_blocks = save_zero_blocks(out / "zero_blocks.csv", arrays, zero)
    candidates = build_candidates(arrays, valid, flags)
    candidates.to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    east_candidates = candidates[candidates["n_region"] == 0].copy()
    east_candidates.to_csv(out / "candidates_east.csv", index=False, encoding="utf-8-sig")
    plot_overview(out / "overview.png", arrays, valid, flags)
    west_mask, south, east, north = bbox
    east_valid = valid & (arrays["lon"] >= west_mask) & (arrays["lon"] <= east) & (arrays["lat"] >= south) & (arrays["lat"] <= north)
    if east_valid.any():
        plot_overview(
            out / "overview_osm_east.png",
            arrays,
            valid,
            flags,
            bbox=(
                float(arrays["lon"][east_valid].min()),
                float(arrays["lat"][east_valid].min()),
                float(arrays["lon"][east_valid].max()),
                float(arrays["lat"][east_valid].max()),
            ),
        )
    west = valid & ~east_valid
    if west.any():
        plot_overview(
            out / "overview_osm_west.png",
            arrays,
            valid,
            flags,
            bbox=(
                float(arrays["lon"][west].min()),
                float(arrays["lat"][west].min()),
                float(arrays["lon"][west].max()),
                float(arrays["lat"][west].max()),
            ),
        )
    top = east_candidates.sort_values(["n_flagged", "duration_s"], ascending=False).head(args.cases)
    keep_cases = {f"{row.case_id}.png" for row in top.itertuples(index=False)}
    for old_case in cases_dir.glob("*.png"):
        if old_case.name not in keep_cases:
            old_case.unlink()
    for row in top.itertuples(index=False):
        title = (
            f"{row.case_id}: строки {row.csv_line_start}-{row.csv_line_end}; "
            f"{row.time_start} — {row.time_end}; кандидатов {row.n_flagged}"
        )
        plot_case(
            cases_dir / f"{row.case_id}.png",
            arrays,
            valid,
            flags,
            int(row.row_start_0),
            int(row.row_end_0),
            title,
        )
    print(
        json.dumps(
            {
                "rows": len(frame),
                "zero_blocks": len(zero_blocks),
                "candidates_all": len(candidates),
                "candidates_east": len(east_candidates),
            },
            ensure_ascii=False,
        )
    )
    print(out)


if __name__ == "__main__":
    main()
