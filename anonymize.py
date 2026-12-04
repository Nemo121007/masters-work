"""Анонимизация CSV с GPS-телеметрией: время — от первой записи, координаты — от первой точки с координатами.

Вход — CSV со столбцами ``time``, ``lat``, ``lon`` и прочими (``sat``, ``status``, ``is_water``/``in_water``), которые
переносятся без изменений. Время становится секундами от самой ранней записи; из широты и долготы вычитаются
координаты опорной точки — самой ранней записи, у которой заданы и широта, и долгота. Результат сохраняется рядом
с входом с суффиксом ``_anom``.

Запуск: ``python anonymize.py`` — обрабатывает наборы из ``INPUT_NAMES`` в каталоге ``data/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TIME_COLUMN = "time"
LAT_COLUMN = "lat"
LON_COLUMN = "lon"
OUTPUT_SUFFIX = "_anom"
DATA_DIR = Path(__file__).parent / "data"
INPUT_NAMES = ("1", "2", "3", "test_1", "test_2", "test_3", "test_4", "test_5", "test_6", "test_7")


def time_from_start_s(time: pd.Series) -> pd.Series:
    """Время в секундах от самой ранней записи.

    Числовое время считается секундами; иначе столбец разбирается как дата-время.

    Args:
        time: Столбец времени.

    Returns:
        Секунды от самой ранней записи, ``np.float64``.

    Raises:
        ValueError: Столбец пуст или время не разбирается.
    """
    if time.dropna().empty:
        raise ValueError("Столбец времени пуст.")
    if pd.api.types.is_numeric_dtype(time):
        seconds = time.astype(np.float64)
        return seconds - seconds.min()
    try:
        stamp = pd.to_datetime(time)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Время не разбирается как дата-время: {error}") from error
    return (stamp - stamp.min()).dt.total_seconds().astype(np.float64)


def reference_point(frame: pd.DataFrame) -> tuple[float, float]:
    """Опорная точка: широта и долгота самой ранней записи, у которой заданы обе координаты.

    Берётся одна запись для обеих координат, чтобы сдвиг был сдвигом точки, а не двух разных записей.

    Args:
        frame: Таблица со столбцами ``time``, ``lat``, ``lon``.

    Returns:
        Широта и долгота опорной точки, градусы.

    Raises:
        ValueError: Нет ни одной записи с обеими координатами.
    """
    lat = pd.to_numeric(frame[LAT_COLUMN], errors="coerce")
    lon = pd.to_numeric(frame[LON_COLUMN], errors="coerce")
    valid = lat.notna() & lon.notna()
    if not valid.any():
        raise ValueError("Нет ни одной записи с заданными широтой и долготой.")
    # Позиция по возрастанию времени, а не метка строки: после отбора записей метки идут с пропусками.
    order = np.argsort(time_from_start_s(frame[TIME_COLUMN]).to_numpy()[valid.to_numpy()], kind="mergesort")
    first = int(order[0])
    return float(lat[valid].iloc[first]), float(lon[valid].iloc[first])


def shifted(values: pd.Series, origin: float) -> pd.Series:
    """Числовой столбец минус ``origin``; нечисловые значения и пропуски остаются пропусками.

    Args:
        values: Столбец координаты.
        origin: Вычитаемое значение, градусы.

    Returns:
        Сдвинутый столбец, ``np.float64``.
    """
    return pd.to_numeric(values, errors="coerce").astype(np.float64) - origin


def anonymize(frame: pd.DataFrame) -> pd.DataFrame:
    """Анонимизирует таблицу: время — от первой записи, широта и долгота — от опорной точки.

    Args:
        frame: Таблица со столбцами ``time``, ``lat``, ``lon``; остальные столбцы не меняются.

    Returns:
        Новая таблица того же состава и порядка столбцов.

    Raises:
        ValueError: Нет обязательного столбца или ни одной записи с координатами.
    """
    missing = [name for name in (TIME_COLUMN, LAT_COLUMN, LON_COLUMN) if name not in frame.columns]
    if missing:
        raise ValueError(f"Нет обязательных столбцов: {', '.join(missing)}.")
    result = frame.copy()
    result[TIME_COLUMN] = time_from_start_s(frame[TIME_COLUMN])
    origin_lat, origin_lon = reference_point(frame)
    result[LAT_COLUMN] = shifted(frame[LAT_COLUMN], origin_lat)
    result[LON_COLUMN] = shifted(frame[LON_COLUMN], origin_lon)
    return result


def output_path(input_path: Path) -> Path:
    """Путь результата: имя входа с суффиксом ``_anom`` в том же каталоге.

    Args:
        input_path: Путь к входному CSV.

    Returns:
        Путь к выходному CSV.
    """
    return input_path.with_name(f"{input_path.stem}{OUTPUT_SUFFIX}{input_path.suffix}")


def main() -> None:
    """Анонимизирует наборы ``INPUT_NAMES`` из ``data/``; отсутствующий файл пропускается с сообщением."""
    for name in INPUT_NAMES:
        path = DATA_DIR / f"{name}.csv"
        if not path.is_file():
            print(f"Пропущен, файла нет: {path}")
            continue
        result = anonymize(pd.read_csv(path))
        target = output_path(path)
        result.to_csv(target, index=False)
        print(f"Сохранено: {target} ({len(result):,} строк).".replace(",", " "))


if __name__ == "__main__":
    main()
