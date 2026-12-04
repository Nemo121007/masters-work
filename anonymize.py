"""Анонимизация CSV с GPS-телеметрией: время — от первой записи, координаты — от медианы.

Вход — CSV со столбцами как у ``data/2_clean.csv`` без ``status``: ``time``, ``lat``, ``lon`` и прочие (``sat``,
``is_water``), которые переносятся без изменений. Время становится секундами от самой ранней записи, из широты
и долготы вычитаются их медианы. Результат сохраняется рядом с входом с суффиксом ``_anom``.

Запуск: ``python anonymize.py data/4.csv`` → ``data/4_anom.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TIME_COLUMN = "time"
LAT_COLUMN = "lat"
LON_COLUMN = "lon"
OUTPUT_SUFFIX = "_anom"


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


def centered_by_median(values: pd.Series) -> pd.Series:
    """Значения минус их медиана (пропуски медиану не меняют и остаются пропусками).

    Args:
        values: Числовой столбец.

    Returns:
        Центрированный столбец, ``np.float64``.

    Raises:
        ValueError: В столбце нет числовых значений.
    """
    numeric = pd.to_numeric(values, errors="coerce").astype(np.float64)
    if numeric.dropna().empty:
        raise ValueError(f"В столбце «{values.name}» нет числовых значений.")
    return numeric - numeric.median()


def anonymize(frame: pd.DataFrame) -> pd.DataFrame:
    """Анонимизирует таблицу: время — от первой записи, широта и долгота — от своих медиан.

    Args:
        frame: Таблица со столбцами ``time``, ``lat``, ``lon``; остальные столбцы не меняются.

    Returns:
        Новая таблица того же состава и порядка столбцов.

    Raises:
        ValueError: Нет обязательного столбца.
    """
    missing = [name for name in (TIME_COLUMN, LAT_COLUMN, LON_COLUMN) if name not in frame.columns]
    if missing:
        raise ValueError(f"Нет обязательных столбцов: {', '.join(missing)}.")
    result = frame.copy()
    result[TIME_COLUMN] = time_from_start_s(frame[TIME_COLUMN])
    result[LAT_COLUMN] = centered_by_median(frame[LAT_COLUMN])
    result[LON_COLUMN] = centered_by_median(frame[LON_COLUMN])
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
    """Читает CSV из аргумента командной строки и сохраняет анонимизированную копию."""
    parser = argparse.ArgumentParser(description="Анонимизация CSV с GPS-телеметрией.")
    parser.add_argument("path", type=Path, help="Входной CSV: time, lat, lon и прочие столбцы.")
    args = parser.parse_args()
    if not args.path.is_file():
        raise SystemExit(f"Файл не найден: {args.path}")
    result = anonymize(pd.read_csv(args.path))
    target = output_path(args.path)
    result.to_csv(target, index=False)
    print(f"Сохранено: {target} ({len(result):,} строк).".replace(",", " "))


if __name__ == "__main__":
    main()
