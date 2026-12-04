"""Протокол оценки на частях разработки: выборки, режимы настройки, запись результатов."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.anomaly_research.data import LABELED_SETS, PROJECT_ROOT, Track, holdout_start_s, load_track
from app.anomaly_research.metrics import evaluate_mask

RESULTS_DIR = PROJECT_ROOT / "research" / "results"
TRAIN_END_SHARE = 0.4
HOLDOUT_SHARE = 0.7
MAX_DECISION_LAG_S = 300.0
REGIMES = ("zero", "lovo", "own")
SAMPLES = ("val", "dev")


@lru_cache(maxsize=None)
def dev_track(name: str, stands: str = "keep") -> Track:
    """Часть разработки размеченного набора (кэшируется).

    Args:
        name: Имя размеченного набора.
        stands: ``"keep"`` — стоянки в ряду как штатные точки, ``"drop"`` — удалены.

    Returns:
        Ряд части разработки.
    """
    return load_track(name, part="dev", stands=stands)


@lru_cache(maxsize=None)
def train_end_s(name: str) -> float:
    """Граница обучающей части внутри части разработки: 0.4 наибольшего времени набора, с."""
    return holdout_start_s(name) / HOLDOUT_SHARE * TRAIN_END_SHARE


def sample_mask(track: Track, sample: str) -> np.ndarray:
    """Маска точек выборки внутри части разработки.

    Args:
        track: Ряд части разработки.
        sample: ``"train"`` — время меньше границы 0.4, ``"val"`` — не меньше, ``"dev"`` — вся часть.

    Returns:
        Булева маска длины ряда.

    Raises:
        ValueError: Неизвестная выборка.
    """
    if sample == "dev":
        return np.ones(len(track), dtype=bool)
    if sample not in ("train", "val"):
        raise ValueError(f"Неизвестная выборка: {sample}.")
    before = track.time_s < train_end_s(track.name)
    return before if sample == "train" else ~before


def other_sets(name: str) -> tuple[str, ...]:
    """Размеченные наборы, кроме ``name`` (обучение в режиме «без одного судна»)."""
    return tuple(other for other in LABELED_SETS if other != name)


def evaluate_track(
    track: Track,
    predicted: np.ndarray,
    scored: Optional[np.ndarray] = None,
    decided_at_s: Optional[np.ndarray] = None,
    sample: str = "dev",
) -> dict[str, float]:
    """Метрики маски аномалий, посчитанной онлайн на всей части разработки, на выборке этой части.

    Args:
        track: Ряд части разработки.
        predicted: Маска точек, отнесённых к аномалии; длина ряда.
        scored: Маска точек с оценкой; ``None`` — все.
        decided_at_s: Моменты решения по точкам, с; ``None`` — в момент точки.
        sample: Выборка: ``"val"``, ``"train"`` или ``"dev"``.

    Returns:
        Словарь метрик ``evaluate_mask`` и поля ``n_points``, ``n_anomaly``.
    """
    mask = sample_mask(track, sample)
    part = track.subset(mask)
    metrics = evaluate_mask(
        part.time_s,
        part.x_m,
        part.y_m,
        part.truth,
        np.asarray(predicted, dtype=bool)[mask],
        None if scored is None else np.asarray(scored, dtype=bool)[mask],
        None if decided_at_s is None else np.asarray(decided_at_s, dtype=np.float64)[mask],
    )
    metrics["n_points"] = float(len(part))
    metrics["n_anomaly"] = float(np.count_nonzero(part.truth))
    return metrics


def result_rows(
    method: str,
    family: str,
    regime: str,
    stands: str,
    track: Track,
    predicted: np.ndarray,
    scored: Optional[np.ndarray] = None,
    decided_at_s: Optional[np.ndarray] = None,
    note: str = "",
) -> list[dict[str, object]]:
    """Строки таблицы результатов метода на одном судне: выборки ``val`` и ``dev``.

    В режиме ``own`` модель настроена на обучающей части того же судна, поэтому считается только ``val``.

    Args:
        method: Название метода.
        family: Семейство методов.
        regime: Режим настройки: ``zero`` — без настройки, ``lovo`` — на двух других судах, ``own`` — на
            обучающей части того же судна.
        stands: Режим стоянок ряда.
        track: Ряд части разработки.
        predicted: Маска точек, отнесённых к аномалии.
        scored: Маска точек с оценкой; ``None`` — все.
        decided_at_s: Моменты решения, с; ``None`` — в момент точки.
        note: Пояснение (параметры).

    Returns:
        Список строк с описанием прогона и метриками.
    """
    samples = ("val",) if regime == "own" else SAMPLES
    rows = []
    for sample in samples:
        row = {
            "method": method,
            "family": family,
            "regime": regime,
            "stands": stands,
            "vessel": track.name,
            "sample": sample,
        }
        row.update(evaluate_track(track, predicted, scored, decided_at_s, sample))
        row["note"] = note
        rows.append(row)
    return rows


def save_results(rows: list[dict[str, object]], experiment: str) -> Path:
    """Записывает строки результатов в ``research/results/<experiment>.csv`` (файл перезаписывается).

    Args:
        rows: Строки ``result_rows``.
        experiment: Имя эксперимента.

    Returns:
        Путь к файлу.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{experiment}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    return path


def summary_table(rows: list[dict[str, object]], sample: str = "val", stands: str = "keep") -> pd.DataFrame:
    """Сводка по методам: MCC и доля ложных срабатываний по судам, средний MCC.

    Args:
        rows: Строки ``result_rows``.
        sample: Выборка.
        stands: Режим стоянок.

    Returns:
        Таблица: строка — метод и режим; столбцы — суда.
    """
    frame = pd.DataFrame(rows)
    frame = frame[(frame["sample"] == sample) & (frame["stands"] == stands)]
    wide = frame.pivot_table(
        index=["method", "regime"], columns="vessel", values=["mcc", "recall", "fp_share"], sort=False
    )
    wide[("mcc", "mean")] = wide["mcc"].mean(axis=1)
    return wide.round(3)
