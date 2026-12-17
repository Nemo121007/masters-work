"""Общие функции четвёртого захода: единые настройки методов для всех судов.

Детектор проходит весь ряд судна подряд. Выборка задаёт обучающую и оцениваемую части ряда по времени:

- ``val`` — обучение на времени меньше 0.4 наибольшего времени набора, оценка на 0.4–0.7;
- ``holdout`` — обучение на части разработки (меньше 0.7), оценка на отложенной части;
- ``block2`` … ``block5`` — пять равных по времени блоков, обучение на всех предыдущих блоках.

Режим ``common`` — одна конфигурация метода (параметры, порог, веса модели) на три судна, выбранная по
наибольшему среднему по судам MCC на обучающих частях; режим ``fixed`` — значения, заданные вручную.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_holdout as second  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    PROJECT_ROOT,
    Track,
    holdout_start_s,
)
from app.anomaly_research.protocol import evaluate_subset  # noqa: E402  pylint: disable=wrong-import-position

RESULTS_DIR = PROJECT_ROOT / "research" / "results" / "run_4"
FIGURES_DIR = PROJECT_ROOT / "research" / "figures" / "run_4"
PARTS_DIR = PROJECT_ROOT / "research" / "tmp" / "run4"
SPLITS = ("val", "holdout", "block2", "block3", "block4", "block5")
STANDS = "keep"
TRAIN_SHARE, HOLDOUT_SHARE, N_BLOCKS = 0.4, 0.7, 5
DECISION_LAG_S = 300.0
COORDS, SENSORS = "координаты", "спутники и вода"
FEATURE_SETS = (COORDS, SENSORS)
SEED = 0


def full_track(vessel: str) -> Track:
    """Весь ряд размеченного судна со стоянками (кэш в процессе)."""
    return second.full_track(vessel, STANDS)


def split_masks(track: Track, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Маски обучающей и оцениваемой частей ряда для выборки.

    Args:
        track: Весь ряд размеченного судна.
        split: Выборка из ``SPLITS``.

    Returns:
        Маска обучающей части и маска оцениваемой части.

    Raises:
        ValueError: Неизвестная выборка.
    """
    if split not in SPLITS:
        raise ValueError(f"Выборка — одна из {SPLITS}.")
    total_s = holdout_start_s(track.name) / HOLDOUT_SHARE
    time_s = track.time_s
    if split == "val":
        return time_s < TRAIN_SHARE * total_s, (time_s >= TRAIN_SHARE * total_s) & (
            time_s < holdout_start_s(track.name)
        )
    if split == "holdout":
        return time_s < holdout_start_s(track.name), time_s >= holdout_start_s(track.name)
    block = int(split[-1])
    first_s, last_s = (block - 1) * total_s / N_BLOCKS, block * total_s / N_BLOCKS
    evaluated = time_s >= first_s
    if block < N_BLOCKS:
        evaluated &= time_s < last_s
    return time_s < first_s, evaluated


def mcc_curve(
    scores: np.ndarray, truth: np.ndarray, candidates: np.ndarray, forced: Optional[np.ndarray] = None
) -> np.ndarray:
    """MCC правила «оценка больше порога или точка в маске ``forced``» для каждого кандидата порога.

    Точки без оценки (NaN) вне ``forced`` не учитываются.

    Args:
        scores: Оценки аномальности (N,).
        truth: Маска эталонных аномалий (N,).
        candidates: Кандидаты порога (C,).
        forced: Маска точек, отнесённых к аномалии при любом пороге; ``None`` — таких нет.

    Returns:
        MCC по кандидатам (C,).
    """
    forced = np.zeros(scores.size, dtype=bool) if forced is None else np.asarray(forced, dtype=bool)
    free = np.isfinite(scores) & ~forced
    values, labels = scores[free], truth[free]
    order = np.argsort(values)
    values, labels = values[order], labels[order]
    positives_below = np.concatenate(([0], np.cumsum(labels)))
    position = np.searchsorted(values, candidates, side="right")
    fn = positives_below[position].astype(np.float64)
    tn = position - fn
    tp = labels.sum() - fn + np.count_nonzero(truth[forced])
    fp = (values.size - position) - (labels.sum() - fn) + np.count_nonzero(~truth[forced])
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(denominator > 0, (tp * tn - fp * fn) / np.where(denominator > 0, denominator, 1.0), 0.0)


def mask_mcc(predicted: np.ndarray, truth: np.ndarray, scored: Optional[np.ndarray] = None) -> float:
    """MCC маски аномалий на точках с оценкой."""
    if scored is not None:
        predicted, truth = predicted[scored], truth[scored]
    return second.mcc_of(predicted, truth)


def select_threshold(
    parts: list[tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]], n_candidates: int = 400
) -> tuple[float, float]:
    """Общий порог оценки с наибольшим средним по судам MCC на обучающих частях.

    Args:
        parts: По судам — оценки обучающей части (NaN — без оценки), маска эталонных аномалий и маска точек,
            отнесённых к аномалии при любом пороге (или ``None``).
        n_candidates: Число кандидатов — квантилей объединённых оценок.

    Returns:
        Порог (решение — «оценка больше порога») и средний по судам MCC на обучающих частях.
    """
    pooled = np.concatenate([scores[np.isfinite(scores)] for scores, _, _ in parts])
    low, high = float(pooled.min()), float(pooled.max())
    grids = [np.quantile(pooled, np.linspace(0.0, 1.0, n_candidates)), np.linspace(low, high, 99)]
    positive = pooled[pooled > 0]
    if positive.size and high > 0:
        grids.append(np.geomspace(float(positive.min()), high, 99))
    candidates = np.unique(np.concatenate(grids))
    total = np.zeros(candidates.size)
    for scores, truth, forced in parts:
        total += mcc_curve(scores, truth, candidates, forced)
    best = int(np.argmax(total))
    return float(candidates[best]), float(total[best] / len(parts))


def result_row(
    method: str,
    family: str,
    features: str,
    regime: str,
    split: str,
    track: Track,
    predicted: np.ndarray,
    scored: Optional[np.ndarray] = None,
    decided: Optional[np.ndarray] = None,
    note: str = "",
    seed: int = 0,
) -> dict[str, object]:
    """Строка результатов: метрики маски аномалий на оцениваемой части ряда.

    Args:
        method: Название метода.
        family: Класс методов.
        features: Набор признаков из ``FEATURE_SETS``.
        regime: ``common`` или ``fixed``.
        split: Выборка из ``SPLITS``.
        track: Весь ряд судна.
        predicted: Маска точек, отнесённых к аномалии, длина ряда.
        scored: Маска точек с оценкой; ``None`` — все.
        decided: Моменты решения, с; ``None`` — в момент точки.
        note: Пояснение (выбранные параметры).
        seed: Номер запуска (для моделей со случайным начальным значением).

    Returns:
        Строка с описанием прогона и метриками.
    """
    train, evaluated = split_masks(track, split)
    row = {
        "method": method,
        "family": family,
        "features": features,
        "regime": regime,
        "sample": split,
        "vessel": track.name,
        "seed": seed,
    }
    row.update(evaluate_subset(track, evaluated, predicted, scored, decided))
    row["train_mcc"] = mask_mcc(np.asarray(predicted, dtype=bool)[train], track.truth[train], None)
    row["note"] = note
    return row


def save_part(rows: list[dict[str, object]], name: str) -> Path:
    """Записывает строки задания во временный файл ``research/tmp/run4/<name>.csv`` (для сборки и перезапуска)."""
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PARTS_DIR / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    return path


def collect(prefix: str, experiment: str) -> pd.DataFrame:
    """Собирает временные файлы с префиксом ``prefix`` в ``research/results/run_4/<experiment>.csv``.

    Args:
        prefix: Префикс имён временных файлов.
        experiment: Имя таблицы результатов.

    Returns:
        Собранная таблица.
    """
    files = sorted(PARTS_DIR.glob(f"{prefix}*.csv"))
    frame = pd.concat([pd.read_csv(file, dtype={"vessel": str}) for file in files], ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS_DIR / f"{experiment}.csv", index=False, float_format="%.6g")
    return frame


def summary(frame: pd.DataFrame, sample: str = "val") -> pd.DataFrame:
    """Сводка выборки: MCC по судам, средний и наименьший по судам; запуски одной модели усредняются.

    Args:
        frame: Таблица результатов.
        sample: Выборка или ``blocks`` — среднее по блокам 2–5.

    Returns:
        Таблица: строка — метод, набор признаков и режим.
    """
    samples = [name for name in SPLITS if name.startswith("block")] if sample == "blocks" else [sample]
    part = frame[frame["sample"].isin(samples)]
    keys = ["family", "method", "features", "regime"]
    wide = part.groupby(keys + ["vessel"], sort=False)["mcc"].mean().unstack("vessel")
    vessels = list(wide.columns)
    wide["mean"], wide["min"] = wide[vessels].mean(axis=1), wide[vessels].min(axis=1)
    by_seed = part.groupby(keys + ["seed"], sort=False)["mcc"].mean().groupby(keys, sort=False)
    wide["seed_range"] = by_seed.max() - by_seed.min()
    extra = part.groupby(keys, sort=False).agg(
        episodes_5min=("episode_recall_5min", "mean"),
        false_per_day=("false_episodes_per_day", "mean"),
        no_disputed=("mcc_no_disputed", "mean"),
        lag_ok=("lag_ok", "min"),
    )
    return wide.join(extra).round(3)


__all__ = ["LABELED_SETS", "full_track", "split_masks", "select_threshold", "result_row", "save_part", "collect"]
