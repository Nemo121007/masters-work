"""Протокол оценки на частях разработки: выборки, режимы настройки, запись результатов."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.anomaly_research.data import LABELED_SETS, PROJECT_ROOT, Track, holdout_start_s, load_track
from app.anomaly_research.data import STATUS_STAND
from app.anomaly_research.metrics import (
    anomaly_type_masks,
    confusion_counts,
    evaluate_mask,
    mcc_from_counts,
    type_recalls,
)

# Результаты второго прогона — в отдельном каталоге; таблицы первого прогона (research/results/run_1) не меняются.
RESULTS_DIR = PROJECT_ROOT / "research" / "results" / "run_2"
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


def evaluate_subset(
    track: Track,
    mask: np.ndarray,
    predicted: np.ndarray,
    scored: Optional[np.ndarray] = None,
    decided_at_s: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Метрики маски аномалий, посчитанной онлайн на всём ряду, на части ряда.

    Args:
        track: Ряд судна.
        mask: Маска точек оцениваемой части.
        predicted: Маска точек, отнесённых к аномалии; длина ряда.
        scored: Маска точек с оценкой; ``None`` — все.
        decided_at_s: Моменты решения по точкам, с; ``None`` — в момент точки.

    Returns:
        Словарь метрик ``evaluate_mask``, событийных метрик, полноты по видам аномалий, доли ложных срабатываний
        на стоянках, MCC без спорных точек, признака допустимости по задержке и полей ``n_points``, ``n_anomaly``.
    """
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
    flagged = np.asarray(predicted, dtype=bool)[mask]
    if scored is not None:
        flagged = flagged & np.asarray(scored, dtype=bool)[mask]
    stand = part.status == STATUS_STAND
    metrics["n_stand"] = float(np.count_nonzero(stand))
    metrics["fp_stand_share"] = float(np.mean(flagged[stand])) if stand.any() else float("nan")
    types = anomaly_type_masks(part.time_s, part.x_m, part.y_m, part.truth, part.water)
    metrics.update(type_recalls(flagged, types))
    # Спорная разметка: неподвижные точки в воде внутри эпизодов аномалии (стоянка или застывшая позиция —
    # решает пользователь по картам). MCC без таких точек показывает, сколько от них зависит.
    disputed = types["disputed"]
    kept = ~disputed
    if scored is not None:
        kept &= np.asarray(scored, dtype=bool)[mask]
    metrics["mcc_no_disputed"] = mcc_from_counts(*confusion_counts(flagged[kept], part.truth[kept]))
    metrics["lag_ok"] = float(metrics["decision_lag_max"] <= MAX_DECISION_LAG_S + 1e-6)
    return metrics


def evaluate_track(
    track: Track,
    predicted: np.ndarray,
    scored: Optional[np.ndarray] = None,
    decided_at_s: Optional[np.ndarray] = None,
    sample: str = "dev",
) -> dict[str, float]:
    """Метрики маски на выборке части разработки: ``"val"``, ``"train"`` или ``"dev"`` (см. ``evaluate_subset``)."""
    return evaluate_subset(track, sample_mask(track, sample), predicted, scored, decided_at_s)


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
    """Записывает строки результатов в ``research/results/run_2/<experiment>.csv`` (файл перезаписывается).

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
    wide[("mcc", "median")] = wide["mcc"].drop(columns="mean").median(axis=1)
    wide[("mcc", "min")] = wide["mcc"].drop(columns=["mean", "median"]).min(axis=1)
    # Метод с задержкой решения больше 300 с хотя бы на одном судне в финалисты не проходит.
    wide[("lag", "ok")] = frame.groupby(["method", "regime"], sort=False)["lag_ok"].min()
    return wide.round(3)


def _mcc_curve(scores: np.ndarray, truth: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """MCC правила «оценка больше порога» для каждого кандидата; точки без оценки не учитываются."""
    finite = np.isfinite(scores)
    values, labels = scores[finite], truth[finite]
    order = np.argsort(values)
    values, labels = values[order], labels[order]
    positives_below = np.concatenate(([0], np.cumsum(labels)))
    position = np.searchsorted(values, candidates, side="right")
    fn = positives_below[position].astype(np.float64)
    tn = position - fn
    tp = labels.sum() - fn
    fp = (values.size - position) - tp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(denominator > 0, (tp * tn - fp * fn) / np.where(denominator > 0, denominator, 1.0), 0.0)


def select_score_threshold(parts: list[tuple[np.ndarray, np.ndarray]], n_candidates: int = 400) -> float:
    """Порог оценки аномальности с наибольшим средним MCC по обучающим рядам.

    Args:
        parts: По обучающим рядам — оценки (NaN — без оценки) и маска эталонных аномалий.
        n_candidates: Число кандидатов — квантилей объединённых оценок.

    Returns:
        Порог; решение — «оценка больше порога».
    """
    pooled = np.concatenate([scores[np.isfinite(scores)] for scores, _ in parts])
    low, high = float(pooled.min()), float(pooled.max())
    # Квантили сгущаются там, где много точек, но у переобученной модели слипаются в 0 и 1: добавляется
    # равномерная сетка по размаху оценок (и логарифмическая для положительных оценок).
    grids = [np.quantile(pooled, np.linspace(0.0, 1.0, n_candidates)), np.linspace(low, high, 99)]
    positive = pooled[pooled > 0]
    if positive.size and high > 0:
        grids.append(np.geomspace(float(positive.min()), high, 99))
    candidates = np.unique(np.concatenate(grids))
    total = np.zeros(candidates.size)
    for scores, truth in parts:
        total += _mcc_curve(scores, truth, candidates)
    return float(candidates[int(np.argmax(total))])


def score_rows(
    method: str,
    family: str,
    stands: str,
    scores: dict[str, np.ndarray],
    decided: Optional[dict[str, np.ndarray]] = None,
    note: str = "",
) -> list[dict[str, object]]:
    """Строки результатов метода с оценкой аномальности: порог подбирается в режимах ``lovo`` и ``own``.

    Оценка считается без разметки; от разметки зависит только порог.

    Args:
        method: Название метода.
        family: Семейство методов.
        stands: Режим стоянок.
        scores: По судам — оценки аномальности на части разработки (NaN — точка без оценки).
        decided: По судам — моменты решения, с; ``None`` — в момент точки.
        note: Пояснение (параметры).

    Returns:
        Строки таблицы результатов.
    """
    rows = []
    for vessel, values in scores.items():
        track = dev_track(vessel, stands)
        scored = np.isfinite(values)
        moments = None if decided is None else decided[vessel]
        lovo_parts = [
            (scores[other], dev_track(other, stands).truth) for other in other_sets(vessel) if other in scores
        ]
        train = sample_mask(track, "train")
        for regime, parts in (("lovo", lovo_parts), ("own", [(values[train], track.truth[train])])):
            if not parts or all(not truth.any() for _, truth in parts):
                continue
            tau = select_score_threshold(parts)
            predicted = np.where(scored, values, -np.inf) > tau
            rows += result_rows(
                method, family, regime, stands, track, predicted, scored, moments, f"{note}; порог {tau:.4g}"
            )
    return rows
