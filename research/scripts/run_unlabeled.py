"""Финалисты без настройки на неразмеченных судах: показатели без разметки.

Запуск из корня проекта: ``python research/scripts/run_unlabeled.py``. Результат —
``research/results/run_2/unlabeled.csv``. Показатели: доля срабатываний, число эпизодов срабатывания в сутки, доля
переходов между принятыми точками со скоростью выше 25 м/с (остаточная неправдоподобность траектории), длина
траектории по принятым точкам, согласие с двойным фильтром Калмана.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import baselines, filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (
    LABELED_SETS,
    UNLABELED_SETS,
    Track,
    load_track,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.metrics import anomaly_episodes  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (
    dev_track,
    save_results,
    select_score_threshold,
)  # noqa: E402  pylint: disable=wrong-import-position

IMPLAUSIBLE_SPEED_MPS = 25.0
SECONDS_PER_DAY = 86_400.0


def label_free_metrics(track: Track, predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Показатели маски срабатываний без разметки.

    Args:
        track: Ряд судна.
        predicted: Маска точек, отнесённых к аномалии.
        reference: Маска двойного фильтра Калмана для оценки согласия.

    Returns:
        Словарь показателей.
    """
    accepted = ~predicted
    time_s, x_m, y_m = track.time_s[accepted], track.x_m[accepted], track.y_m[accepted]
    step = np.hypot(np.diff(x_m), np.diff(y_m))
    dt = np.diff(time_s)
    speed = np.where(dt > 0, step / np.where(dt > 0, dt, 1.0), 0.0)
    starts, _ = anomaly_episodes(predicted)
    # Заведомо неподвижные точки: за 60 точек ни одного шага больше 5 м (стоянка в порту либо застывшая позиция).
    all_step = np.hypot(np.diff(track.x_m, prepend=track.x_m[0]), np.diff(track.y_m, prepend=track.y_m[0]))
    still = pd.Series(all_step).rolling(60, min_periods=60).max().to_numpy() < 5.0
    days = (track.time_s[-1] - track.time_s[0]) / SECONDS_PER_DAY
    union = np.count_nonzero(predicted | reference)
    return {
        "alarm_share": float(predicted.mean()),
        "alarm_episodes_per_day": starts.size / days,
        "implausible_step_share": float(np.mean(speed > IMPLAUSIBLE_SPEED_MPS)) if speed.size else float("nan"),
        "implausible_steps": float(np.count_nonzero(speed > IMPLAUSIBLE_SPEED_MPS)),
        "accepted_path_km": float(step.sum() / 1000.0),
        "alarm_share_still": float(np.mean(predicted[still])) if still.any() else float("nan"),
        "still_share": float(np.mean(still)),
        "jaccard_with_dual": np.count_nonzero(predicted & reference) / union if union else 1.0,
    }


def vessel_job(name: str, wolf_tau: float) -> list[dict[str, object]]:
    """Маски методов без настройки на неразмеченном судне и их показатели.

    Args:
        name: Имя неразмеченного набора.
        wolf_tau: Порог робастного фильтра WoLF, подобранный на частях разработки трёх размеченных судов.

    Returns:
        Строки таблицы результатов.
    """
    track = load_track(name)
    dual, _ = filters.dual_kalman_detector(track, switch_points=30)
    removed = baselines.sat_water_removed(track)
    low_sat = ~(track.sat >= baselines.MIN_SATELLITES)
    wolf = np.nan_to_num(filters.kalman_scores(track, weighting="imq"), nan=0.0) > wolf_tau
    reference = baselines.REFERENCE_KALMAN
    change = baselines.kalman_change_points(track, reference["sigma_acc"], reference["sigma_meas"], reference["tau"])
    kept = ~removed
    heuristic = np.ones(len(track), dtype=bool)
    if kept.any():
        heuristic[kept] = baselines.heuristic_filter_mask(track.subset(kept))
    bounded, _ = baselines.bounded_interval_mask(track.time_s, change, 20)
    candidate, _ = filters.dual_kalman_detector(track, switch_points=30, water=track.water, candidate_water_share=0.5)
    masks = {
        "Без фильтра": np.zeros(len(track), dtype=bool),
        "Фильтры спутников и воды (признак воды непригоден)": removed,
        "Фильтр спутников (меньше 3)": low_sat,
        "Медианный фильтр": baselines.median_filter_mask(track),
        "Эвристический фильтр (после фильтра воды)": heuristic,
        "Фильтр Калмана с интервалами, ограниченная задержка, параметры kalman_intervals": bounded,
        "Робастный фильтр Калмана WoLF (IMQ)": wolf,
        "Двойной фильтр Калмана": dual,
        "Двойной фильтр Калмана + вода на уровне кандидата (признак воды непригоден)": candidate,
    }
    rows = []
    for method, predicted in masks.items():
        row = {"vessel": name, "method": method, "n_points": len(track), "water_share": float(track.water.mean())}
        row.update(label_free_metrics(track, predicted, dual))
        rows.append(row)
    return rows


def main() -> None:
    """Считает показатели на семи судах и печатает сводку."""
    parts = [(filters.kalman_scores(dev_track(v), weighting="imq"), dev_track(v).truth) for v in LABELED_SETS]
    wolf_tau = select_score_threshold(parts)
    rows = [
        row
        for part in Parallel(n_jobs=3)(delayed(vessel_job)(name, wolf_tau) for name in UNLABELED_SETS)
        for row in part
    ]
    print("Результаты:", save_results(rows, "unlabeled"), f"; порог WoLF {wolf_tau:.4g}")
    frame = pd.DataFrame(rows)
    for key in ("alarm_share", "alarm_episodes_per_day", "implausible_steps", "alarm_share_still", "jaccard_with_dual"):
        print(f"\n{key}")
        print(frame.pivot_table(index="method", columns="vessel", values=key, sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
