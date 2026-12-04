"""Обнаружение смены режима на частях разработки: CUSUM, BOCPD, скрытая марковская модель, интервалы.

Запуск из корня проекта: ``python research/scripts/run_changepoint.py``. Результат —
``research/results/changepoint.csv``.
"""

from __future__ import annotations

# pylint: disable=cell-var-from-loop

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import (
    baselines,
    changepoint,
    filters,
    kinematic,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.features import build_features  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.metrics import (
    mcc_from_counts,
    confusion_counts,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    RESULTS_DIR,
    dev_track,
    other_sets,
    result_rows,
    sample_mask,
    save_results,
    score_rows,
    summary_table,
)

FAMILY = "обнаружение смены режима"
REFERENCE_SPEED_MPS = 15.0
CUSUM_CAP = 30.0
HMM_FEATURES = ["speed_lag1", "speed_lag5", "accel", "turn", "speed_std10", "shape10", "support_v25", "repeat_share10"]
HMM_LAG_POINTS = 20
BOUNDED_DELAY_GRID = (3, 5, 8, 12, 16, 20)
MAX_DECISION_LAG_S = 300.0


def log_speed(track) -> np.ndarray:
    """Логарифм скорости от предыдущей точки ряда."""
    speeds, _ = kinematic.neighbor_speeds(track, np.array([-1]), np.inf)
    return np.log1p(np.nan_to_num(speeds[:, 0], nan=0.0))


def cusum_speed(track):
    """CUSUM по превышению логарифмом скорости опорного значения 15 м/с."""
    return changepoint.cusum_scores(log_speed(track), np.log1p(REFERENCE_SPEED_MPS), CUSUM_CAP)


def cusum_innovation(track):
    """CUSUM по логарифму оценки фильтра Калмана с отвержением и конусом достижимости."""
    nis = filters.kalman_scores(track, weighting="gate", scale=13.8, velocity_sd_cap=5.0)
    return changepoint.cusum_scores(np.log1p(nis), np.log1p(13.8), CUSUM_CAP)


SCORE_METHODS = {
    "CUSUM по скорости": cusum_speed,
    "CUSUM по инновациям фильтра Калмана": cusum_innovation,
    "BOCPD по логарифму скорости": lambda track: changepoint.bocpd_short_run_scores(log_speed(track)),
}


def score_job(method: str, vessel: str, stands: str):
    """Оценка аномальности метода на части разработки судна."""
    return method, vessel, stands, SCORE_METHODS[method](dev_track(vessel, stands))


def hmm_job(regime: str, vessel: str, stands: str, lag: int) -> list[dict[str, object]]:
    """Скрытая марковская модель по разметке: обучение в режиме настройки, оценка на судне.

    Args:
        regime: ``lovo`` или ``own``.
        vessel: Проверяемое судно.
        stands: Режим стоянок.
        lag: Запаздывание сглаживания, точки (0 — прямой фильтр).

    Returns:
        Строки таблицы результатов.
    """

    def features(name: str) -> np.ndarray:
        return build_features(dev_track(name, stands), lookahead=False, sensors=False)[HMM_FEATURES].to_numpy(
            np.float64
        )

    track = dev_track(vessel, stands)
    if regime == "lovo":
        parts = [(features(other), dev_track(other, stands).truth) for other in other_sets(vessel)]
    else:
        train = sample_mask(track, "train")
        parts = [(features(vessel)[train], track.truth[train])]
    if not all(truth.any() and (~truth).any() for _, truth in parts):
        return []
    model = changepoint.SupervisedHmm().fit(parts)
    probability = model.scores(features(vessel), lag)
    decided = None
    if lag:
        edge = np.minimum(np.arange(len(track)) + lag, len(track) - 1)
        decided = track.time_s[edge]
        # Запаздывание по числу точек может превысить 5 минут: такие точки получают решение прямого фильтра.
        late = decided - track.time_s > MAX_DECISION_LAG_S
        if late.any():
            probability = np.where(late, model.scores(features(vessel), 0), probability)
            decided = np.where(late, track.time_s, decided)
    name = "Скрытая марковская модель, " + (f"сглаживание {lag} точек" if lag else "прямой фильтр")
    return result_rows(name, FAMILY, regime, stands, track, probability > 0.5, None, decided)


def bounded_intervals(vessel: str, stands: str, params: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    """Фильтр Калмана с интервалами при ограниченной задержке решения.

    Интервал короче D точек — аномалия; D не больше 20, решение по точке известно, когда после начала её
    интервала пришло D точек или интервал оборвался. D подбирается на обучающих рядах режима.

    Args:
        vessel: Проверяемое судно.
        stands: Режим стоянок.
        params: Параметры фильтра Калмана по режимам (``research/results/baselines_params.json``).

    Returns:
        Строки таблицы результатов.
    """
    rows = []
    track = dev_track(vessel, stands)
    for regime in ("lovo", "own"):
        fitted = params[regime]

        def change_of(name: str) -> np.ndarray:
            return baselines.kalman_change_points(
                dev_track(name, stands), fitted["sigma_acc"], fitted["sigma_meas"], fitted["tau"]
            )

        if regime == "lovo":
            train = [(change_of(other), dev_track(other, stands).truth, None) for other in other_sets(vessel)]
        else:
            train = [(change_of(vessel), track.truth, sample_mask(track, "train"))]
        best_points, best_value = BOUNDED_DELAY_GRID[0], -np.inf
        for points in BOUNDED_DELAY_GRID:
            value = 0.0
            for change, truth, mask in train:
                predicted = baselines.short_interval_mask(change, points)
                if mask is not None:
                    predicted, truth = predicted[mask], truth[mask]
                value += mcc_from_counts(*confusion_counts(predicted, truth))
            if value > best_value:
                best_points, best_value = points, value
        change = change_of(vessel)
        predicted = baselines.short_interval_mask(change, best_points)
        ids = baselines.interval_ids(change)
        starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
        confirm = np.minimum(starts[ids] + best_points - 1, len(track) - 1)
        decided = np.minimum(baselines.interval_decided_at(track.time_s, change), track.time_s[confirm])
        decided = np.maximum(decided, track.time_s)
        rows += result_rows(
            "Фильтр Калмана с интервалами, ограниченная задержка",
            FAMILY,
            regime,
            stands,
            track,
            predicted,
            None,
            decided,
            f"D = {best_points}",
        )
    return rows


def main() -> None:
    """Считает все методы семейства и печатает сводку."""
    with open(RESULTS_DIR / "baselines_params.json", encoding="utf-8") as file:
        kalman_params = json.load(file)
    stand_modes = ("keep", "drop")
    score_jobs = [
        (method, vessel, stands) for stands in stand_modes for method in SCORE_METHODS for vessel in LABELED_SETS
    ]
    outputs = Parallel(n_jobs=5)(delayed(score_job)(*job) for job in score_jobs)
    rows = []
    for stands in stand_modes:
        for method in SCORE_METHODS:
            scores = {vessel: values for name, vessel, mode, values in outputs if name == method and mode == stands}
            rows += score_rows(method, FAMILY, stands, scores)
    hmm_jobs = [
        (regime, vessel, stands, lag)
        for stands in stand_modes
        for regime in ("lovo", "own")
        for vessel in LABELED_SETS
        for lag in (0, HMM_LAG_POINTS)
    ]
    for part in Parallel(n_jobs=5)(delayed(hmm_job)(*job) for job in hmm_jobs):
        rows += part
    for stands in stand_modes:
        for vessel in LABELED_SETS:
            rows += bounded_intervals(vessel, stands, kalman_params[f"{vessel}|{stands}"])
    print("Результаты:", save_results(rows, "changepoint"))
    for stands in stand_modes:
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())


if __name__ == "__main__":
    main()
