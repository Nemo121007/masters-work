"""Кинематические правила и фильтры состояния на частях разработки.

Запуск из корня проекта: ``python research/scripts/run_filters.py``. Результат — ``research/results/filters.csv``.
"""

from __future__ import annotations

# pylint: disable=cell-var-from-loop

import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import filters, kinematic  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    dev_track,
    evaluate_track,
    result_rows,
    save_results,
    score_rows,
    summary_table,
)

FAMILY = "кинематические правила и фильтры"


def speed_previous_score(track):
    """Оценка — скорость от предыдущей точки ряда, м/с."""
    speeds, _ = kinematic.neighbor_speeds(track, np.array([-1]), np.inf)
    return np.nan_to_num(speeds[:, 0], nan=0.0), None


def support_score(track):
    """Оценка — единица минус поддержка будущими точками окна 300 с при пределе 25 м/с."""
    share, _, decided = kinematic.support_share(track, 25.0, 100.0, 300.0, forward=True)
    return 1.0 - np.nan_to_num(share, nan=1.0), decided


SCORE_METHODS = {
    "Скорость от предыдущей точки": speed_previous_score,
    "Поддержка будущими точками (300 с)": support_score,
    "Фильтр Калмана без отвержения": lambda t: (filters.kalman_scores(t, weighting="plain"), None),
    "Фильтр Калмана с отвержением (χ² 0.999), без перезапуска": lambda t: (
        filters.kalman_scores(t, weighting="gate", scale=13.8),
        None,
    ),
    "Фильтр Калмана с отвержением и конусом достижимости": lambda t: (
        filters.kalman_scores(t, weighting="gate", scale=13.8, velocity_sd_cap=5.0),
        None,
    ),
    "Робастный фильтр Калмана WoLF (IMQ)": lambda t: (filters.kalman_scores(t, weighting="imq", scale=13.8), None),
    "Робастный фильтр Калмана WoLF (IMQ) с конусом достижимости": lambda t: (
        filters.kalman_scores(t, weighting="imq", scale=13.8, velocity_sd_cap=5.0),
        None,
    ),
    "Фильтр Калмана Стьюдента (ν = 4)": lambda t: (filters.kalman_scores(t, weighting="student", scale=4.0), None),
    "Переключаемый фильтр Калмана": lambda t: (filters.switching_kalman_scores(t), None),
    "Переключаемый фильтр Калмана, липкий (выход 0.001)": lambda t: (
        filters.switching_kalman_scores(t, exit_probability=1e-3),
        None,
    ),
    "Фильтр частиц с режимом датчика": lambda t: (filters.particle_filter_scores(t), None),
    "Фильтр Хэмпела с задержкой 150 с": filters.hampel_scores,
}

AUTOMATON_VARIANTS = {
    "Автомат доверия": {},
    "Автомат доверия, предел 15 м/с": {"speed_limit_mps": 15.0},
    "Автомат доверия, окно 300 с": {"window_s": 300.0},
    "Автомат доверия с правилом застывшей позиции (1 км, 30 м)": {"frozen_offset_m": 1000.0, "moving_spread_m": 30.0},
}


DUAL_NAME = "Двойной фильтр Калмана"
DUAL_DEFAULT = {"switch_points": 30}
DUAL_GRID = [
    {
        "tau": tau,
        "confirm_points": confirm,
        "speed_limit_mps": limit,
        "switch_points": switch,
        "reacquire_travel_m": travel,
    }
    for tau in (13.8, 30.0)
    for confirm in (6, 20)
    for limit in (15.0, 25.0)
    for switch in (0, 30)
    for travel in (0.0, 100.0)
]


def dual_job(vessel: str, stands: str, params: dict[str, float]):
    """Маска и моменты решения двойного фильтра Калмана на части разработки судна."""
    predicted, decided = filters.dual_kalman_detector(dev_track(vessel, stands), **params)
    return vessel, stands, predicted, decided


def dual_rows(outputs: list[tuple], stands: str) -> list[dict[str, object]]:
    """Двойной фильтр Калмана: параметры по умолчанию и выбор по сетке в режимах ``lovo`` и ``own``.

    Args:
        outputs: Результаты ``dual_job`` по сетке: (номер набора параметров, судно, режим стоянок, маска,
            моменты решения).
        stands: Режим стоянок.

    Returns:
        Строки таблицы результатов.
    """
    table = {(number, vessel): (mask, moments) for number, vessel, mode, mask, moments in outputs if mode == stands}
    value = {
        (number, vessel, sample): evaluate_track(dev_track(vessel, stands), mask, None, None, sample)["mcc"]
        for (number, vessel), (mask, _) in table.items()
        for sample in ("dev", "train")
    }
    rows = []
    for vessel in LABELED_SETS:
        track = dev_track(vessel, stands)
        choices = {
            "lovo": max(
                range(len(DUAL_GRID)), key=lambda n: sum(value[n, o, "dev"] for o in LABELED_SETS if o != vessel)
            ),
            "own": max(range(len(DUAL_GRID)), key=lambda n: value[n, vessel, "train"]),
        }
        for regime, number in choices.items():
            mask, moments = table[number, vessel]
            rows += result_rows(
                DUAL_NAME + ", выбор по сетке",
                FAMILY,
                regime,
                stands,
                track,
                mask,
                None,
                moments,
                str(DUAL_GRID[number]),
            )
    return rows


def score_job(method: str, vessel: str, stands: str):
    """Оценка аномальности метода на части разработки судна."""
    values, decided = SCORE_METHODS[method](dev_track(vessel, stands))
    return method, vessel, stands, values, decided


def main() -> None:
    """Считает оценки, подбирает пороги и печатает сводку."""
    rows = []
    for stands in ("keep", "drop"):
        for vessel in LABELED_SETS:
            for method, params in AUTOMATON_VARIANTS.items():
                track = dev_track(vessel, stands)
                predicted, decided = kinematic.trust_automaton(track, **params)
                rows += result_rows(method, FAMILY, "zero", stands, track, predicted, None, decided, str(params))
            track = dev_track(vessel, stands)
            predicted, decided = filters.dual_kalman_detector(track, **DUAL_DEFAULT)
            rows += result_rows(DUAL_NAME, FAMILY, "zero", stands, track, predicted, None, decided, str(DUAL_DEFAULT))
    grid_jobs = [
        (number, vessel, stands)
        for number in range(len(DUAL_GRID))
        for stands in ("keep", "drop")
        for vessel in LABELED_SETS
    ]
    grid_outputs = Parallel(n_jobs=5)(
        delayed(dual_job)(vessel, stands, DUAL_GRID[number]) for number, vessel, stands in grid_jobs
    )
    grid_outputs = [(job[0], *output) for job, output in zip(grid_jobs, grid_outputs)]
    for stands in ("keep", "drop"):
        rows += dual_rows(grid_outputs, stands)
    jobs = [
        (method, vessel, stands) for stands in ("keep", "drop") for method in SCORE_METHODS for vessel in LABELED_SETS
    ]
    outputs = Parallel(n_jobs=5)(delayed(score_job)(*job) for job in jobs)
    for stands in ("keep", "drop"):
        for method in SCORE_METHODS:
            picked = [out for out in outputs if out[0] == method and out[2] == stands]
            scores = {vessel: values for _, vessel, _, values, _ in picked}
            decided = {vessel: moments for _, vessel, _, _, moments in picked}
            has_decided = all(moments is not None for moments in decided.values())
            rows += score_rows(method, FAMILY, stands, scores, decided if has_decided else None)
    print("Результаты:", save_results(rows, "filters"))
    for stands in ("keep", "drop"):
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())


if __name__ == "__main__":
    main()
