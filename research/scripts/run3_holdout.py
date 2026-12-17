"""Финальная проверка третьего захода: кандидаты на отложенной части размеченных наборов.

Запуск из корня проекта: ``python research/scripts/run3_holdout.py``. Результат —
``research/results/run_3/holdout.csv`` (вариант ``a`` — отложенная часть, время не меньше 0.7 наибольшего времени
набора) и ``holdout_b.csv`` (вариант ``b`` — блоки 2–5 из пяти равных по времени). Кандидаты и их параметры
зафиксированы в ``research/runs/run_3/JOURNAL_3.md`` (запись 6) до расчёта; числа второго прогона для сравнения —
``research/results/run_2/holdout.csv`` и ``holdout_b.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position
import run_holdout as second  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    duplicate_keep_mask,
    holdout_start_s,
)

COMMON_SIGMA = {"sigma_acc": 0.03839241357761253, "sigma_meas": 1.1560083323855512}
DUAL_TAU, DUAL_WATER_TAU = 120.0, 250.0
BOUNDED_TAU, BOUNDED_POINTS = 500.0, 20
JUMP_SPEED_MPS = 25.0
COMMON_LABEL = ", общие оценённые параметры"
JUMP_LABEL = ", без серий дублей после скачка"
STANDS = "keep"
SECOND_DIR = common.PROJECT_ROOT / "research" / "results" / "run_2"
COMPARED = {
    common.DUAL_ZERO + COMMON_LABEL: (common.DUAL_ZERO, "zero"),
    common.DUAL_WATER + COMMON_LABEL: (common.DUAL_WATER, "zero"),
    common.BOUNDED + COMMON_LABEL: (common.BOUNDED, "own"),
    common.BOUNDED + JUMP_LABEL: (common.BOUNDED, "own"),
}


def common_job(vessel: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Кандидаты 1–3: общие оценённые параметры без настройки на судне."""
    second.set_split(split)
    track = second.full_track(vessel, STANDS)
    rows = []
    for method, mode, tau in ((common.DUAL_ZERO, "none", DUAL_TAU), (common.DUAL_WATER, "candidate", DUAL_WATER_TAU)):
        predicted, decided, note = common.dual_zero(track, mode, tau=tau, **COMMON_SIGMA)
        rows += second.rows_for(
            method + COMMON_LABEL, "кинематика", "common", STANDS, track, predicted, None, decided, note
        )
    change = baselines.kalman_change_points(track, COMMON_SIGMA["sigma_acc"], COMMON_SIGMA["sigma_meas"], BOUNDED_TAU)
    predicted, decided = baselines.bounded_interval_mask(track.time_s, change, BOUNDED_POINTS)
    note = f"порог {BOUNDED_TAU:g}, D = {BOUNDED_POINTS}"
    name = common.BOUNDED + COMMON_LABEL
    return rows + second.rows_for(name, "смена режима", "common", STANDS, track, predicted, None, decided, note)


def jump_job(vessel: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Кандидат 4: фильтр Калмана с интервалами (own) на ряду без серий дублей после скачка."""
    second.set_split(split)
    track = second.full_track(vessel, STANDS)
    keep = duplicate_keep_mask(track, "jump", JUMP_SPEED_MPS)
    reduced = track.subset(keep)
    boundary = holdout_start_s(vessel) if split[0] == "a" else second.block_bounds_s(vessel)[0]
    train = reduced.time_s < boundary
    if not reduced.truth[train].any() or reduced.truth[train].all():
        return []
    predicted, decided, note = common.bounded_own(reduced, train)
    full = common.expand(predicted, keep, True)
    moments = common.expand(decided, keep, 0.0)
    following = np.minimum(np.r_[track.time_s[1:], track.time_s[-1]], track.time_s + common.DECISION_LAG_S)
    repeat = np.r_[False, (np.diff(track.lat_deg) == 0.0) & (np.diff(track.lon_deg) == 0.0)]
    moments[~keep] = np.where(repeat, track.time_s, following)[~keep]
    name = common.BOUNDED + JUMP_LABEL
    return second.rows_for(name, "смена режима", "own", STANDS, track, full, None, moments, note)


def comparison(frame: pd.DataFrame, reference: pd.DataFrame, samples: list[str]) -> pd.DataFrame:
    """Средний по выборкам MCC кандидатов и соответствующих методов второго прогона по судам."""
    rows = []
    for name, (base, regime) in COMPARED.items():
        new = frame[(frame["method"] == name) & frame["sample"].isin(samples)]
        old = reference[
            (reference["method"] == base)
            & (reference["regime"] == regime)
            & (reference["stands"] == STANDS)
            & reference["sample"].isin(samples)
        ]
        for label, part in ((name, new), (f"  прогон 2: {base}, {regime}", old)):
            values = part.groupby("vessel")["mcc"].mean()
            row = {"method": label} | {str(vessel): value for vessel, value in values.items()}
            row["mean"] = float(values.mean())
            row["lag_ok"] = float(part["lag_ok"].min()) if len(part) else np.nan
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def main() -> None:
    """Считает кандидатов в обоих вариантах проверки, сохраняет таблицы и печатает сравнение."""
    splits = [("a", 0)] + [("b", block) for block in range(1, second.N_BLOCKS)]
    jobs = [
        delayed(job)(vessel, split) for split in splits for vessel in LABELED_SETS for job in (common_job, jump_job)
    ]
    rows = [row for part in Parallel(n_jobs=3)(jobs) for row in part]
    frame = pd.DataFrame(rows)
    frame["vessel"] = frame["vessel"].astype(str)
    part_a, part_b = frame[frame["sample"] == "holdout"], frame[frame["sample"] != "holdout"]
    print("Результаты:", common.save_table(part_a.to_dict("records"), "holdout"))
    print("Результаты:", common.save_table(part_b.to_dict("records"), "holdout_b"))
    old_a = pd.read_csv(SECOND_DIR / "holdout.csv", dtype={"vessel": str})
    old_b = pd.read_csv(SECOND_DIR / "holdout_b.csv", dtype={"vessel": str})
    print("\nВариант (а): отложенная часть")
    print(comparison(part_a, old_a, ["holdout"]).to_string(index=False))
    print("\nВариант (б): блоки 2–5")
    print(comparison(part_b, old_b, ["block2", "block3", "block4", "block5"]).to_string(index=False))
    print("\nВариант (б): блоки 3–5")
    print(comparison(part_b, old_b, ["block3", "block4", "block5"]).to_string(index=False))


if __name__ == "__main__":
    main()
