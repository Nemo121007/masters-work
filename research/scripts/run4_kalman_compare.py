"""S-08: сравнение двухфильтровой схемы Калмана с базовым Калманом, интервалами и baseline.

Запуск из корня проекта: ``python research/scripts/run4_kalman_compare.py``. Результат —
``research/results/run_4/kalman_compare.csv``.

Параметры Калмана (``sigma_acc``, ``sigma_meas``, ``speed_limit``, ``tau``, ``min_points``) подбираются
на обучающей части каждого судна ($t<0.4T$) методом ``fit_kalman_baseline`` и одинаковы для трёх
калмановских методов. Двухфильтровая схема дополнительно использует фиксированные параметры повторного захвата.
Оценка — на проверочной выборке ($0.4T\\le t<0.7T$) и отложенной части ($t\\ge0.7T$) каждого размеченного судна.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines, filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import evaluate_subset  # noqa: E402  pylint: disable=wrong-import-position

N_JOBS = 2
DUAL_OPTIONS = {
    "confirm_points": 6,
    "margin_m": 100.0,
    "velocity_sd_cap": 5.0,
    "max_confirm_s": 300.0,
    "switch_points": 30,
    "switch_travel_m": 200.0,
    "reacquire_travel_m": 0.0,
    "lost_after_s": 60.0,
}
SUMMARY_COLUMNS = ("mcc", "precision", "recall", "f1", "unscored_share", "lag_ok")


def vessel_rows(vessel: str) -> list[dict[str, object]]:
    """Строки сравнения по одному судну.

    Args:
        vessel: Имя размеченного набора (``"1"``, ``"2"``, ``"3"``).

    Returns:
        Строки таблицы результатов на выборках ``val`` и ``holdout``.
    """
    track = common.full_track(vessel)
    train_mask, val_mask = common.split_masks(track, "val")
    _, holdout_mask = common.split_masks(track, "holdout")
    params = baselines.fit_kalman_baseline([track.subset(train_mask)])
    print(f"Судно {vessel}: параметры {params}", flush=True)

    scores, rejected = baselines.kalman_detect(
        track,
        params["sigma_acc"],
        params["sigma_meas"],
        params["speed_limit"],
        np.array([params["tau"]]),
    )
    change = baselines.kalman_change_points(
        track, params["sigma_acc"], params["sigma_meas"], params["tau"]
    )
    dual, dual_decided = filters.dual_kalman_detector(
        track,
        sigma_acc=params["sigma_acc"],
        sigma_meas=params["sigma_meas"],
        tau=params["tau"],
        speed_limit_mps=params["speed_limit"],
        **DUAL_OPTIONS,
    )
    methods = {
        "Двухфильтровая схема Калмана": (dual, None, dual_decided),
        "Базовый фильтр Калмана": (rejected[0], np.isfinite(scores[0]), None),
        "Фильтр Калмана с интервалами": (
            baselines.short_interval_mask(change, int(params["min_points"])),
            None,
            baselines.interval_decided_at(track.time_s, change),
        ),
        "Медианный фильтр": (baselines.median_filter_mask(track), None, None),
        "Эвристический каскад": (baselines.heuristic_filter_mask(track), None, None),
    }
    note = json.dumps(
        {key: round(float(value), 4) for key, value in params.items()},
        ensure_ascii=False,
        sort_keys=True,
    )
    rows = []
    for method, (predicted, scored, decided) in methods.items():
        for sample, mask in (("val", val_mask), ("holdout", holdout_mask)):
            row = {
                "method": method,
                "vessel": vessel,
                "sample": sample,
                "note": note,
            }
            row.update(evaluate_subset(track, mask, predicted, scored, decided))
            rows.append(row)
    return rows


def main() -> None:
    """Считает сравнение по трём судам и печатает сводную таблицу."""
    parts = Parallel(n_jobs=N_JOBS)(delayed(vessel_rows)(vessel) for vessel in common.LABELED_SETS)
    frame = pd.DataFrame([row for part in parts for row in part])
    common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = common.RESULTS_DIR / "kalman_compare.csv"
    frame.to_csv(path, index=False, float_format="%.6g")
    print(f"\nРезультаты: {path}")
    for sample in ("val", "holdout"):
        part = frame[frame["sample"] == sample]
        summary = part.pivot_table(index="method", columns="vessel", values="mcc", sort=False)
        summary["mean"] = part.groupby("method", sort=False)["mcc"].mean()
        print(f"\nMCC, выборка {sample}")
        print(summary.round(3).to_string())
        detail = part.groupby("method", sort=False)[list(SUMMARY_COLUMNS)].mean(numeric_only=True)
        print(f"\nСредние метрики, выборка {sample}")
        print(detail.round(3).to_string())


if __name__ == "__main__":
    main()
