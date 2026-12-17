"""Шаг 2 третьего захода: достоверный старт фильтра Калмана (скорость стартовой пары и третья точка).

Запуск из корня проекта: ``python research/scripts/run3_start.py``. Результат — ``research/results/run_3/start.csv``
(финалисты на выборке ``val``) и ``start_counts.csv`` (число стартов и отказов проверки по судам).

Предел скорости стартовой пары: 15 и 25 м/с без разметки; в режиме ``own`` дополнительно — устойчивый предел по
обучающему ходу судна (квантиль 0.999 скорости между соседними точками штатного хода с запасом 1.5).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import LABELED_SETS, Track  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import dev_track  # noqa: E402  pylint: disable=wrong-import-position

ZERO_LIMITS_MPS = (15.0, 25.0)
OWN_QUANTILE = 0.999
OWN_MARGIN = 1.5


def robust_speed_limit(track: Track) -> float:
    """Устойчивый предел скорости по штатному ходу: квантиль скорости между соседними точками с запасом, м/с."""
    speeds = []
    for segment in baselines.move_segments(track):
        if len(segment) > 1:
            step = np.hypot(np.diff(track.x_m[segment]), np.diff(track.y_m[segment]))
            speeds.append(step / np.diff(track.time_s[segment]))
    return OWN_MARGIN * float(np.quantile(np.concatenate(speeds), OWN_QUANTILE))


def start_counts(track: Track, params: dict[str, float], limit: Optional[float]) -> dict[str, object]:
    """Число интервалов фильтра с интервалами и доля интервалов из одной и двух точек."""
    change = baselines.kalman_change_points(track, params["sigma_acc"], params["sigma_meas"], params["tau"], limit)
    length = np.bincount(baselines.interval_ids(change))
    truth_short = track.truth[baselines.short_interval_mask(change, 3)]
    return {
        "vessel": track.name,
        "limit_mps": "нет" if limit is None else round(limit, 1),
        "n_intervals": int(length.size),
        "n_one_point": int(np.sum(length == 1)),
        "n_two_points": int(np.sum(length == 2)),
        "points_in_1_2": int(truth_short.size),
        "anomaly_share_in_1_2": float(np.mean(truth_short)) if truth_short.size else np.nan,
    }


def start_rows(vessel: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Финалисты с проверкой старта и без неё на части разработки судна."""
    track = dev_track(vessel)
    train = common.train_mask(track)
    own_limit = robust_speed_limit(track.subset(train))
    limits = [(f"старт ≤ {limit:g} м/с", limit) for limit in ZERO_LIMITS_MPS]
    rows = []
    for label, limit in limits:
        runs = (
            (common.DUAL_ZERO, "zero", common.dual_zero(track, start_speed_limit_mps=limit)),
            (common.DUAL_WATER, "zero", common.dual_zero(track, "candidate", start_speed_limit_mps=limit)),
            (common.DUAL_GRID_OWN, "own", common.dual_grid_own(track, train, start_speed_limit_mps=limit)),
        )
        rows += [common.val_row(m, r, label, track, p, d, None, note) for m, r, (p, d, note) in runs]
    own_label = "старт ≤ предела по обучающему ходу"
    predicted, decided, note = common.dual_grid_own(track, train, start_speed_limit_mps=own_limit)
    text = f"{own_limit:.1f}; {note}"
    rows.append(common.val_row(common.DUAL_GRID_OWN, "own", own_label, track, predicted, decided, None, text))
    counts = []
    for label, limit in limits + [(own_label, own_limit)]:

        def change_of(series: Track, params: dict[str, float], bound: float = limit) -> np.ndarray:
            return baselines.kalman_change_points(
                series, params["sigma_acc"], params["sigma_meas"], params["tau"], bound
            )

        predicted, decided, note = common.bounded_own(track, train, change_of)
        text = f"{limit:.1f}; {note}"
        rows.append(common.val_row(common.BOUNDED, "own", label, track, predicted, decided, None, text))
    for limit in (None, *ZERO_LIMITS_MPS, own_limit):
        counts.append(start_counts(track, baselines.REFERENCE_KALMAN, limit))
    return rows, counts


def main() -> None:
    """Считает варианты по судам и печатает сводку рядом с базой."""
    import pandas as pd  # pylint: disable=import-outside-toplevel

    outputs = Parallel(n_jobs=3)(delayed(start_rows)(vessel) for vessel in LABELED_SETS)
    rows = [row for part, _ in outputs for row in part]
    counts = [row for _, part in outputs for row in part]
    print("Результаты:", common.save_table(rows, "start"), common.save_table(counts, "start_counts"))
    base = pd.read_csv(common.RESULTS_DIR / "base.csv", dtype={"vessel": str}).to_dict("records")
    print(common.summary(base + rows, ("mcc", "recall", "fp_share")).to_string())
    print(pd.DataFrame(counts).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
