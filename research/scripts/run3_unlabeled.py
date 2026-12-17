"""Неразмеченные суда в третьем заходе: двойной фильтр с ручными и общими оценёнными параметрами, дубли.

Запуск из корня проекта: ``python research/scripts/run3_unlabeled.py``. Результат —
``research/results/run_3/unlabeled.csv``: доля срабатываний двойного фильтра (параметры второго прогона и общие
оценённые параметры), согласие двух масок, доля точек в сериях дублей после скачка и устойчивая оценка шумов на
точках, принятых двойным фильтром (проверка переноса общих параметров; в настройке методов не используется).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position
from run3_holdout import COMMON_SIGMA, DUAL_TAU, JUMP_SPEED_MPS  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    UNLABELED_SETS,
    duplicate_keep_mask,
    load_track,
)

FIT_POINTS = 300_000
MIN_SEGMENT_POINTS = 30


def unlabeled_row(name: str) -> dict[str, object]:
    """Показатели одного неразмеченного набора."""
    track = load_track(name)
    manual, _, _ = common.dual_zero(track)
    estimated, _, _ = common.dual_zero(track, tau=DUAL_TAU, **COMMON_SIGMA)
    jump = ~duplicate_keep_mask(track, "jump", JUMP_SPEED_MPS)
    # Отрезки для оценки шумов: подряд идущие точки, принятые двойным фильтром, без разрывов больше 180 с.
    head = np.arange(min(len(track), FIT_POINTS))
    cut = (np.diff(track.time_s[head]) > baselines.TIME_GAP_S) | manual[head][1:] | manual[head][:-1]
    parts = [part for part in np.split(head, np.flatnonzero(cut) + 1) if len(part) >= MIN_SEGMENT_POINTS]
    parts = [part for part in parts if not manual[part].any()]
    fit = baselines.fit_kalman_robust([track], segments=[parts])
    return {
        "set": name,
        "n_points": len(track),
        "alarm_share_manual": float(manual.mean()),
        "alarm_share_estimated": float(estimated.mean()),
        "agreement": float(np.mean(manual == estimated)),
        "jump_duplicates_share": float(jump.mean()),
        "jump_duplicates_caught_manual": float(manual[jump].mean()) if jump.any() else np.nan,
        "sigma_acc": fit["sigma_acc"],
        "sigma_meas": fit["sigma_meas"],
        "fit_points": int(fit["n_points"][0]),
    }


def main() -> None:
    """Считает показатели по неразмеченным наборам и печатает таблицу."""
    rows = Parallel(n_jobs=3)(delayed(unlabeled_row)(name) for name in UNLABELED_SETS)
    print("Результаты:", common.save_table(rows, "unlabeled"))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
