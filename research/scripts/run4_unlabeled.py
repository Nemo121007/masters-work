"""Четвёртый заход: лучшие варианты без спутников и воды на неразмеченных наборах при единых настройках.

Запуск из корня проекта: ``python research/scripts/run4_unlabeled.py``. Лучшие по выборке ``val`` варианты набора
«только координаты» — фильтр Калмана с интервалами при ограниченной задержке без серий дублей после скачка в
режимах ``fixed`` и ``common`` (запись 4 журнала) — применяются к шести неразмеченным наборам без изменения
настроек; для сравнения — фильтр Калмана с повторным захватом без настройки. Результат —
``research/results/run_4/unlabeled.csv``: доля помеченных точек, число эпизодов в сутки, согласие масок.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position
import run4_filters as methods  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.data import UNLABELED_SETS, load_track  # noqa: E402  pylint: disable=wrong-import-position

DAY_S = 86_400.0
BOUNDED_FIXED = methods.MANUAL_SIGMA | {"tau": methods.CHI999, "min_points": 6}
BOUNDED_COMMON = {"sigma_acc": 0.03839241357761253, "sigma_meas": 1.1560083323855512, "tau": 500.0, "min_points": 20}
DUAL_FIXED = methods.MANUAL_SIGMA | methods.DUAL_FIXED


def episodes_per_day(mask: np.ndarray, time_s: np.ndarray) -> float:
    """Число серий подряд помеченных точек в сутки."""
    starts = np.count_nonzero(mask & ~np.r_[False, mask[:-1]])
    return float(starts / max((time_s[-1] - time_s[0]) / DAY_S, 1e-9))


def unlabeled_row(name: str) -> dict[str, object]:
    """Показатели одного неразмеченного набора."""
    track = load_track(name)
    dual = methods.run_dual(track, DUAL_FIXED, False)[1]
    fixed = methods.run_bounded(track, BOUNDED_FIXED, False)[1]
    shared = methods.run_bounded(track, BOUNDED_COMMON, False)[1]
    row = {"set": name, "n_points": len(track), "days": float((track.time_s[-1] - track.time_s[0]) / DAY_S)}
    for label, mask in (("dual_fixed", dual), ("bounded_fixed", fixed), ("bounded_common", shared)):
        row[f"alarm_share_{label}"] = float(mask.mean())
        row[f"episodes_per_day_{label}"] = episodes_per_day(mask, track.time_s)
    row["agreement_fixed_dual"] = float(np.mean(fixed == dual))
    row["agreement_common_dual"] = float(np.mean(shared == dual))
    row["agreement_fixed_common"] = float(np.mean(fixed == shared))
    return row


def main() -> None:
    """Считает показатели по неразмеченным наборам и сохраняет таблицу."""
    rows = Parallel(n_jobs=2)(delayed(unlabeled_row)(name) for name in UNLABELED_SETS)
    frame = pd.DataFrame(rows)
    frame.to_csv(common.RESULTS_DIR / "unlabeled.csv", index=False, float_format="%.4g")
    print(frame.round(3).T.to_string())


if __name__ == "__main__":
    main()
