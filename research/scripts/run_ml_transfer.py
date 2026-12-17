"""Перенос и объём разметки для градиентного бустинга: малый набор признаков, двойной фильтр, кривая обучения.

Запуск из корня проекта: ``python research/scripts/run_ml_transfer.py``. Результат —
``research/results/run_1/ml_transfer.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.features import (
    build_features,
    dual_features,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    dev_track,
    other_sets,
    result_rows,
    sample_mask,
    save_results,
    _mcc_curve,
    summary_table,
    train_end_s,
)

FAMILY = "классическое машинное обучение"
SEED = 0
MAX_TRAIN_POINTS = 150_000
DECISION_LAG_S = 300.0
SMALL_FEATURES = [
    "speed_lag1",
    "speed_lag5",
    "speed_lag1_fwd",
    "speed_lag5_fwd",
    "support_v25",
    "support_v25_fwd",
    "speed_std10",
    "speed_std10_fwd",
    "repeat_share10",
    "shape10",
    "shape10_fwd",
]
DUAL_COLUMNS = ["dual_rejected", "dual_elapsed", "dual_speed", "dual_distance", "dual_share30"]
VARIANTS = {
    "Бустинг, малый набор признаков": (SMALL_FEATURES, False),
    "Бустинг, малый набор и двойной фильтр": (SMALL_FEATURES + DUAL_COLUMNS, False),
    "Бустинг, все признаки и двойной фильтр": (None, False),
    "Бустинг, все признаки, двойной фильтр, спутники и вода": (None, True),
}
TRAIN_SHARES = (0.05, 0.1, 0.25, 0.5, 1.0)


def table(vessel: str, stands: str, sensors: bool) -> pd.DataFrame:
    """Признаки части разработки судна вместе с признаками двойного фильтра Калмана."""
    track = dev_track(vessel, stands)
    return pd.concat([build_features(track, lookahead=True, sensors=sensors), dual_features(track)], axis=1)


def run_job(variant: str, regime: str, vessel: str, stands: str, train_share: float) -> list[dict[str, object]]:
    """Обучает бустинг и считает метрики на судне.

    Args:
        variant: Название варианта признаков.
        regime: ``lovo`` или ``own``.
        vessel: Проверяемое судно.
        stands: Режим стоянок.
        train_share: Доля обучающей части судна по времени от её начала (только ``own``).

    Returns:
        Строки таблицы результатов.
    """
    columns, sensors = VARIANTS[variant]
    rng = np.random.default_rng(SEED)
    parts, labels = [], []
    for source in other_sets(vessel) if regime == "lovo" else (vessel,):
        track = dev_track(source, stands)
        frame = table(source, stands, sensors)
        if regime == "lovo":
            rows = np.arange(len(track))
        else:
            start = track.time_s[0]
            limit = start + train_share * (train_end_s(vessel) - start)
            rows = np.flatnonzero(sample_mask(track, "train") & (track.time_s < limit))
        if rows.size > MAX_TRAIN_POINTS:
            rows = np.sort(rng.choice(rows, MAX_TRAIN_POINTS, replace=False))
        parts.append(frame.iloc[rows] if columns is None else frame.iloc[rows][columns])
        labels.append(track.truth[rows])
    y_train = np.concatenate(labels)
    if len(np.unique(y_train)) < 2:
        return []
    weights = np.concatenate([np.full(len(part), 1.0 / len(part)) for part in parts]) * len(y_train)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
    model.fit(pd.concat(parts), y_train, sample_weight=weights)
    # Сетка вероятностей, а не квантили: у переобученной модели квантили обучающих вероятностей вырождаются в 0 и 1.
    grid = np.linspace(0.02, 0.98, 49)
    curves = [_mcc_curve(model.predict_proba(part)[:, 1], truth, grid) for part, truth in zip(parts, labels)]
    tau = float(grid[int(np.argmax(np.sum(curves, axis=0)))])
    track = dev_track(vessel, stands)
    frame = table(vessel, stands, sensors)
    probability = model.predict_proba(frame if columns is None else frame[columns])[:, 1]
    name = variant if train_share == 1.0 else f"{variant}, доля разметки {train_share:g}"
    note = f"порог {tau:.3f}; точек {len(y_train)}; аномалий {int(y_train.sum())}"
    return result_rows(
        name, FAMILY, regime, stands, track, probability > tau, None, track.time_s + DECISION_LAG_S, note
    )


def main() -> None:
    """Запускает варианты признаков и кривую обучения."""
    jobs = [
        (variant, regime, vessel, stands, 1.0)
        for stands in ("keep", "drop")
        for variant in VARIANTS
        for regime in ("lovo", "own")
        for vessel in LABELED_SETS
    ]
    jobs += [
        ("Бустинг, все признаки, двойной фильтр, спутники и вода", "own", vessel, "keep", share)
        for share in TRAIN_SHARES[:-1]
        for vessel in LABELED_SETS
    ]
    parts = Parallel(n_jobs=4)(delayed(run_job)(*job) for job in jobs)
    rows = [row for part in parts for row in part]
    print("Результаты:", save_results(rows, "ml_transfer"))
    for stands in ("keep", "drop"):
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())
    curve = pd.DataFrame(rows)
    curve = curve[curve["method"].str.contains("доля разметки") & (curve["sample"] == "val")]
    print(curve[["method", "vessel", "mcc", "fp_share", "note"]].to_string())


if __name__ == "__main__":
    main()
