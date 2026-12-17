"""Четвёртый заход: градиентный бустинг и изолирующий лес, одна модель на три судна (режим ``common``).

Запуск из корня проекта: ``python research/scripts/run4_ml.py val`` (или ``holdout block2 …``; несколько выборок
через пробел). Модель обучается на объединении обучающих частей трёх судов с равным весом судов, порог общий — по
наибольшему среднему по судам MCC на обучающих частях. Решение по точке — через 300 с (признаки с будущим окном).
Результат — ``research/results/run_4/ml.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.features import (  # noqa: E402  pylint: disable=wrong-import-position
    automaton_features,
    build_features,
)

SUPERVISED, UNSUPERVISED = "обучение с учителем", "обучение без учителя"
BOOSTING, FOREST = "Градиентный бустинг", "Изолирующий лес"
MAX_TRAIN_POINTS = 150_000
FOREST_POINTS = 50_000
THRESHOLD_GRID = np.linspace(0.02, 0.98, 49)


def sample_rows(mask: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    """Номера не больше ``limit`` случайных точек маски, по возрастанию."""
    rows = np.flatnonzero(mask)
    return rows if rows.size <= limit else np.sort(rng.choice(rows, limit, replace=False))


def boosting_rows(split: str, features: str, tracks: list, tables: list[pd.DataFrame]) -> list[dict[str, object]]:
    """Градиентный бустинг по причинным признакам и автомату доверия, обученный на трёх судах."""
    rng = np.random.default_rng(common.SEED)
    picks = [sample_rows(common.split_masks(track, split)[0], MAX_TRAIN_POINTS, rng) for track in tracks]
    parts = [table.iloc[rows] for table, rows in zip(tables, picks)]
    labels = [track.truth[rows] for track, rows in zip(tracks, picks)]
    weights = np.concatenate([np.full(len(rows), 1.0 / len(rows)) for rows in picks])
    model = HistGradientBoostingClassifier(max_iter=200, random_state=common.SEED)
    model.fit(pd.concat(parts), np.concatenate(labels), sample_weight=weights * sum(len(rows) for rows in picks))
    curves = [
        common.mcc_curve(model.predict_proba(part)[:, 1], truth, THRESHOLD_GRID) for part, truth in zip(parts, labels)
    ]
    tau = float(THRESHOLD_GRID[int(np.argmax(np.sum(curves, axis=0)))])
    return [
        common.result_row(
            BOOSTING,
            SUPERVISED,
            features,
            "common",
            split,
            track,
            model.predict_proba(table)[:, 1] > tau,
            None,
            track.time_s + common.DECISION_LAG_S,
            f"порог {tau:.2f}",
        )
        for track, table in zip(tracks, tables)
    ]


def forest_rows(split: str, features: str, tracks: list, tables: list[np.ndarray]) -> list[dict[str, object]]:
    """Изолирующий лес по причинным признакам, обученный без разметки на трёх судах; порог — по разметке."""
    rng = np.random.default_rng(common.SEED)
    trains = [common.split_masks(track, split)[0] for track in tracks]
    sample = np.concatenate([table[sample_rows(mask, FOREST_POINTS, rng)] for table, mask in zip(tables, trains)])
    scaler = RobustScaler().fit(sample)
    forest = IsolationForest(n_estimators=200, random_state=common.SEED, n_jobs=1).fit(scaler.transform(sample))
    scores = [-forest.score_samples(scaler.transform(table)) for table in tables]
    tau, _ = common.select_threshold(
        [(values[mask], track.truth[mask], None) for values, track, mask in zip(scores, tracks, trains)]
    )
    return [
        common.result_row(
            FOREST,
            UNSUPERVISED,
            features,
            "common",
            split,
            track,
            values > tau,
            None,
            track.time_s + common.DECISION_LAG_S,
            f"порог {tau:.4g}",
        )
        for track, values in zip(tracks, scores)
    ]


def feature_job(sensors: bool, splits: list[str]) -> None:
    """Считает признаки трёх судов и обе модели на выборках; строки каждой выборки — во временный файл."""
    tracks = [common.full_track(vessel) for vessel in common.LABELED_SETS]
    causal = [build_features(track, lookahead=True, sensors=sensors) for track in tracks]
    boosting = [pd.concat([table, automaton_features(track)], axis=1) for table, track in zip(causal, tracks)]
    plain = [np.nan_to_num(table.to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0) for table in causal]
    features = common.SENSORS if sensors else common.COORDS
    for split in splits:
        rows = boosting_rows(split, features, tracks, boosting) + forest_rows(split, features, tracks, plain)
        common.save_part(rows, f"ml_{split}_{int(sensors)}")


def main() -> None:
    """Считает модели для выборок из аргументов и собирает таблицу результатов."""
    splits = sys.argv[1:] or ["val"]
    Parallel(n_jobs=2)(delayed(feature_job)(sensors, splits) for sensors in (False, True))
    frame = common.collect("ml_", "ml")
    for split in splits:
        print(f"\nВыборка {split}")
        print(common.summary(frame, split).to_string())


if __name__ == "__main__":
    main()
