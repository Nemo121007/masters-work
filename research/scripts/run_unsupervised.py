"""Методы без разметки по причинным признакам: изолирующий лес и LOF, обученные на неразмеченных наборах.

Запуск из корня проекта: ``python research/scripts/run_unsupervised.py``. Результат —
``research/results/run_1/unsupervised.csv``. От разметки зависит только порог (режимы ``lovo`` и ``own``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research.data import (
    LABELED_SETS,
    UNLABELED_SETS,
    load_track,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.features import build_features  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (
    dev_track,
    save_results,
    score_rows,
    summary_table,
)  # noqa: E402  pylint: disable=wrong-import-position

FAMILY = "классическое машинное обучение"
UNLABELED_ROWS = 300_000
POINTS_PER_SET = 20_000
LOF_POINTS = 30_000
SEED = 0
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


def main() -> None:
    """Обучает модели на подвыборке неразмеченных наборов и оценивает на частях разработки."""
    rng = np.random.default_rng(SEED)
    samples = []
    for name in UNLABELED_SETS:
        frame = build_features(load_track(name).subset(slice(0, UNLABELED_ROWS)), lookahead=True, sensors=False)
        samples.append(frame.iloc[np.sort(rng.choice(len(frame), POINTS_PER_SET, replace=False))])
    train = pd.concat(samples)
    rows = []
    for label, columns in (("все признаки", list(train.columns)), ("малый набор", SMALL_FEATURES)):
        scaler = RobustScaler().fit(train[columns])
        forest = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=4).fit(scaler.transform(train[columns]))
        lof_rows = rng.choice(len(train), LOF_POINTS, replace=False)
        lof = LocalOutlierFactor(n_neighbors=30, novelty=True, n_jobs=4).fit(
            scaler.transform(train[columns].iloc[lof_rows])
        )
        for stands in ("keep", "drop"):
            forest_scores, lof_scores = {}, {}
            for vessel in LABELED_SETS:
                features = scaler.transform(build_features(dev_track(vessel, stands), True, False)[columns])
                forest_scores[vessel] = -forest.score_samples(features)
                lof_scores[vessel] = -lof.score_samples(features)
            decided = {vessel: dev_track(vessel, stands).time_s + DECISION_LAG_S for vessel in LABELED_SETS}
            rows += score_rows(f"Изолирующий лес ({label})", FAMILY, stands, forest_scores, decided)
            rows += score_rows(f"LOF ({label})", FAMILY, stands, lof_scores, decided)
    print("Результаты:", save_results(rows, "unsupervised"))
    for stands in ("keep", "drop"):
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())


if __name__ == "__main__":
    main()
