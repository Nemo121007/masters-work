"""Классическое машинное обучение по причинным признакам: бустинг, лес, логистическая регрессия.

Запуск из корня проекта: ``python research/scripts/run_ml.py``. Результат — ``research/results/run_1/ml.csv``.
Режимы: ``lovo`` — обучение на частях разработки двух других судов, ``own`` — на обучающей части того же судна.
Порог вероятности выбирается на обучающих данных по наибольшему MCC.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.features import (  # noqa: E402  pylint: disable=wrong-import-position
    automaton_features,
    build_features,
    dual_features,
    kalman_features,
)
from app.anomaly_research.metrics import mcc_from_counts  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    dev_track,
    other_sets,
    result_rows,
    sample_mask,
    save_results,
    summary_table,
)

FAMILY = "классическое машинное обучение"
MAX_TRAIN_POINTS_PER_VESSEL = 150_000
SEED = 0
# Набор признаков: будущее окно до 5 минут, спутники и вода, комбинация с фильтрами Калмана (оценка аномальности,
# правдоподобие, состояние двойного фильтра как признаки модели).
FEATURE_SETS = {
    "задержка 5 мин, спутники и вода": (True, True, False),
    "задержка 5 мин, без спутников и воды": (True, False, False),
    "без задержки, спутники и вода": (False, True, False),
    "без задержки, без спутников и воды": (False, False, False),
    "задержка 5 мин, спутники и вода, фильтры Калмана": (True, True, True),
    "задержка 5 мин, без спутников и воды, фильтры Калмана": (True, False, True),
}
# Лес и логистическая регрессия считаются только на основных наборах: в первом прогоне они повторяли бустинг.
SECONDARY_FEATURE_SETS = (
    "задержка 5 мин, спутники и вода",
    "задержка 5 мин, без спутников и воды",
    "задержка 5 мин, спутники и вода, фильтры Калмана",
)
MODELS = ("Градиентный бустинг", "Случайный лес", "Логистическая регрессия")
DECISION_LAG_S = 300.0


def make_model(name: str) -> object:
    """Создаёт модель классификации по названию.

    Args:
        name: Название из ``MODELS``.

    Returns:
        Необученная модель scikit-learn.

    Raises:
        ValueError: Неизвестное название.
    """
    if name == "Градиентный бустинг":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=SEED)
    if name == "Случайный лес":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=20, n_jobs=1, random_state=SEED)
    if name == "Логистическая регрессия":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    raise ValueError(f"Неизвестная модель: {name}.")


def features_for(vessel: str, stands: str, lookahead: bool, sensors: bool, combine: bool) -> pd.DataFrame:
    """Признаки части разработки судна; признаки автомата доверия — только с задержкой решения.

    При ``combine`` добавляются признаки фильтров Калмана и двойного фильтра Калмана.
    """
    track = dev_track(vessel, stands)
    parts = [build_features(track, lookahead=lookahead, sensors=sensors)]
    if lookahead:
        parts.append(automaton_features(track))
    if combine:
        parts += [kalman_features(track), dual_features(track)]
    return pd.concat(parts, axis=1)


def best_threshold(probability: np.ndarray, truth: np.ndarray, groups: np.ndarray) -> float:
    """Порог вероятности с наибольшим средним по судам MCC на обучающих данных.

    Args:
        probability: Вероятности аномалии.
        truth: Эталонные метки.
        groups: Номер судна каждой точки.

    Returns:
        Порог из сетки 0.02 … 0.98.
    """
    grid = np.linspace(0.02, 0.98, 49)
    scores = np.zeros(grid.size)
    for group in np.unique(groups):
        part, labels = probability[groups == group], truth[groups == group]
        for index, tau in enumerate(grid):
            predicted = part > tau
            scores[index] += mcc_from_counts(
                np.sum(predicted & labels),
                np.sum(predicted & ~labels),
                np.sum(~predicted & labels),
                np.sum(~predicted & ~labels),
            )
    return float(grid[int(np.argmax(scores))])


def run_job(model_name: str, feature_set: str, regime: str, vessel: str, stands: str) -> list[dict[str, object]]:
    """Обучает модель в режиме настройки и считает метрики на части разработки судна.

    Args:
        model_name: Название модели.
        feature_set: Название набора признаков.
        regime: ``lovo`` или ``own``.
        vessel: Проверяемое судно.
        stands: Режим стоянок.

    Returns:
        Строки таблицы результатов.
    """
    lookahead, sensors, combine = FEATURE_SETS[feature_set]
    rng = np.random.default_rng(SEED)
    parts, labels, groups = [], [], []
    sources = other_sets(vessel) if regime == "lovo" else (vessel,)
    for number, source in enumerate(sources):
        track = dev_track(source, stands)
        frame = features_for(source, stands, lookahead, sensors, combine)
        rows = np.arange(len(track)) if regime == "lovo" else np.flatnonzero(sample_mask(track, "train"))
        if rows.size > MAX_TRAIN_POINTS_PER_VESSEL:
            rows = np.sort(rng.choice(rows, MAX_TRAIN_POINTS_PER_VESSEL, replace=False))
        parts.append(frame.iloc[rows])
        labels.append(track.truth[rows])
        groups.append(np.full(rows.size, number))
    x_train, y_train, group = pd.concat(parts), np.concatenate(labels), np.concatenate(groups)
    started = time.perf_counter()
    model = make_model(model_name)
    if len(np.unique(y_train)) < 2:
        return []
    # Суда уравниваются по весу, чтобы большое судно не определяло модель.
    weights = np.concatenate([np.full(part.shape[0], 1.0 / part.shape[0]) for part in parts]) * len(x_train)
    fit_arguments = (
        {"logisticregression__sample_weight": weights}
        if model_name == "Логистическая регрессия"
        else {"sample_weight": weights}
    )
    model.fit(x_train, y_train, **fit_arguments)
    tau = best_threshold(model.predict_proba(x_train)[:, 1], y_train, group)
    track = dev_track(vessel, stands)
    probability = model.predict_proba(features_for(vessel, stands, lookahead, sensors, combine))[:, 1]
    decided = track.time_s + DECISION_LAG_S if lookahead else None
    note = f"порог {tau:.2f}; обучение {time.perf_counter() - started:.0f} с; точек {len(x_train)}"
    return result_rows(
        f"{model_name} ({feature_set})", FAMILY, regime, stands, track, probability > tau, None, decided, note
    )


def main() -> None:
    """Запускает все сочетания моделей, наборов признаков, режимов и судов."""
    jobs = [
        (model, feature_set, regime, vessel, stands)
        for stands in ("keep", "drop")
        for model in MODELS
        for feature_set in FEATURE_SETS
        for regime in ("lovo", "own")
        for vessel in LABELED_SETS
        if (stands == "keep" or model == "Градиентный бустинг")
        and (model == "Градиентный бустинг" or feature_set in SECONDARY_FEATURE_SETS)
    ]
    parts = Parallel(n_jobs=5)(delayed(run_job)(*job) for job in jobs)
    rows = [row for part in parts for row in part]
    print("Результаты:", save_results(rows, "ml"))
    for stands in ("keep", "drop"):
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())
    print("\nВыборка dev (lovo), стоянки: keep")
    print(summary_table([row for row in rows if row["regime"] == "lovo"], "dev", "keep").to_string())


if __name__ == "__main__":
    main()
