"""Финалисты и базовые линии на отложенной части размеченных наборов (считается один раз).

Запуск из корня проекта: ``python research/scripts/run_holdout.py``. Результат — ``research/results/holdout.csv``.
Детектор проходит весь ряд судна (часть разработки и отложенную часть подряд), метрики — на отложенной части.
Режимы: ``zero`` — без настройки; ``own`` — настройка на части разработки того же судна (то же судно, будущее
время); ``lovo`` — настройка на частях разработки двух других судов (невиданное судно).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import baselines, deep, filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    UNLABELED_SETS,
    Track,
    holdout_start_s,
    load_track,
)
from app.anomaly_research.features import (
    automaton_features,
    build_features,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.metrics import (
    confusion_counts,
    evaluate_mask,
    mcc_from_counts,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    RESULTS_DIR,
    _mcc_curve,
    dev_track,
    other_sets,
    save_results,
    select_score_threshold,
)

SEED = 0
REGIMES = ("own", "lovo")
DECISION_LAG_S = 300.0
MAX_TRAIN_POINTS = 150_000
BOUNDED_DELAY_GRID = (3, 5, 8, 12, 16, 20)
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


_FULL_TRACKS: dict[tuple[str, str], Track] = {}


def full_track(vessel: str, stands: str) -> Track:
    """Весь ряд судна: часть разработки и отложенная часть (кэш в процессе)."""
    key = (vessel, stands)
    if key not in _FULL_TRACKS:
        _FULL_TRACKS[key] = load_track(vessel, part="all", stands=stands, allow_holdout=True)
    return _FULL_TRACKS[key]


def train_tracks(regime: str, vessel: str, stands: str) -> list[Track]:
    """Обучающие ряды режима: часть разработки судна (``own``) или двух других судов (``lovo``)."""
    names = (vessel,) if regime == "own" else other_sets(vessel)
    return [dev_track(name, stands) for name in names]


def rows_for(method, family, regime, stands, track, predicted, scored=None, decided=None, note=""):
    """Строка результатов: метрики маски на отложенной части ряда."""
    mask = track.time_s >= holdout_start_s(track.name)
    part = track.subset(mask)
    metrics = evaluate_mask(
        part.time_s,
        part.x_m,
        part.y_m,
        part.truth,
        np.asarray(predicted, dtype=bool)[mask],
        None if scored is None else np.asarray(scored, dtype=bool)[mask],
        None if decided is None else np.asarray(decided, dtype=np.float64)[mask],
    )
    row = {
        "method": method,
        "family": family,
        "regime": regime,
        "stands": stands,
        "vessel": track.name,
        "sample": "holdout",
    }
    row.update(metrics)
    row.update({"n_points": float(len(part)), "n_anomaly": float(part.truth.sum()), "note": note})
    return [row]


def mcc_of(predicted: np.ndarray, truth: np.ndarray) -> float:
    """MCC маски."""
    return mcc_from_counts(*confusion_counts(predicted, truth))


def zero_job(vessel: str, stands: str) -> list[dict[str, object]]:
    """Методы без настройки: фильтры ИС, двойной фильтр Калмана, фильтры Калмана с параметрами kalman_intervals."""
    track = full_track(vessel, stands)
    rows = []
    for model, (predicted, scored, decided) in baselines.baseline_masks(track, baselines.REFERENCE_KALMAN).items():
        rows += rows_for(model, "базовые линии", "zero", stands, track, predicted, scored, decided)
    predicted, decided = filters.dual_kalman_detector(track, **DUAL_DEFAULT)
    removed = baselines.sat_water_removed(track)
    family = "кинематические правила и фильтры"
    rows += rows_for("Двойной фильтр Калмана", family, "zero", stands, track, predicted, None, decided)
    rows += rows_for(
        "Двойной фильтр Калмана + фильтры спутников и воды",
        family,
        "zero",
        stands,
        track,
        predicted | removed,
        None,
        decided,
    )
    return rows


def kalman_job(regime: str, vessel: str, stands: str) -> list[dict[str, object]]:
    """Базовые фильтры Калмана и интервалы с ограниченной задержкой, настроенные в режиме."""
    track = full_track(vessel, stands)
    trains = train_tracks(regime, vessel, stands)
    params = baselines.fit_kalman_baseline(trains)
    note = json.dumps({key: round(value, 3) for key, value in params.items()})
    rows = []
    for model, (predicted, scored, decided) in baselines.baseline_masks(track, params).items():
        if model in ("Фильтры спутников и воды", "Медианный фильтр", "Эвристический фильтр"):
            continue
        rows += rows_for(model, "базовые линии", regime, stands, track, predicted, scored, decided, note)

    def change_of(series: Track) -> np.ndarray:
        return baselines.kalman_change_points(series, params["sigma_acc"], params["sigma_meas"], params["tau"])

    train_changes = [(change_of(series), series.truth) for series in trains]
    points = max(
        BOUNDED_DELAY_GRID,
        key=lambda d: sum(mcc_of(baselines.short_interval_mask(change, d), truth) for change, truth in train_changes),
    )
    change = change_of(track)
    ids = baselines.interval_ids(change)
    starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
    confirm = np.minimum(starts[ids] + points - 1, len(track) - 1)
    decided = np.maximum(
        np.minimum(baselines.interval_decided_at(track.time_s, change), track.time_s[confirm]), track.time_s
    )
    rows += rows_for(
        "Фильтр Калмана с интервалами, ограниченная задержка",
        "обнаружение смены режима",
        regime,
        stands,
        track,
        baselines.short_interval_mask(change, points),
        None,
        decided,
        f"D = {points}; {note}",
    )
    return rows


def filter_job(regime: str, vessel: str, stands: str) -> list[dict[str, object]]:
    """Робастный фильтр WoLF (порог по обучающим рядам) и двойной фильтр Калмана с выбором по сетке."""
    track = full_track(vessel, stands)
    trains = train_tracks(regime, vessel, stands)
    family = "кинематические правила и фильтры"
    tau = select_score_threshold([(filters.kalman_scores(series, weighting="imq"), series.truth) for series in trains])
    scores = filters.kalman_scores(track, weighting="imq")
    scored = np.isfinite(scores)
    rows = rows_for(
        "Робастный фильтр Калмана WoLF (IMQ)",
        family,
        regime,
        stands,
        track,
        np.where(scored, scores, -np.inf) > tau,
        scored,
        None,
        f"порог {tau:.4g}",
    )
    best = max(
        DUAL_GRID,
        key=lambda params: sum(
            mcc_of(filters.dual_kalman_detector(series, **params)[0], series.truth) for series in trains
        ),
    )
    predicted, decided = filters.dual_kalman_detector(track, **best)
    rows += rows_for(
        "Двойной фильтр Калмана, выбор по сетке", family, regime, stands, track, predicted, None, decided, str(best)
    )
    return rows


def feature_table(track: Track, sensors: bool) -> pd.DataFrame:
    """Признаки бустинга: причинные признаки с будущим окном и признаки автомата доверия."""
    return pd.concat([build_features(track, lookahead=True, sensors=sensors), automaton_features(track)], axis=1)


def boosting_job(regime: str, vessel: str, stands: str, sensors: bool) -> list[dict[str, object]]:
    """Градиентный бустинг по причинным признакам, обученный в режиме."""
    rng = np.random.default_rng(SEED)
    parts, labels = [], []
    for series in train_tracks(regime, vessel, stands):
        frame = feature_table(series, sensors)
        rows = np.arange(len(series))
        if rows.size > MAX_TRAIN_POINTS:
            rows = np.sort(rng.choice(rows, MAX_TRAIN_POINTS, replace=False))
        parts.append(frame.iloc[rows])
        labels.append(series.truth[rows])
    y_train = np.concatenate(labels)
    weights = np.concatenate([np.full(len(part), 1.0 / len(part)) for part in parts]) * len(y_train)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=SEED).fit(
        pd.concat(parts), y_train, sample_weight=weights
    )
    grid = np.linspace(0.02, 0.98, 49)
    curves = [_mcc_curve(model.predict_proba(part)[:, 1], truth, grid) for part, truth in zip(parts, labels)]
    tau = float(grid[int(np.argmax(np.sum(curves, axis=0)))])
    track = full_track(vessel, stands)
    probability = model.predict_proba(feature_table(track, sensors))[:, 1]
    name = "Градиентный бустинг (задержка 5 мин, " + ("спутники и вода)" if sensors else "без спутников и воды)")
    return rows_for(
        name,
        "классическое машинное обучение",
        regime,
        stands,
        track,
        probability > tau,
        None,
        track.time_s + DECISION_LAG_S,
        f"порог {tau:.2f}",
    )


def forest_job(vessel: str, stands: str) -> list[dict[str, object]]:
    """Изолирующий лес, обученный на неразмеченных наборах; порог — по обучающим рядам режима."""
    rng = np.random.default_rng(SEED)
    samples = []
    for name in UNLABELED_SETS:
        frame = build_features(load_track(name, max_rows=300_000), lookahead=True, sensors=False)
        samples.append(frame.iloc[np.sort(rng.choice(len(frame), 20_000, replace=False))])
    train = pd.concat(samples)
    scaler = RobustScaler().fit(train)
    forest = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=1).fit(scaler.transform(train))

    def score(series: Track) -> np.ndarray:
        return -forest.score_samples(scaler.transform(build_features(series, lookahead=True, sensors=False)))

    track = full_track(vessel, stands)
    scores = score(track)
    rows = []
    for regime in REGIMES:
        tau = select_score_threshold([(score(series), series.truth) for series in train_tracks(regime, vessel, stands)])
        rows += rows_for(
            "Изолирующий лес (обучен на неразмеченных наборах)",
            "классическое машинное обучение",
            regime,
            stands,
            track,
            scores > tau,
            None,
            track.time_s + DECISION_LAG_S,
            f"порог {tau:.4g}",
        )
    return rows


def gru_job(regime: str, vessel: str, stands: str) -> list[dict[str, object]]:
    """GRU с предобучением на неразмеченных наборах, со спутниками и водой, решение с задержкой 20 точек."""
    torch.set_num_threads(1)
    trains = train_tracks(regime, vessel, stands)
    pretrained = deep.SequenceModel(deep.N_KINEMATIC_INPUTS + 2, 4, "gru")
    pretrained.load_state_dict(torch.load(RESULTS_DIR.parent / "cache" / "models" / "forecaster_gru_sensors.pt"))
    model = deep.train_tagger(
        [(deep.make_inputs(series, True), series.truth) for series in trains], "gru", pretrained=pretrained
    )
    outputs = [
        (deep.tagger_scores(model, series, deep.make_inputs(series, True))["late"], series.truth) for series in trains
    ]
    tau = select_score_threshold(outputs, 100)
    track = full_track(vessel, stands)
    output = deep.tagger_scores(model, track, deep.make_inputs(track, True))
    return rows_for(
        "GRU с предобучением (спутники и вода, задержка 20 точек)",
        "глубокое обучение",
        regime,
        stands,
        track,
        output["late"] > tau,
        None,
        output["decided"],
        f"порог {tau:.3f}",
    )


def main() -> None:
    """Считает финалистов на отложенной части и сохраняет таблицу."""
    jobs = []
    for stands in ("keep", "drop"):
        for vessel in LABELED_SETS:
            jobs.append(delayed(zero_job)(vessel, stands))
            jobs.append(delayed(forest_job)(vessel, stands))
            for regime in REGIMES:
                jobs.append(delayed(kalman_job)(regime, vessel, stands))
                jobs.append(delayed(filter_job)(regime, vessel, stands))
                jobs += [delayed(boosting_job)(regime, vessel, stands, sensors) for sensors in (True, False)]
                if stands == "keep":
                    jobs.append(delayed(gru_job)(regime, vessel, stands))
    rows = [row for part in Parallel(n_jobs=5)(jobs) for row in part]
    print("Результаты:", save_results(rows, "holdout"))
    frame = pd.DataFrame(rows)
    for stands in ("keep", "drop"):
        wide = frame[frame["stands"] == stands].pivot_table(
            index=["method", "regime"], columns="vessel", values=["mcc", "fp_share"], sort=False
        )
        wide[("mcc", "mean")] = wide["mcc"].mean(axis=1)
        print(f"\nОтложенная часть, стоянки: {stands}")
        print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
