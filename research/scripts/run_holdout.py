"""Финалисты и базовые линии на отложенной части размеченных наборов: два варианта проверки.

Запуск из корня проекта: ``python research/scripts/run_holdout.py a`` или ``python research/scripts/run_holdout.py b``.

Вариант ``a`` — прежняя граница: метрики на отложенной части (время не меньше 0.7 наибольшего времени набора);
режим ``own`` настраивается на части разработки судна. Результат — ``research/results_2/holdout.csv``. Проверка не
независимая: результаты первого прогона на этой части известны.

Вариант ``b`` — блоки по времени: весь ряд судна делится на пять равных по времени блоков; метрики считаются на
блоках 2–5; режим ``own`` для блока настраивается на всех предыдущих блоках (расширяющееся окно). Результат —
``research/results_2/holdout_b.csv``.

Детектор всегда проходит весь ряд судна подряд. Режимы: ``zero`` — без настройки; ``own`` — настройка на прошлом
того же судна; ``lovo`` — настройка на частях разработки двух других судов (невиданное судно).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_filters import DUAL_GRID, dual_with_water  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines, deep, filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    UNLABELED_SETS,
    Track,
    holdout_start_s,
    load_track,
)
from app.anomaly_research.features import (  # noqa: E402  pylint: disable=wrong-import-position
    automaton_features,
    build_features,
    dual_features,
    kalman_features,
)
from app.anomaly_research.metrics import (
    confusion_counts,
    mcc_from_counts,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    RESULTS_DIR,
    _mcc_curve,
    dev_track,
    evaluate_subset,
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
N_BLOCKS = 5
HOLDOUT_SHARE = 0.7
KINEMATIC = "кинематические правила и фильтры"
ML = "классическое машинное обучение"
BOOSTING_VARIANTS = {
    "Градиентный бустинг (задержка 5 мин, спутники и вода)": (True, False),
    "Градиентный бустинг (задержка 5 мин, без спутников и воды)": (False, False),
    "Градиентный бустинг и фильтры Калмана (задержка 5 мин, спутники и вода)": (True, True),
    "Градиентный бустинг и фильтры Калмана (задержка 5 мин, без спутников и воды)": (False, True),
}
# Вариант проверки и номер блока: задаются в начале каждого задания (задания идут в отдельных процессах).
_SPLIT: list[object] = ["a", 0]
_FULL_TRACKS: dict[tuple[str, str], Track] = {}


def set_split(split: tuple[str, int]) -> None:
    """Запоминает вариант проверки (``a`` или ``b``) и номер оцениваемого блока для функций задания."""
    _SPLIT[0], _SPLIT[1] = split


def full_track(vessel: str, stands: str) -> Track:
    """Весь ряд судна: часть разработки и отложенная часть (кэш в процессе)."""
    key = (vessel, stands)
    if key not in _FULL_TRACKS:
        _FULL_TRACKS[key] = load_track(vessel, part="all", stands=stands, allow_holdout=True)
    return _FULL_TRACKS[key]


def block_bounds_s(vessel: str) -> tuple[float, float]:
    """Границы оцениваемого блока варианта ``b`` по времени, с."""
    block_s = holdout_start_s(vessel) / HOLDOUT_SHARE / N_BLOCKS
    return _SPLIT[1] * block_s, (_SPLIT[1] + 1) * block_s


def eval_mask(track: Track) -> np.ndarray:
    """Маска оцениваемых точек ряда: отложенная часть (вариант ``a``) или блок (вариант ``b``)."""
    if _SPLIT[0] == "a":
        return track.time_s >= holdout_start_s(track.name)
    first, last = block_bounds_s(track.name)
    if _SPLIT[1] == N_BLOCKS - 1:
        return track.time_s >= first
    return (track.time_s >= first) & (track.time_s < last)


def train_tracks(regime: str, vessel: str, stands: str) -> list[Track]:
    """Обучающие ряды режима: прошлое судна (``own``) или части разработки двух других судов (``lovo``)."""
    if regime == "lovo":
        return [dev_track(name, stands) for name in other_sets(vessel)]
    if _SPLIT[0] == "a":
        return [dev_track(vessel, stands)]
    track = full_track(vessel, stands)
    return [track.subset(track.time_s < block_bounds_s(vessel)[0])]


def rows_for(method, family, regime, stands, track, predicted, scored=None, decided=None, note=""):
    """Строка результатов: метрики маски на оцениваемой части ряда."""
    sample = "holdout" if _SPLIT[0] == "a" else f"block{_SPLIT[1] + 1}"
    row = {
        "method": method,
        "family": family,
        "regime": regime,
        "stands": stands,
        "vessel": track.name,
        "sample": sample,
    }
    row.update(evaluate_subset(track, eval_mask(track), predicted, scored, decided))
    row["note"] = note
    return [row]


def mcc_of(predicted: np.ndarray, truth: np.ndarray) -> float:
    """MCC маски."""
    return mcc_from_counts(*confusion_counts(predicted, truth))


def zero_job(vessel: str, stands: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Методы без настройки: фильтры ИС, фильтры Калмана с параметрами kalman_intervals, двойной фильтр Калмана."""
    set_split(split)
    track = full_track(vessel, stands)
    rows = []
    for model, (predicted, scored, decided) in baselines.baseline_masks(track, baselines.REFERENCE_KALMAN).items():
        rows += rows_for(model, "базовые линии", "zero", stands, track, predicted, scored, decided)
    variants = (
        ("none", "Двойной фильтр Калмана"),
        ("candidate", "Двойной фильтр Калмана + вода на уровне кандидата"),
        ("shore", "Двойной фильтр Калмана + вода с допуском у берега"),
        ("point", "Двойной фильтр Калмана + фильтры спутников и воды"),
    )
    for mode, name in variants:
        predicted, decided = dual_with_water(track, {**DUAL_DEFAULT, "water_mode": mode})
        rows += rows_for(name, KINEMATIC, "zero", stands, track, predicted, None, decided)
    return rows


def kalman_job(regime: str, vessel: str, stands: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Базовые фильтры Калмана и интервалы с ограниченной задержкой, настроенные в режиме."""
    set_split(split)
    track = full_track(vessel, stands)
    trains = [
        series for series in train_tracks(regime, vessel, stands) if series.truth.any() and not series.truth.all()
    ]
    if not trains:
        return []
    params = baselines.fit_kalman_baseline(trains)
    note = json.dumps({key: round(value, 3) for key, value in params.items()})
    rows = []
    for model, (predicted, scored, decided) in baselines.baseline_masks(track, params).items():
        if model in ("Фильтры спутников и воды", "Медианный фильтр", "Эвристический фильтр"):
            continue
        rows += rows_for(model, "базовые линии", regime, stands, track, predicted, scored, decided, note)

    def change_of(series: Track) -> np.ndarray:
        return baselines.kalman_change_points(series, params["sigma_acc"], params["sigma_meas"], params["tau"])

    train_changes = [(change_of(series), series.truth, series.time_s) for series in trains]
    points = max(
        BOUNDED_DELAY_GRID,
        key=lambda d: sum(
            mcc_of(baselines.bounded_interval_mask(times, change, d)[0], truth)
            for change, truth, times in train_changes
        ),
    )
    bounded, decided = baselines.bounded_interval_mask(track.time_s, change_of(track), points)
    rows += rows_for(
        "Фильтр Калмана с интервалами, ограниченная задержка",
        "обнаружение смены режима",
        regime,
        stands,
        track,
        bounded,
        None,
        decided,
        f"D = {points}; {note}",
    )
    return rows


def filter_job(regime: str, vessel: str, stands: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Робастный фильтр WoLF (порог по обучающим рядам) и двойной фильтр Калмана с выбором по сетке."""
    set_split(split)
    track = full_track(vessel, stands)
    trains = [series for series in train_tracks(regime, vessel, stands) if series.truth.any()]
    if not trains:
        return []
    tau = select_score_threshold([(filters.kalman_scores(series, weighting="imq"), series.truth) for series in trains])
    scores = filters.kalman_scores(track, weighting="imq")
    scored = np.isfinite(scores)
    wolf = np.where(scored, scores, -np.inf) > tau
    rows = rows_for(
        "Робастный фильтр Калмана WoLF (IMQ)", KINEMATIC, regime, stands, track, wolf, scored, None, f"{tau:.4g}"
    )
    values = [
        sum(mcc_of(dual_with_water(series, params)[0], series.truth) for series in trains) for params in DUAL_GRID
    ]
    for with_water, label in ((False, ", выбор по сетке"), (True, " с признаком воды, выбор по сетке")):
        numbers = [n for n, params in enumerate(DUAL_GRID) if with_water or params["water_mode"] == "none"]
        best = DUAL_GRID[max(numbers, key=lambda n: values[n])]
        predicted, decided = dual_with_water(track, best)
        rows += rows_for(
            "Двойной фильтр Калмана" + label, KINEMATIC, regime, stands, track, predicted, None, decided, str(best)
        )
    return rows


def feature_table(track: Track, sensors: bool, combine: bool) -> pd.DataFrame:
    """Признаки бустинга: причинные признаки с будущим окном, автомат доверия; при ``combine`` — фильтры Калмана."""
    parts = [build_features(track, lookahead=True, sensors=sensors), automaton_features(track)]
    if combine:
        parts += [kalman_features(track), dual_features(track)]
    return pd.concat(parts, axis=1)


def boosting_job(regime: str, vessel: str, stands: str, name: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Градиентный бустинг по причинным признакам (вариант ``name``), обученный в режиме."""
    set_split(split)
    sensors, combine = BOOSTING_VARIANTS[name]
    rng = np.random.default_rng(SEED)
    parts, labels = [], []
    for series in train_tracks(regime, vessel, stands):
        frame = feature_table(series, sensors, combine)
        rows = np.arange(len(series))
        if rows.size > MAX_TRAIN_POINTS:
            rows = np.sort(rng.choice(rows, MAX_TRAIN_POINTS, replace=False))
        parts.append(frame.iloc[rows])
        labels.append(series.truth[rows])
    y_train = np.concatenate(labels)
    if len(np.unique(y_train)) < 2:
        return []
    weights = np.concatenate([np.full(len(part), 1.0 / len(part)) for part in parts]) * len(y_train)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=SEED).fit(
        pd.concat(parts), y_train, sample_weight=weights
    )
    grid = np.linspace(0.02, 0.98, 49)
    curves = [_mcc_curve(model.predict_proba(part)[:, 1], truth, grid) for part, truth in zip(parts, labels)]
    tau = float(grid[int(np.argmax(np.sum(curves, axis=0)))])
    track = full_track(vessel, stands)
    probability = model.predict_proba(feature_table(track, sensors, combine))[:, 1]
    decided = track.time_s + DECISION_LAG_S
    return rows_for(name, ML, regime, stands, track, probability > tau, None, decided, f"порог {tau:.2f}")


def forest_job(vessel: str, stands: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """Изолирующий лес, обученный на неразмеченных наборах; порог — по обучающим рядам режима."""
    set_split(split)
    rng = np.random.default_rng(SEED)
    samples = []
    for name in UNLABELED_SETS:
        frame = build_features(load_track(name).subset(slice(0, 300_000)), lookahead=True, sensors=False)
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
        name = "Изолирующий лес (обучен на неразмеченных наборах)"
        rows += rows_for(
            name, ML, regime, stands, track, scores > tau, None, track.time_s + DECISION_LAG_S, f"{tau:.4g}"
        )
    return rows


def gru_job(regime: str, vessel: str, stands: str, split: tuple[str, int]) -> list[dict[str, object]]:
    """GRU с предобучением на неразмеченных наборах, со спутниками и водой, решение с задержкой 20 точек."""
    set_split(split)
    torch.set_num_threads(1)
    trains = train_tracks(regime, vessel, stands)
    pretrained = deep.SequenceModel(deep.N_KINEMATIC_INPUTS + 2, 4, "gru")
    pretrained.load_state_dict(torch.load(RESULTS_DIR.parent / "cache" / "models" / "forecaster_gru_sensors.pt"))
    parts = [(deep.make_inputs(series, True), series.truth) for series in trains]
    model = deep.train_tagger(parts, "gru", pretrained=pretrained)
    outputs = [
        (deep.tagger_scores(model, series, inputs)["late"], truth) for series, (inputs, truth) in zip(trains, parts)
    ]
    tau = select_score_threshold(outputs, 100)
    track = full_track(vessel, stands)
    output = deep.tagger_scores(model, track, deep.make_inputs(track, True))
    name = "GRU с предобучением (спутники и вода, задержка 20 точек)"
    return rows_for(
        name, "глубокое обучение", regime, stands, track, output["late"] > tau, None, output["decided"], f"{tau:.3f}"
    )


def main() -> None:
    """Считает финалистов и базовые линии в выбранном варианте проверки и сохраняет таблицу."""
    variant = sys.argv[1] if len(sys.argv) > 1 else "a"
    if variant not in ("a", "b"):
        raise SystemExit("Вариант проверки: a или b.")
    splits = [("a", 0)] if variant == "a" else [("b", block) for block in range(1, N_BLOCKS)]
    jobs = []
    for split in splits:
        for stands in ("keep", "drop") if variant == "a" else ("keep",):
            for vessel in LABELED_SETS:
                jobs.append(delayed(zero_job)(vessel, stands, split))
                if variant == "a":
                    jobs.append(delayed(forest_job)(vessel, stands, split))
                for regime in REGIMES:
                    jobs.append(delayed(kalman_job)(regime, vessel, stands, split))
                    jobs.append(delayed(filter_job)(regime, vessel, stands, split))
                    jobs += [delayed(boosting_job)(regime, vessel, stands, name, split) for name in BOOSTING_VARIANTS]
                    if variant == "a" and stands == "keep":
                        jobs.append(delayed(gru_job)(regime, vessel, stands, split))
    rows = [row for part in Parallel(n_jobs=5)(jobs) for row in part]
    print("Результаты:", save_results(rows, "holdout" if variant == "a" else "holdout_b"))
    frame = pd.DataFrame(rows)
    for stands in frame["stands"].unique():
        part = frame[frame["stands"] == stands]
        wide = part.groupby(["method", "regime", "vessel"], sort=False)["mcc"].mean().unstack("vessel")
        wide["mean"] = wide.mean(axis=1)
        wide["lag_ok"] = part.groupby(["method", "regime"], sort=False)["lag_ok"].min()
        print(f"\nВариант {variant}, стоянки: {stands}")
        print(wide.round(3).sort_values("mean", ascending=False).to_string())


if __name__ == "__main__":
    main()
