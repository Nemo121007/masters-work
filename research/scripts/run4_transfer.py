"""S-02: LOVO-перенос бустинга и GRU между судами (обучение на двух, проверка на третьем).

Запуск из корня проекта: ``python research/scripts/run4_transfer.py [reference] [boost] [gru]``. Результат —
``research/results/run_4/lovo.csv``. Без аргументов считаются все три части.

Для каждого проверяемого судна модели обучаются на частях разработки двух других судов (``t < 0.7T``) и
оцениваются на частях разработки проверяемого судна (выборки ``val`` и ``dev``). Сравнение:
- градиентный бустинг и GRU (три начальных значения) для двух наборов признаков: координаты и координаты со
  спутниками и водой;
- фильтр Калмана с повторным захватом (параметры ``fit_kalman_baseline`` по двум другим судам);
- скрытая марковская модель (прямой фильтр и сглаживание 20 точек, как в ``run_changepoint.py``).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position
import run4_filters as methods  # noqa: E402  pylint: disable=wrong-import-position
import run_changepoint as changepoint_script  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines, deep  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.features import automaton_features, build_features  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.metrics import mcc_from_counts  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    dev_track,
    other_sets,
    result_rows,
    summary_table,
)

FAMILY_ML = "классическое машинное обучение"
FAMILY_DEEP = "глубокое обучение"
FAMILY_STATE = "модели состояния"
SEED = 0
MAX_TRAIN_POINTS = 150_000
GRU_SEEDS = (0, 1, 2)
N_JOBS = 2
DUAL_OPTIONS = {
    "confirm_points": 6,
    "switch_points": 30,
    "margin_m": 100.0,
    "velocity_sd_cap": 5.0,
    "max_confirm_s": 300.0,
    "switch_travel_m": 200.0,
    "reacquire_travel_m": 0.0,
    "lost_after_s": 60.0,
}


def _row_present(name: str) -> bool:
    return (common.PARTS_DIR / f"{name}.csv").is_file()


def _save(name: str, rows: list[dict[str, object]]) -> None:
    if not _row_present(name):
        common.save_part(rows, name)


def _balanced_threshold(probability: np.ndarray, truth: np.ndarray, groups: np.ndarray) -> float:
    """Порог с наибольшим средним MCC по двум обучающим судам."""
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


def hmm_job(vessel: str) -> list[dict[str, object]]:
    """LOVO-строки HMM (прямой фильтр и сглаживание 20 точек) для проверяемого судна."""
    rows = []
    for lag in (0, 20):
        rows += changepoint_script.hmm_job("lovo", vessel, "keep", lag)
    return rows


def kalman_job(vessel: str) -> list[dict[str, object]]:
    """LOVO-строки фильтра Калмана с повторным захватом для проверяемого судна."""
    train_tracks = [dev_track(other, "keep") for other in other_sets(vessel)]
    params = baselines.fit_kalman_baseline(train_tracks)
    track = dev_track(vessel, "keep")
    dual_params = {
        "sigma_acc": params["sigma_acc"],
        "sigma_meas": params["sigma_meas"],
        "tau": params["tau"],
        "speed_limit_mps": params["speed_limit"],
        "water_mode": "candidate",
        **DUAL_OPTIONS,
    }
    rows = []
    note = (
        f"sigma_acc {params['sigma_acc']:.4g}; sigma_meas {params['sigma_meas']:.4g}; "
        f"tau {params['tau']:.4g}; speed_limit {params['speed_limit']:.4g}"
    )
    for sensors, label in ((False, "координаты"), (True, "спутники и вода")):
        _, predicted, _, decided = methods.run_dual(track, dual_params, sensors)
        rows += result_rows(
            f"Фильтр Калмана с повторным захватом, {label}",
            FAMILY_STATE,
            "lovo",
            "keep",
            track,
            predicted,
            None,
            decided,
            note,
        )
    return rows


def boosting_job(vessel: str, sensors: bool) -> list[dict[str, object]]:
    """LOVO-строки градиентного бустинга для проверяемого судна и набора признаков."""
    rng = np.random.default_rng(SEED)
    sources = other_sets(vessel)
    parts, labels, groups = [], [], []
    for number, source in enumerate(sources):
        track = dev_track(source, "keep")
        frame = pd.concat(
            [build_features(track, lookahead=True, sensors=sensors), automaton_features(track)], axis=1
        )
        rows = np.arange(len(track))
        if rows.size > MAX_TRAIN_POINTS:
            rows = np.sort(rng.choice(rows, MAX_TRAIN_POINTS, replace=False))
        parts.append(frame.iloc[rows])
        labels.append(track.truth[rows])
        groups.append(np.full(rows.size, number))
    x_train, y_train, group = pd.concat(parts), np.concatenate(labels), np.concatenate(groups)
    weights = np.concatenate([np.full(part.shape[0], 1.0 / part.shape[0]) for part in parts]) * len(x_train)
    started = time.perf_counter()
    model = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
    model.fit(x_train, y_train, sample_weight=weights)
    tau = _balanced_threshold(model.predict_proba(x_train)[:, 1], y_train, group)
    track = dev_track(vessel, "keep")
    target = pd.concat(
        [build_features(track, lookahead=True, sensors=sensors), automaton_features(track)], axis=1
    )
    predicted = model.predict_proba(target)[:, 1] > tau
    label = "спутники и вода" if sensors else "координаты"
    note = f"порог {tau:.3f}; точек {len(x_train)}; обучение {time.perf_counter() - started:.0f} с"
    return result_rows(
        f"Градиентный бустинг, {label}",
        FAMILY_ML,
        "lovo",
        "keep",
        track,
        predicted,
        None,
        track.time_s + common.DECISION_LAG_S,
        note,
    )


def gru_job(vessel: str, sensors: bool, seed: int) -> list[dict[str, object]]:
    """LOVO-строки GRU для проверяемого судна, набора признаков и начального значения."""
    torch.set_num_threads(1)
    sources = other_sets(vessel)
    source_tracks = [dev_track(source, "keep") for source in sources]
    source_inputs = [deep.make_inputs(track, sensors) for track in source_tracks]
    started = time.perf_counter()
    model = deep.train_tagger(
        [(inputs, track.truth) for inputs, track in zip(source_inputs, source_tracks)],
        "gru",
        seed=seed,
    )
    train_outputs = [
        deep.tagger_scores(model, track, inputs) for track, inputs in zip(source_tracks, source_inputs)
    ]
    choices = {}
    for key in ("now", "late"):
        choices[key] = common.select_threshold(
            [(output[key], track.truth, None) for output, track in zip(train_outputs, source_tracks)], 100
        )
    key = max(choices, key=lambda variant: choices[variant][1])
    tau = choices[key][0]
    track = dev_track(vessel, "keep")
    output = deep.tagger_scores(model, track, deep.make_inputs(track, sensors))
    label = "спутники и вода" if sensors else "координаты"
    variant = "без задержки" if key == "now" else "задержка 20 точек"
    decided = output["decided"] if key == "late" else None
    note = (
        f"порог {tau:.3f}; {variant}; seed {seed}; обучение {time.perf_counter() - started:.0f} с"
    )
    return result_rows(
        f"Рекуррентная сеть GRU, {label}",
        FAMILY_DEEP,
        "lovo",
        "keep",
        track,
        output[key] > tau,
        None,
        decided,
        note,
    )


def main() -> None:
    """Считает выбранные части LOVO-переноса и печатает сводку."""
    requested = set(sys.argv[1:] or ["reference", "boost", "gru"])
    if "reference" in requested:
        jobs = [delayed(hmm_job)(v) for v in LABELED_SETS] + [
            delayed(kalman_job)(v) for v in LABELED_SETS
        ]
        outputs = Parallel(n_jobs=N_JOBS)(jobs)
        for vessel, rows in zip(LABELED_SETS, outputs[: len(LABELED_SETS)]):
            _save(f"lovo_hmm_{vessel}", rows)
        for vessel, rows in zip(LABELED_SETS, outputs[len(LABELED_SETS) :]):
            _save(f"lovo_kalman_{vessel}", rows)
    if "boost" in requested:
        specs = [(sensors, vessel) for sensors in (False, True) for vessel in LABELED_SETS]
        outputs = Parallel(n_jobs=N_JOBS)(
            delayed(boosting_job)(vessel, sensors) for sensors, vessel in specs
        )
        for (sensors, vessel), rows in zip(specs, outputs):
            _save(f"lovo_boosting_{vessel}_{int(sensors)}", rows)
    if "gru" in requested:
        specs = [
            (sensors, vessel, seed)
            for sensors in (False, True)
            for vessel in LABELED_SETS
            for seed in GRU_SEEDS
        ]
        outputs = Parallel(n_jobs=N_JOBS)(
            delayed(gru_job)(vessel, sensors, seed) for sensors, vessel, seed in specs
        )
        for (sensors, vessel, seed), rows in zip(specs, outputs):
            _save(f"lovo_gru_{vessel}_{int(sensors)}_{seed}", rows)
    frame = common.collect("lovo_", "lovo")
    for sample in ("val", "dev"):
        print(f"\nВыборка {sample}")
        print(summary_table(
            [
                {
                    "method": row["method"],
                    "regime": row["regime"],
                    "stands": row["stands"],
                    "vessel": row["vessel"],
                    "sample": row["sample"],
                    "mcc": row["mcc"],
                    "recall": row["recall"],
                    "fp_share": row["fp_share"],
                    "lag_ok": row["lag_ok"],
                }
                for row in frame.to_dict("records")
            ],
            sample,
            "keep",
        ).to_string())


if __name__ == "__main__":
    main()
