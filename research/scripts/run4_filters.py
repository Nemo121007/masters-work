"""Четвёртый заход: методы без обучаемых весов при единых настройках для всех судов.

Запуск из корня проекта: ``python research/scripts/run4_filters.py val`` (или ``holdout block2 …``; несколько
выборок через пробел). Режим ``fixed`` — параметры из ``FIXED`` (заданы вручную, запись 2 журнала); режим
``common`` — одна конфигурация на три судна: шумы фильтров Калмана — общая устойчивая оценка по обучающим частям,
остальные параметры и порог — по сетке с наибольшим средним по судам MCC на обучающих частях.
Результат — ``research/results/run_4/filters.csv`` и ``noise_params.json``.
"""

from __future__ import annotations

# Функции расчёта методов имеют общую сигнатуру: часть параметров отдельным методам не нужна.
# pylint: disable=unused-argument

import json
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position
from run_filters import dual_with_water  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import (  # noqa: E402  pylint: disable=wrong-import-position
    baselines,
    changepoint,
    filters,
    kinematic,
)
from app.anomaly_research.data import Track, duplicate_keep_mask  # noqa: E402  pylint: disable=wrong-import-position

STATE, RULES, SMOOTH, CHANGE = "модели состояния", "правила", "сглаживание", "смена режима"
MANUAL_SIGMA = {"sigma_acc": 0.03, "sigma_meas": 5.0}
CHI999 = 13.8
PHYSICAL_SPEED_MPS = 25.0
TAU_GRID = (13.8, 30.0, 60.0, 120.0, 250.0, 500.0, 1000.0)
CONFIRM_S = 60.0
CUSUM_CAP = 30.0
N_JOBS = 3
Output = tuple[str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]


def grid(**axes: tuple) -> list[dict[str, object]]:
    """Декартово произведение значений параметров."""
    return [dict(zip(axes, values)) for values in product(*axes.values())]


def sat_removed(track: Track) -> np.ndarray:
    """Маска точек, которые удаляет фильтр спутников (меньше 3 или не задано)."""
    return ~(track.sat >= baselines.MIN_SATELLITES)


def run_dual(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Двойной фильтр Калмана; со спутниками и водой — вода на уровне кандидата или поточечно, спутники поточечно."""
    arguments = {key: value for key, value in params.items() if key != "confirm_s"}
    if "confirm_s" in params:
        arguments["confirm_points"] = int(round(params["confirm_s"] / float(np.median(np.diff(track.time_s)))))
    if not sensors:
        arguments["water_mode"] = "none"
    predicted, decided = dual_with_water(track, arguments)
    if sensors:
        predicted = predicted | sat_removed(track)
    return "mask", predicted, None, decided


_CHANGES: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def run_bounded(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Фильтр Калмана с интервалами при ограниченной задержке на ряду без серий дублей после скачка."""
    key = (track.name, params["sigma_acc"], params["sigma_meas"], params["tau"])
    if key not in _CHANGES:
        keep = duplicate_keep_mask(track, "jump", PHYSICAL_SPEED_MPS)
        change = baselines.kalman_change_points(
            track.subset(keep), params["sigma_acc"], params["sigma_meas"], params["tau"]
        )
        _CHANGES[key] = (keep, change)
    keep, change = _CHANGES[key]
    predicted, decided = baselines.bounded_interval_mask(track.time_s[keep], change, int(params["min_points"]))
    full = np.ones(len(track), dtype=bool)
    full[keep] = predicted
    moments = np.zeros(len(track))
    moments[keep] = decided
    # Удалённая точка: повтор распознаётся в момент точки, первая точка серии — с приходом следующей точки.
    following = np.minimum(np.r_[track.time_s[1:], track.time_s[-1]], track.time_s + common.DECISION_LAG_S)
    repeat = np.r_[False, (np.diff(track.lat_deg) == 0.0) & (np.diff(track.lon_deg) == 0.0)]
    moments[~keep] = np.where(repeat, track.time_s, following)[~keep]
    return "mask", full, None, moments


_POINTWISE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def run_pointwise(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Фильтр Калмана с поточечной проверкой χ² и перезапуском после серии отвергнутых точек."""
    key = (track.name, params["sigma_acc"], params["sigma_meas"])
    if key not in _POINTWISE:
        # Все пороги сетки считаются за один проход: расчёт векторизован по порогам.
        scores, rejected = baselines.kalman_detect(
            track, params["sigma_acc"], params["sigma_meas"], PHYSICAL_SPEED_MPS, np.array(TAU_GRID)
        )
        _POINTWISE[key] = (rejected, ~np.isnan(scores))
    rejected, scored = _POINTWISE[key]
    number = TAU_GRID.index(params["tau"])
    return "mask", rejected[number], scored[number], None


def run_wolf(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Робастный фильтр WoLF: оценка — квадрат нормированной невязки."""
    scores = filters.kalman_scores(track, params["sigma_acc"], params["sigma_meas"], weighting="imq", scale=CHI999)
    return "score", scores, None, None


def run_switching(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Переключаемый фильтр Калмана: оценка — апостериорная вероятность режима «аномалия»."""
    scores = filters.switching_kalman_scores(
        track, params["sigma_acc"], params["sigma_meas"], exit_probability=params["exit_probability"]
    )
    return "score", scores, None, None


def run_cusum(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """CUSUM по логарифму оценки фильтра Калмана с отвержением и конусом достижимости."""
    nis = filters.kalman_scores(
        track, params["sigma_acc"], params["sigma_meas"], weighting="gate", scale=CHI999, velocity_sd_cap=5.0
    )
    return "score", changepoint.cusum_scores(np.log1p(nis), np.log1p(CHI999), CUSUM_CAP), None, None


def run_sat_water(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Фильтры спутников и воды без детектора по координатам."""
    return "mask", np.zeros(len(track), dtype=bool), None, None


def run_automaton(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Кинематический автомат доверия."""
    arguments = {key: value for key, value in params.items() if not key.startswith("sigma")}
    if arguments.pop("frozen", False):
        arguments.update(frozen_offset_m=1000.0, moving_spread_m=30.0)
    predicted, decided = kinematic.trust_automaton(track, **arguments)
    return "mask", predicted, None, decided


def run_median(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Медианный фильтр: предел скорости от последней принятой точки."""
    return "mask", baselines.median_filter_mask(track, params["max_speed_mps"]), None, None


def run_hampel(track: Track, params: dict[str, object], sensors: bool) -> Output:
    """Фильтр Хэмпеля с задержкой: оценка — отклонение от медианы окна в единицах робастного разброса."""
    scores, decided = filters.hampel_scores(track, params["half_window_s"])
    return "score", scores, None, decided


@dataclass
class Method:
    """Метод четвёртого захода: функция расчёта, значения ``fixed`` и сетка ``common``.

    Attributes:
        name: Название метода.
        family: Класс методов.
        run: Функция расчёта по ряду, параметрам и признаку набора со спутниками и водой.
        fixed: Параметры режима ``fixed`` (для методов с оценкой — с ключом ``threshold``); ``None`` — режима нет.
        common: Сетка параметров режима ``common``; пустая — режима нет.
        common_sensors: Сетка для набора признаков со спутниками и водой; ``None`` — та же сетка.
        fixed_sensors: Дополнительные параметры ``fixed`` для набора со спутниками и водой.
        kalman: Метод использует шумы фильтра Калмана.
        own_sensors: Метод сам учитывает спутники и воду (поточечные фильтры поверх не добавляются).
        coords: Метод считается на наборе «только координаты».
    """

    name: str
    family: str
    run: Callable[[Track, dict[str, object], bool], Output]
    fixed: Optional[dict[str, object]] = None
    common: list[dict[str, object]] = field(default_factory=list)
    common_sensors: Optional[list[dict[str, object]]] = None
    fixed_sensors: dict[str, object] = field(default_factory=dict)
    kalman: bool = True
    own_sensors: bool = False
    coords: bool = True


DUAL_FIXED = {"tau": CHI999, "confirm_points": 6, "speed_limit_mps": PHYSICAL_SPEED_MPS, "switch_points": 30}
DUAL_AXES = {
    "tau": TAU_GRID,
    "confirm_points": (6, 20),
    "speed_limit_mps": (15.0, 25.0),
    "reacquire_travel_m": (0.0, 100.0),
    "switch_points": (30,),
}
METHODS = [
    Method(
        "Фильтр Калмана с повторным захватом",
        STATE,
        run_dual,
        DUAL_FIXED,
        grid(**DUAL_AXES),
        grid(**DUAL_AXES, water_mode=("candidate", "point")),
        {"water_mode": "candidate"},
        own_sensors=True,
    ),
    Method(
        "Фильтр Калмана с повторным захватом, подтверждение 60 с",
        STATE,
        run_dual,
        {key: value for key, value in DUAL_FIXED.items() if key != "confirm_points"} | {"confirm_s": CONFIRM_S},
        fixed_sensors={"water_mode": "candidate"},
        own_sensors=True,
    ),
    Method(
        "Фильтр Калмана с интервалами, ограниченная задержка, без серий дублей после скачка",
        STATE,
        run_bounded,
        {"tau": CHI999, "min_points": 6},
        grid(tau=TAU_GRID, min_points=(3, 5, 8, 12, 16, 20, 30)),
    ),
    Method("Фильтр Калмана с поточечной проверкой χ²", STATE, run_pointwise, {"tau": CHI999}, grid(tau=TAU_GRID)),
    Method("Робастный фильтр WoLF", STATE, run_wolf, {"threshold": CHI999}, [{}]),
    Method(
        "Переключаемый фильтр Калмана",
        STATE,
        run_switching,
        {"threshold": 0.5, "exit_probability": 1e-2},
        grid(exit_probability=(1e-2, 1e-3)),
    ),
    Method("Фильтры спутников и воды", RULES, run_sat_water, {}, kalman=False, coords=False),
    Method(
        "Кинематический автомат доверия",
        RULES,
        run_automaton,
        {"speed_limit_mps": PHYSICAL_SPEED_MPS, "window_s": 120.0},
        grid(speed_limit_mps=(15.0, 25.0), window_s=(120.0, 300.0), frozen=(False, True)),
        kalman=False,
    ),
    Method(
        "Медианный фильтр",
        SMOOTH,
        run_median,
        {"max_speed_mps": baselines.MEDIAN_MAX_SPEED_MPS},
        grid(max_speed_mps=(5.0, 10.0, 15.0, baselines.MEDIAN_MAX_SPEED_MPS, 25.0, 35.0, 50.0)),
        kalman=False,
    ),
    Method(
        "Фильтр Хэмпеля",
        SMOOTH,
        run_hampel,
        {"threshold": 3.0, "half_window_s": 150.0},
        grid(half_window_s=(60.0, 150.0)),
        kalman=False,
    ),
    Method("CUSUM по невязкам фильтра Калмана", CHANGE, run_cusum, None, [{}]),
]


_OUTPUTS: dict[tuple, Output] = {}


def outputs_for(
    method: Method, tracks: list[Track], params: dict[str, object], sensors: bool
) -> list[tuple[str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]]:
    """Выходы метода по судам; для набора со спутниками и водой — с маской точек, удаляемых поточечно.

    Returns:
        По судам — вид выхода, маска или оценки, маска точек с оценкой, моменты решения, маска удаляемых точек.
    """
    results = []
    for track in tracks:
        # Метод без собственного входа спутников и воды даёт один выход для обоих наборов признаков.
        key = (method.name, track.name, json.dumps(params, sort_keys=True))
        if method.own_sensors:
            kind, values, scored, decided = method.run(track, params, sensors)
        else:
            if key not in _OUTPUTS:
                _OUTPUTS[key] = method.run(track, params, sensors)
            kind, values, scored, decided = _OUTPUTS[key]
        removed = baselines.sat_water_removed(track) if sensors and not method.own_sensors else None
        results.append((kind, values, scored, decided, removed))
    return results


def train_value(outputs: list, tracks: list[Track], trains: list[np.ndarray]) -> tuple[float, Optional[float]]:
    """Средний по судам MCC на обучающих частях; для выходов с оценкой — вместе с общим порогом."""
    if outputs[0][0] == "score":
        parts = [
            (values[train], track.truth[train], None if removed is None else removed[train])
            for (_, values, _, _, removed), track, train in zip(outputs, tracks, trains)
        ]
        tau, value = common.select_threshold(parts)
        return value, tau
    total = 0.0
    for (_, values, scored, _, removed), track, train in zip(outputs, tracks, trains):
        predicted = values if removed is None else values | removed
        has_score = None if scored is None else (scored if removed is None else scored | removed)[train]
        total += common.mask_mcc(predicted[train], track.truth[train], has_score)
    return total / len(tracks), None


def final_masks(output: tuple, tau: Optional[float]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Маска аномалий и маска точек с оценкой по выходу метода и порогу."""
    kind, values, scored, _, removed = output
    if kind == "score":
        scored = np.isfinite(values)
        values = np.where(scored, values, -np.inf) > tau
    if removed is not None:
        values = values | removed
        scored = None if scored is None else scored | removed
    return values, None if scored is None or scored.all() else scored


def method_rows(method: Method, split: str, tracks: list[Track], sigma: dict[str, float]) -> list[dict[str, object]]:
    """Строки результатов метода на выборке: оба набора признаков и оба режима."""
    trains = [common.split_masks(track, split)[0] for track in tracks]
    rows = []
    for sensors in (False, True):
        if not sensors and not method.coords:
            continue
        features = common.SENSORS if sensors else common.COORDS
        runs = []
        if method.fixed is not None:
            params = dict(method.fixed) | (method.fixed_sensors if sensors else {})
            tau = params.pop("threshold", None)
            outputs = outputs_for(method, tracks, (MANUAL_SIGMA if method.kalman else {}) | params, sensors)
            note = dict(params) | ({} if tau is None else {"threshold": tau})
            runs.append(("fixed", outputs, tau, note))
        candidates = method.common_sensors if sensors and method.common_sensors is not None else method.common
        best = None
        for params in candidates:
            merged = (sigma if method.kalman else {}) | params
            outputs = outputs_for(method, tracks, merged, sensors)
            value, tau = train_value(outputs, tracks, trains)
            if best is None or value > best[0]:
                rounded = {
                    key: round(number, 4) if isinstance(number, float) else number for key, number in merged.items()
                }
                best = (value, outputs, tau, rounded | ({} if tau is None else {"threshold": round(tau, 4)}))
        if best is not None:
            runs.append(("common", *best[1:]))
        for regime, outputs, tau, note in runs:
            for track, output in zip(tracks, outputs):
                predicted, scored = final_masks(output, tau)
                rows.append(
                    common.result_row(
                        method.name,
                        method.family,
                        features,
                        regime,
                        split,
                        track,
                        predicted,
                        scored,
                        output[3],
                        str(note),
                    )
                )
    return rows


def common_sigma(split: str, tracks: list[Track]) -> dict[str, float]:
    """Общая устойчивая оценка шумов по обучающим частям трёх судов (кэш в ``noise_params.json``)."""
    path = common.PARTS_DIR / f"noise_{split}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    fit = baselines.fit_kalman_robust([track.subset(common.split_masks(track, split)[0]) for track in tracks])
    sigma = {"sigma_acc": float(fit["sigma_acc"]), "sigma_meas": float(fit["sigma_meas"])}
    path.write_text(json.dumps(sigma), encoding="utf-8")
    return sigma


def split_job(split: str, names: Optional[list[str]] = None) -> str:
    """Считает все методы на выборке и записывает строки во временный файл."""
    tracks = [common.full_track(vessel) for vessel in common.LABELED_SETS]
    sigma = common_sigma(split, tracks)
    rows = []
    for method in METHODS:
        if names is None or method.name in names:
            rows += method_rows(method, split, tracks, sigma)
            _OUTPUTS.clear()
            common.save_part(rows, f"filters_{split}")
    return split


def main() -> None:
    """Считает методы для выборок из аргументов и собирает таблицу результатов."""
    splits = sys.argv[1:] or ["val"]
    Parallel(n_jobs=N_JOBS)(delayed(split_job)(split) for split in splits)
    frame = common.collect("filters_", "filters")
    noise = {
        file.stem[6:]: json.loads(file.read_text(encoding="utf-8")) for file in common.PARTS_DIR.glob("noise_*.json")
    }
    (common.RESULTS_DIR / "noise_params.json").write_text(json.dumps(noise, indent=1), encoding="utf-8")
    for split in splits:
        print(f"\nВыборка {split}; общие шумы: {noise[split]}")
        print(common.summary(frame, split).to_string())


if __name__ == "__main__":
    main()
