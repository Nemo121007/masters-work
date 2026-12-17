"""Шаг 4 третьего захода: общие для судов параметры шума фильтра Калмана (σ_acc, σ_meas).

Запуск из корня проекта: ``python research/scripts/run3_noise.py [fit|eval|tau]`` (без аргумента — все части).

Часть ``fit`` — диагностика разброса оценок по судам и устойчивые оценки: ``research/results/run_3/noise_fits.csv``
(оценки по судам в разных постановках), ``noise_speed.csv`` (скачки внутри размеченного штатного хода),
``noise_outliers.csv`` (эпизоды выбросов невязки в штатном ходу — возможные ошибки разметки) и
``noise_params.json`` (параметры режимов own, lovo, common). Оценки — только по размеченным судам: обучающая
выборка судна (own), обучающие выборки трёх судов (common), части разработки двух других судов (lovo).

Часть ``eval`` — финалисты с этими параметрами на выборке ``val``: ``research/results/run_3/noise.csv``. Часть ``tau`` —
общие шумы с подбором порога оценки аномальности: ``noise_tau.csv`` и ``noise_tau_grid.csv``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    STATUS_MOVE,
    Track,
    load_track,
)
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    dev_track,
    other_sets,
    sample_mask,
)

PARAMS_PATH = common.RESULTS_DIR / "noise_params.json"
N_BLOCKS = 5
WIDE_GATE = 30.0
SPEED_MARKS_MPS = (15.0, 25.0, 50.0)
EPISODE_GAP_S = 60.0
X_SCALES = (0.5, 0.7)
TAU = baselines.KALMAN_CHI999
TAU_GRID = (13.8, 30.0, 60.0, 120.0, 250.0, 500.0, 1000.0)


def train_track(vessel: str, x_scale: float = 1.0) -> Track:
    """Обучающая выборка судна (время меньше 0.4 наибольшего времени набора)."""
    track = dev_track(vessel) if x_scale == 1.0 else load_track(vessel, part="dev", x_scale=x_scale)
    return track.subset(sample_mask(track, "train"))


def status_segments(track: Track, status: int) -> list[np.ndarray]:
    """Отрезки подряд идущих точек одного статуса между разрывами по времени больше 180 с."""
    return [part for part in baselines.move_segments(track) for part in _split_by(track, part, status)]


def _split_by(track: Track, segment: np.ndarray, status: int) -> list[np.ndarray]:
    """Части отрезка, все точки которых имеют статус ``status``."""
    same = track.status[segment] == status
    cuts = np.flatnonzero(np.diff(same.astype(np.int8)) != 0) + 1
    return [part for part in np.split(segment, cuts) if same[np.searchsorted(segment, part[0])]]


def fit_row(vessel: str, setup: str, track: Track, **options: object) -> dict[str, object]:
    """Строка таблицы оценок: устойчивая оценка на ряду в постановке ``setup``."""
    result = baselines.fit_kalman_robust([track], **options)
    points = int(result["n_points"][0])
    outliers = int(np.count_nonzero(result["outliers"][0]))
    return {
        "vessel": vessel,
        "setup": setup,
        "sigma_acc": result["sigma_acc"],
        "sigma_meas": result["sigma_meas"],
        "plain_sigma_acc": result["plain"][0],
        "plain_sigma_meas": result["plain"][1],
        "n_points": points,
        "outlier_share": outliers / max(points + outliers, 1),
    }


def speed_row(vessel: str, track: Track) -> dict[str, object]:
    """Скорости между соседними точками внутри размеченного штатного хода (без стоянок)."""
    speeds = []
    for part in status_segments(track, STATUS_MOVE):
        if len(part) > 1:
            speeds.append(np.hypot(np.diff(track.x_m[part]), np.diff(track.y_m[part])) / np.diff(track.time_s[part]))
    speed = np.concatenate(speeds)
    row = {"vessel": vessel, "n_steps": int(speed.size), "dt_median_s": float(np.median(np.diff(track.time_s)))}
    row["missing_before_share"] = float(np.mean(track.missing_before > 0))
    row.update({f"speed_q{q}": float(np.quantile(speed, q / 1000)) for q in (500, 990, 999)})
    row["speed_max"] = float(speed.max())
    row.update({f"n_over_{int(mark)}": int(np.sum(speed > mark)) for mark in SPEED_MARKS_MPS})
    return row


def outlier_episodes(vessel: str, track: Track, outliers: np.ndarray) -> list[dict[str, object]]:
    """Эпизоды выбросов невязки среди точек штатного хода: соседние выбросы не дальше 60 с друг от друга."""
    index = np.flatnonzero(outliers & (track.status == STATUS_MOVE))
    if index.size == 0:
        return []
    groups = np.split(index, np.flatnonzero(np.diff(track.time_s[index]) > EPISODE_GAP_S) + 1)
    rows = []
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        before = max(first - 1, 0)
        jump = float(np.hypot(track.x_m[first] - track.x_m[before], track.y_m[first] - track.y_m[before]))
        rows.append(
            {
                "vessel": vessel,
                "time_start_s": float(track.time_s[first]),
                "time_end_s": float(track.time_s[last]),
                "n_outliers": int(group.size),
                "n_points_span": last - first + 1,
                "jump_in_m": jump,
                "speed_in_mps": jump / max(float(track.time_s[first] - track.time_s[before]), 1.0),
            }
        )
    return rows


def axis_row(vessel: str, track: Track, fit: dict[str, object]) -> dict[str, object]:
    """Разброс нормированных невязок по осям при устойчивых параметрах (диагностика масштаба осей)."""
    prepared = baselines.prepare_segments(track)
    skip = fit["outliers"][0]
    _, _, innovation, variance = baselines.segment_innovations(
        prepared, fit["sigma_acc"], fit["sigma_meas"], skip, len(track)
    )
    used = np.isfinite(variance) & ~skip
    z = innovation[used] / np.sqrt(variance[used])[:, None]
    lag = np.sum(z[1:] * z[:-1]) / np.sum(z**2)
    return {
        "vessel": vessel,
        "z_std_x": float(z[:, 0].std()),
        "z_std_y": float(z[:, 1].std()),
        "nis_mean": float(np.mean(np.sum(z**2, axis=1))),
        "acf_lag1": float(lag),
    }


def diagnose(vessel: str) -> dict[str, list]:
    """Диагностика одного судна: оценки в разных постановках, скорости, выбросы, оси."""
    track = train_track(vessel)
    robust = baselines.fit_kalman_robust([track])
    points = int(robust["n_points"][0])
    outliers = int(np.count_nonzero(robust["outliers"][0]))
    first = baselines.fit_kalman([track])
    fits = [
        {"vessel": vessel, "setup": "прежняя оценка (первые 60 тыс. точек, без отброса)", "sigma_acc": first[0]}
        | {"sigma_meas": first[1]},
        {"vessel": vessel, "setup": "все точки, без отброса", "sigma_acc": robust["plain"][0]}
        | {"sigma_meas": robust["plain"][1], "n_points": points + outliers},
        {"vessel": vessel, "setup": "устойчивая (порог 13.8)", "sigma_acc": robust["sigma_acc"]}
        | {"sigma_meas": robust["sigma_meas"], "n_points": points, "outlier_share": outliers / (points + outliers)},
        fit_row(vessel, f"устойчивая (порог {WIDE_GATE:g})", track, gate=WIDE_GATE),
        fit_row(vessel, "устойчивая, только штатный ход", track, segments=[status_segments(track, STATUS_MOVE)]),
    ]
    for scale in X_SCALES:
        fits.append(fit_row(vessel, f"устойчивая, ось x × {scale:g}", train_track(vessel, scale)))
    edges = np.linspace(track.time_s[0], track.time_s[-1], N_BLOCKS + 1)
    for block in range(N_BLOCKS):
        part = track.subset((track.time_s >= edges[block]) & (track.time_s <= edges[block + 1]))
        if len(baselines.prepare_segments(part)) and (part.status == STATUS_MOVE).sum() > 1000:
            fits.append(fit_row(vessel, f"устойчивая, блок {block + 1} из {N_BLOCKS}", part))
    return {
        "fits": fits,
        "speed": [speed_row(vessel, track)],
        "episodes": outlier_episodes(vessel, track, robust["outliers"][0]),
        "axes": [axis_row(vessel, track, robust)],
        "own": [{"vessel": vessel, "sigma_acc": robust["sigma_acc"], "sigma_meas": robust["sigma_meas"]}],
    }


def pooled_fit(name: str, vessels: tuple[str, ...], whole_dev: bool) -> tuple[str, dict[str, float]]:
    """Совместная устойчивая оценка по нескольким судам (равный вес судов)."""
    tracks = [dev_track(vessel) if whole_dev else train_track(vessel) for vessel in vessels]
    result = baselines.fit_kalman_robust(tracks)
    return name, {"sigma_acc": result["sigma_acc"], "sigma_meas": result["sigma_meas"]}


def fit_main() -> None:
    """Диагностика и оценки параметров режимов; запись таблиц и ``noise_params.json``."""
    jobs = [delayed(diagnose)(vessel) for vessel in LABELED_SETS]
    jobs.append(delayed(pooled_fit)("common", LABELED_SETS, False))
    jobs += [delayed(pooled_fit)(f"lovo|{vessel}", other_sets(vessel), True) for vessel in LABELED_SETS]
    outputs = Parallel(n_jobs=3)(jobs)
    diagnostics, pooled = outputs[: len(LABELED_SETS)], dict(outputs[len(LABELED_SETS) :])
    tables = {key: [row for part in diagnostics for row in part[key]] for key in diagnostics[0]}
    params = {f"own|{row['vessel']}": {k: row[k] for k in ("sigma_acc", "sigma_meas")} for row in tables["own"]}
    params.update(pooled)
    PARAMS_PATH.write_text(json.dumps(params, indent=1), encoding="utf-8")
    fits = pd.DataFrame(tables["fits"])
    episodes = pd.DataFrame(tables["episodes"])
    common.save_table(tables["fits"], "noise_fits")
    common.save_table(tables["speed"], "noise_speed")
    common.save_table(tables["axes"], "noise_axes")
    common.save_table(tables["episodes"], "noise_outliers")
    print(fits.round(4).to_string(index=False))
    print(pd.DataFrame(tables["speed"]).round(2).to_string(index=False))
    print(pd.DataFrame(tables["axes"]).round(3).to_string(index=False))
    print(json.dumps(params, indent=1))
    if len(episodes):
        summary = episodes.groupby("vessel").agg(
            n_episodes=("n_outliers", "size"),
            n_outliers=("n_outliers", "sum"),
            n_fast=("speed_in_mps", lambda values: int(np.sum(values > 25.0))),
        )
        print(summary.to_string())


def bounded_with(track: Track, train: np.ndarray, sigma: dict[str, float]) -> tuple[np.ndarray, np.ndarray, str]:
    """Фильтр Калмана с интервалами: заданные шумы, порог χ² 0.999, длина интервала — по обучающей выборке."""
    change = baselines.kalman_change_points(track, sigma["sigma_acc"], sigma["sigma_meas"], TAU)
    points = max(
        common.BOUNDED_DELAY_GRID,
        key=lambda d: common.mcc_of(
            baselines.bounded_interval_mask(track.time_s, change, d)[0][train], track.truth[train]
        ),
    )
    predicted, decided = baselines.bounded_interval_mask(track.time_s, change, points)
    return predicted, decided, f"D = {points}; {sigma}"


def eval_job(vessel: str, params: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    """Финалисты с параметрами шума режимов own, lovo, common на части разработки судна."""
    track = dev_track(vessel)
    train = common.train_mask(track)
    sigmas = {
        "шумы own (устойчивые)": params[f"own|{vessel}"],
        "шумы lovo (устойчивые)": params[f"lovo|{vessel}"],
        "шумы common (устойчивые)": params["common"],
    }
    rows = []
    for label, sigma in sigmas.items():
        runs = (
            (common.DUAL_ZERO, "zero", common.dual_zero(track, **sigma)),
            (common.DUAL_WATER, "zero", common.dual_zero(track, "candidate", **sigma)),
            (common.DUAL_GRID_OWN, "own", common.dual_grid_own(track, train, **sigma)),
            (common.BOUNDED, "own", bounded_with(track, train, sigma)),
        )
        rows += [common.val_row(m, r, label, track, p, d, None, note) for m, r, (p, d, note) in runs]
    return rows


def eval_main() -> None:
    """Считает финалистов с параметрами режимов и печатает сводку рядом с базой."""
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    rows = [
        row for part in Parallel(n_jobs=3)(delayed(eval_job)(vessel, params) for vessel in LABELED_SETS) for row in part
    ]
    print("Результаты:", common.save_table(rows, "noise"))
    base = pd.read_csv(common.RESULTS_DIR / "base.csv", dtype={"vessel": str}).to_dict("records")
    print(common.summary(base + rows, ("mcc", "recall", "fp_share", "fp_stand_share")).to_string())


def tau_job(vessel: str, tau: float, sigma: dict[str, float]) -> dict[str, object]:
    """Маски методов с общими шумами и порогом ``tau`` на части разработки судна."""
    track = dev_track(vessel)
    change = baselines.kalman_change_points(track, sigma["sigma_acc"], sigma["sigma_meas"], tau)
    bounded = {d: baselines.bounded_interval_mask(track.time_s, change, d) for d in common.BOUNDED_DELAY_GRID}
    return {
        "vessel": vessel,
        "tau": tau,
        common.DUAL_ZERO: common.dual_zero(track, tau=tau, **sigma)[:2],
        common.DUAL_WATER: common.dual_zero(track, "candidate", tau=tau, **sigma)[:2],
        common.BOUNDED: bounded,
    }


def tau_main() -> None:
    """Общие шумы с подбором порога: порог общий для судов (по трём обучающим выборкам) и свой для судна."""
    sigma = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))["common"]
    jobs = [delayed(tau_job)(vessel, tau, sigma) for vessel in LABELED_SETS for tau in TAU_GRID]
    outputs = {(out["vessel"], out["tau"]): out for out in Parallel(n_jobs=3)(jobs)}
    tracks = {vessel: dev_track(vessel) for vessel in LABELED_SETS}
    trains = {vessel: common.train_mask(track) for vessel, track in tracks.items()}

    def train_mcc(vessel: str, mask: np.ndarray) -> float:
        return common.mcc_of(mask[trains[vessel]], tracks[vessel].truth[trains[vessel]])

    rows, curve = [], []
    for method in (common.DUAL_ZERO, common.DUAL_WATER, common.BOUNDED):
        if method == common.BOUNDED:
            keys = [(tau, d) for tau in TAU_GRID for d in common.BOUNDED_DELAY_GRID]
            pick = {(v, key): outputs[v, key[0]][method][key[1]] for v in LABELED_SETS for key in keys}
        else:
            keys = [(tau,) for tau in TAU_GRID]
            pick = {(v, key): outputs[v, key[0]][method] for v in LABELED_SETS for key in keys}
        value = {(v, key): train_mcc(v, pick[v, key][0]) for v in LABELED_SETS for key in keys}
        shared = max(keys, key=lambda key, table=value: sum(table[v, key] for v in LABELED_SETS))
        for vessel in LABELED_SETS:
            own = max(keys, key=lambda key, v=vessel, table=value: table[v, key])
            for label, key, regime in (
                ("общие шумы и общий порог", shared, "common"),
                ("общие шумы, свой порог", own, "own"),
            ):
                predicted, decided = pick[vessel, key]
                note = f"{sigma}; порог и длина {key}"
                rows.append(common.val_row(method, regime, label, tracks[vessel], predicted, decided, None, note))
            for key in keys:
                metrics = common.val_row(method, "zero", "сетка", tracks[vessel], *pick[vessel, key])
                curve.append(
                    {"method": method, "vessel": vessel, "tau": key[0], "points": key[-1] if len(key) > 1 else 0}
                    | {"train_mcc": value[vessel, key], "val_mcc": metrics["mcc"], "lag_ok": metrics["lag_ok"]}
                )
    common.save_table(curve, "noise_tau_grid")
    print("Результаты:", common.save_table(rows, "noise_tau"))
    base = pd.read_csv(common.RESULTS_DIR / "base.csv", dtype={"vessel": str}).to_dict("records")
    print(common.summary(base + rows, ("mcc", "fp_share")).to_string())
    print(pd.DataFrame(rows)[["method", "variant", "vessel", "note"]].to_string(index=False))
    frame = pd.DataFrame(curve)
    dual = frame[frame["method"] != common.BOUNDED]
    print(
        dual.pivot_table(index=["method", "tau"], columns="vessel", values="val_mcc", sort=False).round(3).to_string()
    )


if __name__ == "__main__":
    if not set(sys.argv[1:]) & {"eval", "tau"}:
        fit_main()
    if not set(sys.argv[1:]) & {"fit", "tau"}:
        eval_main()
    if not set(sys.argv[1:]) & {"fit", "eval"}:
        tau_main()
