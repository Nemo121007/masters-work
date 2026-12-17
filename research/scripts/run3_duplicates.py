"""Шаг 1 третьего захода: подряд идущие точки с совпадающими координатами — аудит и правила удаления.

Запуск из корня проекта: ``python research/scripts/run3_duplicates.py [audit|rules]``; без аргумента — обе части.
Результаты —
``research/results/run_3/duplicates_audit.csv`` (доли дублей по наборам и группам точек),
``duplicates_series.csv`` (серии дублей), ``duplicates_far.csv`` («далёкие» аномалии) и
``duplicates_rules.csv`` (финалисты на рядах с удалёнными дублями, выборка ``val``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import baselines, filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    STATUS_ANOMALY,
    STATUS_MOVE,
    STATUS_STAND,
    UNLABELED_SETS,
    Track,
    duplicate_keep_mask,
    load_track,
)
from app.anomaly_research.metrics import anomaly_type_masks  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import dev_track  # noqa: E402  pylint: disable=wrong-import-position

NEAR_STEP_M = 0.2
LENGTH_BINS = (2, 3, 6, 31, 301, 10**9)
LENGTH_LABELS = ("2", "3–5", "6–30", "31–300", ">300")
RULES = ("all", "repeats", "jump")
RULE_NAMES = {"all": "удалить серию целиком", "repeats": "удалить повторы", "jump": "удалить серию после скачка"}
JUMP_SPEED_MPS = 25.0


def repeat_mask(track: Track) -> np.ndarray:
    """Маска повторов: координаты точки точно совпадают с координатами предыдущей точки ряда."""
    return np.r_[False, (np.diff(track.lat_deg) == 0.0) & (np.diff(track.lon_deg) == 0.0)]


def series_table(track: Track) -> pd.DataFrame:
    """Серии подряд идущих точек с точно совпадающими координатами.

    Args:
        track: Ряд судна.

    Returns:
        Таблица серий: первая и последняя точка, длина, длительность (с), расстояние до предыдущей и следующей
        отличающейся точки (м), скорость входа (м/с), доля аномальных точек.
    """
    repeat = repeat_mask(track)
    starts = np.flatnonzero(~repeat[:-1] & repeat[1:])
    ends = np.flatnonzero(repeat & ~np.r_[repeat[1:], False])
    before, after = np.maximum(starts - 1, 0), np.minimum(ends + 1, len(track) - 1)
    jump_in = np.hypot(track.x_m[starts] - track.x_m[before], track.y_m[starts] - track.y_m[before])
    jump_out = np.hypot(track.x_m[after] - track.x_m[ends], track.y_m[after] - track.y_m[ends])
    dt_in = np.maximum(track.time_s[starts] - track.time_s[before], 1.0)
    anomaly = np.concatenate(([0], np.cumsum(track.truth)))
    return pd.DataFrame(
        {
            "set": track.name,
            "first": starts,
            "last": ends,
            "length": ends - starts + 1,
            "duration_s": track.time_s[ends] - track.time_s[starts],
            "jump_in_m": jump_in,
            "jump_out_m": jump_out,
            "speed_in_mps": jump_in / dt_in,
            "anomaly_share": (anomaly[ends + 1] - anomaly[starts]) / (ends - starts + 1),
        }
    )


def audit_rows(track: Track) -> list[dict[str, object]]:
    """Доли дублей по группам точек ряда: статусы и виды аномалий либо решения двойного фильтра."""
    repeat = repeat_mask(track)
    member = repeat | np.r_[repeat[1:], False]
    step = np.r_[np.inf, np.hypot(np.diff(track.x_m), np.diff(track.y_m))]
    near = (step < NEAR_STEP_M) & ~repeat
    groups = {"все точки": np.ones(len(track), dtype=bool)}
    if track.labeled:
        groups["штатный ход"] = track.status == STATUS_MOVE
        groups["стоянка"] = track.status == STATUS_STAND
        groups["аномалия"] = track.status == STATUS_ANOMALY
        types = anomaly_type_masks(track.time_s, track.x_m, track.y_m, track.truth, track.water)
        names = {"short": "короткая серия", "frozen": "застывшая", "displaced": "смещённый эпизод"}
        names.update({"out_water": "вне воды", "in_water": "в воде", "disputed": "спорная"})
        groups.update({f"аномалия: {names[key]}": mask for key, mask in types.items()})
    else:
        rejected, _ = filters.dual_kalman_detector(track, switch_points=30)
        groups["отвергнута двойным фильтром"] = rejected
        groups["принята двойным фильтром"] = ~rejected
    rows = []
    for name, mask in groups.items():
        count = int(np.count_nonzero(mask))
        rows.append(
            {
                "set": track.name,
                "group": name,
                "n_points": count,
                "repeat_share": float(np.mean(repeat[mask])) if count else np.nan,
                "member_share": float(np.mean(member[mask])) if count else np.nan,
                "near_share": float(np.mean(near[mask])) if count else np.nan,
            }
        )
    return rows


def far_rows(track: Track) -> list[dict[str, object]]:
    """«Далёкие» аномалии: точки, отсекаемые коротким интервалом или неподтверждённым кандидатом.

    Для каждой группы — расстояния между соседними точками группы и доля серий, состоящих из одной координаты.
    """
    params = baselines.REFERENCE_KALMAN
    change = baselines.kalman_change_points(track, params["sigma_acc"], params["sigma_meas"], params["tau"])
    short = baselines.short_interval_mask(change, int(params["min_points"]))
    rejected, _ = filters.dual_kalman_detector(track, switch_points=30)
    repeat = repeat_mask(track)
    step = np.r_[np.inf, np.hypot(np.diff(track.x_m), np.diff(track.y_m))]
    rows = []
    for name, mask in (("короткий интервал", short), ("неподтверждённый кандидат", rejected)):
        for label, part in (("аномалия", mask & track.truth), ("не аномалия", mask & ~track.truth)):
            both = part & np.r_[False, part[:-1]]
            distance = step[both]
            starts = np.flatnonzero(part & ~np.r_[False, part[:-1]])
            ends = np.flatnonzero(part & ~np.r_[part[1:], False])
            inside = np.concatenate(([0], np.cumsum(repeat)))
            single = (inside[ends + 1] - inside[starts + 1]) == (ends - starts)
            quantiles = np.quantile(distance, [0.25, 0.5, 0.75, 0.95]) if distance.size else [np.nan] * 4
            rows.append(
                {
                    "set": track.name,
                    "rule": name,
                    "truth": label,
                    "n_points": int(np.count_nonzero(part)),
                    "n_runs": int(starts.size),
                    "repeat_share": float(np.mean(repeat[part])) if part.any() else np.nan,
                    "zero_step_share": float(np.mean(distance == 0.0)) if distance.size else np.nan,
                    "step_q25_m": quantiles[0],
                    "step_median_m": quantiles[1],
                    "step_q75_m": quantiles[2],
                    "step_q95_m": quantiles[3],
                    "single_coordinate_runs_share": float(np.mean(single)) if starts.size else np.nan,
                    "single_coordinate_points_share": (
                        float(np.sum((ends - starts + 1)[single]) / np.count_nonzero(part)) if part.any() else np.nan
                    ),
                }
            )
    return rows


def audit_job(name: str) -> tuple[list[dict[str, object]], pd.DataFrame, list[dict[str, object]]]:
    """Аудит одного набора: размеченные — часть разработки, неразмеченные — весь ряд."""
    track = dev_track(name) if name in LABELED_SETS else load_track(name)
    return audit_rows(track), series_table(track), far_rows(track) if track.labeled else []


def rule_job(vessel: str, rule: str) -> list[dict[str, object]]:
    """Финалисты на ряду с удалёнными дублями: метрики по оставшимся точкам и с удалёнными как аномалиями."""
    track = dev_track(vessel)
    keep = duplicate_keep_mask(track, rule, JUMP_SPEED_MPS)
    reduced = track.subset(keep)
    train = common.train_mask(reduced)
    runs = (
        (common.DUAL_ZERO, "zero", common.dual_zero(reduced)),
        (common.DUAL_WATER, "zero", common.dual_zero(reduced, "candidate")),
        (common.DUAL_GRID_OWN, "own", common.dual_grid_own(reduced, train)),
        (common.BOUNDED, "own", common.bounded_own(reduced, train)),
        (common.BOOSTING, "own", common.boosting_own(reduced, train)),
    )
    rows = []
    removed_share = f"удалено {1.0 - keep.mean():.3f}"
    for method, regime, (predicted, decided, note) in runs:
        full = common.expand(predicted, keep, True)
        # Повтор распознаётся в момент прихода; первая точка серии — с приходом следующей точки ряда, но не
        # позже допустимой задержки (после неё точка остаётся в ряду — таких точек единицы).
        moments = common.expand(decided, keep, 0.0)
        following = np.minimum(np.r_[track.time_s[1:], track.time_s[-1]], track.time_s + common.DECISION_LAG_S)
        moments[~keep] = np.where(repeat_mask(track), track.time_s, following)[~keep]
        text = f"{removed_share}; {note}"
        name = RULE_NAMES[rule]
        rows.append(common.val_row(method, regime, f"{name}, оставшиеся точки", track, full, moments, keep, text))
        rows.append(common.val_row(method, regime, f"{name}, удалённые — аномалия", track, full, moments, None, text))
    return rows


def audit_main() -> None:
    """Аудит дублей по всем наборам: доли по группам точек, серии, «далёкие» аномалии."""
    outputs = Parallel(n_jobs=5)(delayed(audit_job)(name) for name in LABELED_SETS + UNLABELED_SETS)
    audit = pd.DataFrame([row for part, _, _ in outputs for row in part])
    series = pd.concat([table for _, table, _ in outputs], ignore_index=True)
    far = pd.DataFrame([row for _, _, part in outputs for row in part])
    print("Аудит:", common.save_table(audit.to_dict("records"), "duplicates_audit"))
    print(audit.round(3).to_string(index=False))
    series["length_bin"] = pd.cut(series["length"], LENGTH_BINS, right=False, labels=LENGTH_LABELS)
    series["kind"] = np.where(series["anomaly_share"] > 0.5, "аномалия", "не аномалия")
    grouped = series.groupby(["set", "kind", "length_bin"], observed=True)
    counts = grouped.agg(
        n_series=("length", "size"),
        n_points=("length", "sum"),
        duration_median_s=("duration_s", "median"),
        jump_in_median_m=("jump_in_m", "median"),
        jump_in_q90_m=("jump_in_m", lambda values: float(np.quantile(values, 0.9))),
        speed_in_median_mps=("speed_in_mps", "median"),
        fast_entry_share=("speed_in_mps", lambda values: float(np.mean(values > JUMP_SPEED_MPS))),
    ).reset_index()
    print("Серии:", common.save_table(counts.to_dict("records"), "duplicates_series"))
    print(counts.round(3).to_string(index=False))
    print("Далёкие аномалии:", common.save_table(far.to_dict("records"), "duplicates_far"))
    print(far.round(3).to_string(index=False))


def rules_main() -> None:
    """Финалисты на рядах с удалёнными дублями; не больше трёх процессов — ограничение памяти машины."""
    jobs = [delayed(rule_job)(vessel, rule) for vessel in LABELED_SETS for rule in RULES]
    rows = [row for part in Parallel(n_jobs=3)(jobs) for row in part]
    base = pd.read_csv(common.RESULTS_DIR / "base.csv", dtype={"vessel": str}).to_dict("records")
    print("Правила:", common.save_table(rows, "duplicates_rules"))
    print(common.summary(base + rows, ("mcc", "recall_frozen", "fp_stand_share")).to_string())


if __name__ == "__main__":
    if "rules" not in sys.argv[1:]:
        audit_main()
    if "audit" not in sys.argv[1:]:
        rules_main()
