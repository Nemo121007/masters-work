"""Четвёртый заход: карты самых длинных ошибок двух лучших вариантов при единых настройках.

Запуск из корня проекта: ``python research/scripts/run4_maps.py``. Варианты: градиентный бустинг со спутниками и
водой (режим ``common``, модель обучена на частях разработки трёх судов) и фильтр Калмана с повторным захватом со
спутниками и водой (режим ``fixed``). Ошибки — на отложенной части. Результат — ``research/figures_4/err_*.png`` и
``README.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_maps  # noqa: E402  pylint: disable=wrong-import-position
import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position
import run4_filters as methods  # noqa: E402  pylint: disable=wrong-import-position
import run4_ml as learned  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    STATUS_MOVE,
    STATUS_STAND,
)
from app.anomaly_research.features import (  # noqa: E402  pylint: disable=wrong-import-position
    automaton_features,
    build_features,
)
from app.anomaly_research.metrics import anomaly_episodes  # noqa: E402  pylint: disable=wrong-import-position

SPLIT = "holdout"
DAY_S, HOUR_S = 86_400.0, 3600.0
KINDS = (
    ("fn", "пропуск аномалии", "пропущенный участок (размечен аномалией)"),
    ("fp_stand", "срабатывание на стоянке", "срабатывание (размечено стоянкой)"),
    ("fp_move", "срабатывание на штатном ходу", "срабатывание (размечено штатным ходом)"),
)


def boosting_masks(tracks: list) -> list[np.ndarray]:
    """Маски единой модели бустинга со спутниками и водой, обученной на частях разработки трёх судов."""
    tables = [
        pd.concat([build_features(track, lookahead=True, sensors=True), automaton_features(track)], axis=1)
        for track in tracks
    ]
    rng = np.random.default_rng(common.SEED)
    picks = [
        learned.sample_rows(common.split_masks(track, SPLIT)[0], learned.MAX_TRAIN_POINTS, rng) for track in tracks
    ]
    parts = [table.iloc[rows] for table, rows in zip(tables, picks)]
    labels = [track.truth[rows] for track, rows in zip(tracks, picks)]
    weights = np.concatenate([np.full(len(rows), 1.0 / len(rows)) for rows in picks])
    model = HistGradientBoostingClassifier(max_iter=200, random_state=common.SEED)
    model.fit(pd.concat(parts), np.concatenate(labels), sample_weight=weights * sum(len(rows) for rows in picks))
    grid = learned.THRESHOLD_GRID
    curves = [common.mcc_curve(model.predict_proba(part)[:, 1], truth, grid) for part, truth in zip(parts, labels)]
    tau = float(grid[int(np.argmax(np.sum(curves, axis=0)))])
    return [model.predict_proba(table)[:, 1] > tau for table in tables]


def main() -> None:
    """Рисует карты ошибок и записывает перечень."""
    make_maps.CONTEXT_S = 1800.0
    common.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tracks = [common.full_track(vessel) for vessel in common.LABELED_SETS]
    dual_params = methods.MANUAL_SIGMA | methods.DUAL_FIXED | {"water_mode": "candidate"}
    variants = (
        ("boost", "бустинг, единая модель, спутники и вода", boosting_masks(tracks)),
        (
            "dual",
            "фильтр с повторным захватом, заданные значения, спутники и вода",
            [methods.run_dual(track, dual_params, True)[1] for track in tracks],
        ),
    )
    lines = [
        "# Карты ошибок четвёртого захода",
        "",
        "Самые длинные ошибки двух лучших вариантов при единых настройках на отложенной части ($t\\ge0.7T$).",
        "Чёрным — участок ошибки, до и после — по 30 минут ряда. Вопрос к картам: пропуск — действительно аномалия?",
        "срабатывание — действительно штатная точка?",
        "",
        "| Файл | Вариант | Судно | Вид ошибки | Начало, сут | Длительность, ч | Точек |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for code, name, masks in variants:
        for track, predicted in zip(tracks, masks):
            evaluated = common.split_masks(track, SPLIT)[1]
            errors = {
                "fn": track.truth & ~predicted & evaluated,
                "fp_stand": (track.status == STATUS_STAND) & predicted & evaluated,
                "fp_move": (track.status == STATUS_MOVE) & predicted & evaluated,
            }
            for kind, label, legend in KINDS:
                starts, ends = anomaly_episodes(errors[kind])
                if not starts.size:
                    continue
                longest = int(np.argmax(ends - starts))
                first, last = int(starts[longest]), int(ends[longest])
                day = track.time_s[first] / DAY_S
                hours = (track.time_s[last] - track.time_s[first]) / HOUR_S
                file = f"err_{code}_{track.name}_{kind}.png"
                title = f"Судно {track.name}, {name}: {label}, {day:.2f} сут, {hours:.1f} ч, {last - first + 1} точек"
                make_maps.plot_segment(track, first, last, common.FIGURES_DIR / file, title, legend)
                lines.append(
                    f"| `{file}` | {name} | {track.name} | {label} | {day:.2f} | {hours:.1f} | {last - first + 1} |"
                )
    (common.FIGURES_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
