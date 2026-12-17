"""Четвёртый заход: нейросети разметки ряда, одна модель на три судна (режим ``common``).

Запуск из корня проекта: ``python research/scripts/run4_deep.py val`` (или ``holdout``; несколько выборок через
пробел; имя архитектуры в аргументах ограничивает расчёт ею: ``block2 block3 gru``). Модель обучается на объединении обучающих частей трёх судов (отрезки судов берутся поровну), порог общий.
Вариант решения (без задержки или с задержкой 20 точек) выбирается по среднему MCC на обучающих частях.
Результат — ``research/results/run_4/deep.csv``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research import deep  # noqa: E402  pylint: disable=wrong-import-position

FAMILY = "глубокое обучение"
ARCHITECTURES = {"transformer": "Трансформер", "gru": "Рекуррентная сеть GRU"}
SEEDS = (0, 1, 2)
N_JOBS = 3


def deep_job(split: str, architecture: str, sensors: bool, seed: int) -> str:
    """Обучает одну модель на трёх судах и записывает метрики по судам во временный файл.

    Args:
        split: Выборка.
        architecture: Архитектура модели.
        sensors: Использовать число спутников и признак воды.
        seed: Начальное значение генераторов.

    Returns:
        Имя временного файла.
    """
    name = f"deep_{split}_{architecture}_{int(sensors)}_{seed}"
    if (common.PARTS_DIR / f"{name}.csv").is_file():
        return name
    torch.set_num_threads(1)
    tracks = [common.full_track(vessel) for vessel in common.LABELED_SETS]
    inputs = [deep.make_inputs(track, sensors) for track in tracks]
    trains = [common.split_masks(track, split)[0] for track in tracks]
    started = time.perf_counter()
    model = deep.train_tagger(
        [(values[mask], track.truth[mask]) for track, values, mask in zip(tracks, inputs, trains)],
        architecture,
        seed=seed,
    )
    seconds = time.perf_counter() - started
    outputs = [deep.tagger_scores(model, track, values) for track, values in zip(tracks, inputs)]
    choices = {}
    for key in ("now", "late"):
        parts = [(output[key][mask], track.truth[mask], None) for track, output, mask in zip(tracks, outputs, trains)]
        choices[key] = common.select_threshold(parts, 100)
    key = max(choices, key=lambda variant: choices[variant][1])
    tau = choices[key][0]
    label = "без задержки" if key == "now" else "задержка 20 точек"
    rows = [
        common.result_row(
            ARCHITECTURES[architecture],
            FAMILY,
            common.SENSORS if sensors else common.COORDS,
            "common",
            split,
            track,
            output[key] > tau,
            None,
            output["decided"] if key == "late" else None,
            f"{label}; порог {tau:.3f}; обучение {seconds:.0f} с",
            seed,
        )
        for track, output in zip(tracks, outputs)
    ]
    common.save_part(rows, name)
    return name


def main() -> None:
    """Обучает модели для выборок из аргументов и собирает таблицу результатов."""
    arguments = sys.argv[1:] or ["val"]
    splits = [name for name in arguments if name in common.SPLITS]
    chosen = [name for name in arguments if name in ARCHITECTURES] or list(ARCHITECTURES)
    jobs = [
        delayed(deep_job)(split, architecture, sensors, seed)
        for split in splits
        for seed in SEEDS
        for architecture in chosen
        for sensors in (True, False)
    ]
    Parallel(n_jobs=N_JOBS)(jobs)
    frame = common.collect("deep_", "deep")
    for split in sorted(frame["sample"].unique()):
        print(f"\nВыборка {split}")
        print(common.summary(frame, split).to_string())


if __name__ == "__main__":
    main()
