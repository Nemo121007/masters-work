"""Глубокое обучение на частях разработки: модели разметки ряда, прогноз шага без разметки, предобучение.

Запуск из корня проекта: ``python research/scripts/run_deep.py``. Результат — ``research/results/run_1/deep.csv``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import deep  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import (
    LABELED_SETS,
    UNLABELED_SETS,
    load_track,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    PROJECT_ROOT,
    dev_track,
    other_sets,
    result_rows,
    sample_mask,
    save_results,
    score_rows,
    select_score_threshold,
    summary_table,
)

FAMILY = "глубокое обучение"
UNLABELED_ROWS = 400_000
MODEL_DIR = PROJECT_ROOT / "research" / "cache" / "models"
ARCH_NAMES = {"gru": "GRU", "tcn": "TCN", "transformer": "Трансформер"}


def forecaster_path(sensors: bool) -> Path:
    """Файл весов модели прогноза шага, обученной на неразмеченных наборах."""
    return MODEL_DIR / f"forecaster_gru_{'sensors' if sensors else 'plain'}.pt"


def train_forecaster_job(sensors: bool) -> None:
    """Обучает модель прогноза шага на первых 400 тыс. точках каждого неразмеченного набора и сохраняет веса."""
    torch.set_num_threads(1)
    # Первые 400 тыс. точек с координатами: у части наборов начало файла — записи без координат.
    series = []
    for name in UNLABELED_SETS:
        track = load_track(name)
        series.append(deep.make_inputs(track.subset(slice(0, UNLABELED_ROWS)), sensors))
        del track
    model = deep.train_forecaster(series)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), forecaster_path(sensors))


def load_forecaster(sensors: bool) -> deep.SequenceModel:
    """Читает сохранённую модель прогноза шага."""
    model = deep.SequenceModel(deep.N_KINEMATIC_INPUTS + (2 if sensors else 0), 4, "gru")
    model.load_state_dict(torch.load(forecaster_path(sensors)))
    return model.eval()


def tagger_job(
    architecture: str, sensors: bool, regime: str, vessel: str, stands: str, pretrain: bool
) -> list[dict[str, object]]:
    """Обучает модель разметки в режиме настройки и считает метрики на судне.

    Args:
        architecture: Архитектура модели.
        sensors: Использовать число спутников и признак воды.
        regime: ``lovo`` или ``own``.
        vessel: Проверяемое судно.
        stands: Режим стоянок.
        pretrain: Начать с весов модели прогноза шага, обученной на неразмеченных наборах.

    Returns:
        Строки таблицы результатов: решения без задержки и с задержкой.
    """
    torch.set_num_threads(1)
    track = dev_track(vessel, stands)
    if regime == "lovo":
        sources = [(dev_track(other, stands), None) for other in other_sets(vessel)]
    else:
        sources = [(track, sample_mask(track, "train"))]
    parts = []
    for source, mask in sources:
        inputs, truth = deep.make_inputs(source, sensors), source.truth
        parts.append((inputs, truth) if mask is None else (inputs[mask], truth[mask]))
    if not all(truth.any() for _, truth in parts):
        return []
    started = time.perf_counter()
    model = deep.train_tagger(parts, architecture, pretrained=load_forecaster(sensors) if pretrain else None)
    seconds = time.perf_counter() - started
    train_outputs = []
    for source, mask in sources:
        output = deep.tagger_scores(model, source, deep.make_inputs(source, sensors))
        rows = slice(None) if mask is None else mask
        train_outputs.append((output, source.truth[rows], rows))
    output = deep.tagger_scores(model, track, deep.make_inputs(track, sensors))
    label = ARCH_NAMES[architecture] + (" с предобучением" if pretrain else "")
    label += ", спутники и вода" if sensors else ", без спутников и воды"
    rows = []
    for key, suffix in (("now", "без задержки"), ("late", "задержка 20 точек")):
        tau = select_score_threshold([(out[key][mask], truth) for out, truth, mask in train_outputs], 100)
        decided = output["decided"] if key == "late" else None
        rows += result_rows(
            f"{label}, {suffix}",
            FAMILY,
            regime,
            stands,
            track,
            output[key] > tau,
            None,
            decided,
            f"порог {tau:.3f}; обучение {seconds:.0f} с",
        )
    return rows


def forecaster_score_job(sensors: bool, vessel: str, stands: str):
    """Ошибка прогноза шага на части разработки судна."""
    torch.set_num_threads(1)
    track = dev_track(vessel, stands)
    return sensors, vessel, stands, deep.forecaster_scores(load_forecaster(sensors), deep.make_inputs(track, sensors))


def main() -> None:
    """Обучает модели, считает метрики и печатает сводку."""
    Parallel(n_jobs=2)(delayed(train_forecaster_job)(sensors) for sensors in (False, True))
    rows = []
    outputs = Parallel(n_jobs=5)(
        delayed(forecaster_score_job)(sensors, vessel, stands)
        for sensors in (False, True)
        for stands in ("keep", "drop")
        for vessel in LABELED_SETS
    )
    for sensors in (False, True):
        for stands in ("keep", "drop"):
            scores = {vessel: values for flag, vessel, mode, values in outputs if flag == sensors and mode == stands}
            name = "Прогноз шага (GRU, без разметки)" + (", спутники и вода" if sensors else ", без спутников и воды")
            rows += score_rows(name, FAMILY, stands, scores)
    jobs = [
        (architecture, sensors, regime, vessel, stands, pretrain)
        for stands in ("keep", "drop")
        for architecture, pretrain in (("gru", False), ("tcn", False), ("transformer", False), ("gru", True))
        for sensors in (False, True)
        for regime in ("lovo", "own")
        for vessel in LABELED_SETS
        if stands == "keep" or (architecture == "gru" and not pretrain)
    ]
    for part in Parallel(n_jobs=5)(delayed(tagger_job)(*job) for job in jobs):
        rows += part
    print("Результаты:", save_results(rows, "deep"))
    for stands in ("keep", "drop"):
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())


if __name__ == "__main__":
    main()
