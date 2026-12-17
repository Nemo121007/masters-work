"""Базовые линии проекта на частях разработки: фильтры ИС и фильтры Калмана в трёх режимах настройки.

Запуск из корня проекта: ``python research/scripts/run_baselines.py``. Результат — ``research/results/run_1/baselines.csv``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research import baselines  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import (  # noqa: E402  pylint: disable=wrong-import-position
    RESULTS_DIR,
    dev_track,
    other_sets,
    result_rows,
    sample_mask,
    save_results,
    summary_table,
)

FAMILY = "базовые линии"
IS_MODELS = ("Фильтры спутников и воды", "Медианный фильтр", "Эвристический фильтр")


def fit_job(regime: str, vessel: str, stands: str) -> tuple[str, str, str, dict[str, float]]:
    """Подбор параметров фильтров Калмана для судна в режиме настройки.

    Args:
        regime: ``lovo`` — на частях разработки двух других судов, ``own`` — на обучающей части судна.
        vessel: Имя набора, на котором модель будет проверяться.
        stands: Режим стоянок.

    Returns:
        Режим, судно, режим стоянок и параметры.
    """
    if regime == "lovo":
        tracks = [dev_track(other, stands) for other in other_sets(vessel)]
    else:
        track = dev_track(vessel, stands)
        tracks = [track.subset(sample_mask(track, "train"))]
    started = time.perf_counter()
    params = baselines.fit_kalman_baseline(tracks)
    params["fit_seconds"] = round(time.perf_counter() - started, 1)
    return regime, vessel, stands, params


def evaluate_job(vessel: str, stands: str, fitted: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    """Метрики всех базовых линий на части разработки судна.

    Args:
        vessel: Имя набора.
        stands: Режим стоянок.
        fitted: Параметры фильтров Калмана по режимам настройки.

    Returns:
        Строки таблицы результатов.
    """
    track = dev_track(vessel, stands)
    rows = []
    for regime, params in fitted.items():
        note = json.dumps({key: round(value, 3) for key, value in params.items()}, ensure_ascii=False)
        for model, (predicted, scored, decided) in baselines.baseline_masks(track, params).items():
            if model in IS_MODELS and regime != "zero":
                continue
            rows += result_rows(
                model, FAMILY, regime, stands, track, predicted, scored, decided, "" if model in IS_MODELS else note
            )
    return rows


def main() -> None:
    """Подбирает параметры, считает метрики и печатает сводку."""
    jobs = [
        (regime, vessel, stands) for stands in ("keep", "drop") for regime in ("lovo", "own") for vessel in LABELED_SETS
    ]
    fits = Parallel(n_jobs=5)(delayed(fit_job)(*job) for job in jobs)
    fitted: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for regime, vessel, stands, params in fits:
        print(regime, vessel, stands, params, flush=True)
        fitted.setdefault((vessel, stands), {"zero": dict(baselines.REFERENCE_KALMAN)})[regime] = params
    with open(RESULTS_DIR / "baselines_params.json", "w", encoding="utf-8") as file:
        json.dump({f"{vessel}|{stands}": value for (vessel, stands), value in fitted.items()}, file, indent=1)
    parts = Parallel(n_jobs=5)(
        delayed(evaluate_job)(vessel, stands, value) for (vessel, stands), value in fitted.items()
    )
    rows = [row for part in parts for row in part]
    print("Результаты:", save_results(rows, "baselines"))
    for stands in ("keep", "drop"):
        print(f"\nВыборка val, стоянки: {stands}")
        print(summary_table(rows, "val", stands).to_string())


if __name__ == "__main__":
    main()
