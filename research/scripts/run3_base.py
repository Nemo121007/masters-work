"""Шаг 0 третьего захода: финалисты второго прогона на текущем коде, выборка ``val``.

Запуск из корня проекта: ``python research/scripts/run3_base.py``. Результат — ``research/results/run_3/base.csv``;
числа сверяются с ``research/results/run_2`` и служат базой сравнения для шагов 1–3.
"""

from __future__ import annotations

import sys
from pathlib import Path

from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.data import LABELED_SETS  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import dev_track  # noqa: E402  pylint: disable=wrong-import-position

VARIANT = "база"


def base_rows(vessel: str) -> list[dict[str, object]]:
    """Финалисты второго прогона на части разработки судна."""
    track = dev_track(vessel)
    train = common.train_mask(track)
    runs = (
        (common.DUAL_ZERO, "zero", common.dual_zero(track)),
        (common.DUAL_WATER, "zero", common.dual_zero(track, "candidate")),
        (common.DUAL_GRID_OWN, "own", common.dual_grid_own(track, train)),
        (common.BOUNDED, "own", common.bounded_own(track, train)),
        (common.BOOSTING, "own", common.boosting_own(track, train)),
    )
    return [
        common.val_row(method, regime, VARIANT, track, predicted, decided, None, note)
        for method, regime, (predicted, decided, note) in runs
    ]


def main() -> None:
    """Считает финалистов по судам и печатает сводку."""
    rows = [row for part in Parallel(n_jobs=3)(delayed(base_rows)(vessel) for vessel in LABELED_SETS) for row in part]
    print("Результаты:", common.save_table(rows, "base"))
    print(common.summary(rows).to_string())


if __name__ == "__main__":
    main()
