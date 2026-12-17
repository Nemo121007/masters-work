"""Шаг 0 четвёртого захода: опорная точка — финалисты прежних заходов на текущем коде, выборка ``val``.

Запуск из корня проекта: ``python research/scripts/run4_base.py``. Результат — ``research/results/run_4/base.csv``.
Средний MCC сверяется с прежними заходами: 0.716 и 0.87 (двойной фильтр Калмана без настройки, без воды и с водой
на уровне кандидата), 0.942 (бустинг, настройка на своём судне). Дополнительно те же методы без настройки
считаются на всём ряду судна с масками выборки четвёртого захода: значения должны совпасть.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_base as third  # noqa: E402  pylint: disable=wrong-import-position
import run3_common as third_common  # noqa: E402  pylint: disable=wrong-import-position
import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position

FULL_VARIANT = "весь ряд, маски четвёртого захода"


def base_rows(vessel: str) -> list[dict[str, object]]:
    """Финалисты прежних заходов на части разработки судна и методы без настройки на всём ряду."""
    rows = third.base_rows(vessel)
    track = common.full_track(vessel)
    for method, mode in ((third_common.DUAL_ZERO, "none"), (third_common.DUAL_WATER, "candidate")):
        predicted, decided, note = third_common.dual_zero(track, mode)
        row = common.result_row(method, "", "", "zero", "val", track, predicted, None, decided, note)
        rows.append(row | {"variant": FULL_VARIANT})
    return rows


def main() -> None:
    """Считает опорную точку по судам и печатает сводку."""
    parts = Parallel(n_jobs=3)(delayed(base_rows)(vessel) for vessel in common.LABELED_SETS)
    frame = pd.DataFrame([row for part in parts for row in part])
    common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(common.RESULTS_DIR / "base.csv", index=False, float_format="%.6g")
    wide = frame.pivot_table(index=["method", "regime", "variant"], columns="vessel", values="mcc", sort=False)
    wide["mean"] = wide.mean(axis=1)
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
