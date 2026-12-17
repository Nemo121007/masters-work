"""Четвёртый заход: сводные таблицы отчёта — сравнение методов при единых настройках и цена общих настроек.

Запуск из корня проекта: ``python research/scripts/run4_report.py``. Читает ``research/results/run_4/filters.csv``,
``ml.csv``, ``deep.csv`` и таблицы прежних заходов; пишет ``research/results/run_4/summary.csv`` (средний и наименьший
по судам MCC на выборке ``val``, отложенной части и блоках 2–5) и ``price.csv`` (те же методы с настройкой на своём
судне или без настройки в прежних заходах) и печатает их в виде таблиц Markdown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run4_common as common  # noqa: E402  pylint: disable=wrong-import-position

SAMPLES = {"val": "val", "holdout": "holdout", "blocks": "blocks"}
DEGENERATE = ("Переключаемый фильтр Калмана", "CUSUM по невязкам фильтра Калмана")
DUAL = "Фильтр Калмана с повторным захватом"
BOUNDED = "Фильтр Калмана с интервалами, ограниченная задержка, без серий дублей после скачка"
OLD = common.PROJECT_ROOT / "research"
# Метод, набор признаков и режим четвёртого захода → режим, название метода в прежних заходах и таблицы
# (выборка val, отложенная часть, блоки); None — в прежних заходах выборка не считалась.
SECOND = ("results/run_2/{}.csv", "results/run_2/holdout.csv", "results/run_2/holdout_b.csv")
REFERENCES = {
    (DUAL, common.COORDS, "fixed"): ("zero", "Двойной фильтр Калмана", "filters"),
    (DUAL, common.SENSORS, "fixed"): ("zero", "Двойной фильтр Калмана + вода на уровне кандидата", "filters"),
    (DUAL, common.COORDS, "common"): ("own", "Двойной фильтр Калмана, выбор по сетке", "filters"),
    (DUAL, common.SENSORS, "common"): ("own", "Двойной фильтр Калмана с признаком воды, выбор по сетке", "filters"),
    ("Градиентный бустинг", common.COORDS, "common"): (
        "own",
        "Градиентный бустинг (задержка 5 мин, без спутников и воды)",
        "ml",
    ),
    ("Градиентный бустинг", common.SENSORS, "common"): (
        "own",
        "Градиентный бустинг (задержка 5 мин, спутники и вода)",
        "ml",
    ),
    ("Трансформер", common.SENSORS, "common"): ("own", "Трансформер (спутники и вода, без задержки)", None),
    ("Робастный фильтр WoLF", common.COORDS, "common"): ("own", "Робастный фильтр Калмана WoLF (IMQ)", "filters"),
    ("Фильтр Калмана с поточечной проверкой χ²", common.COORDS, "common"): ("own", "Фильтр Калмана", "baselines"),
    ("Фильтр Калмана с поточечной проверкой χ²", common.SENSORS, "common"): (
        "own",
        "Фильтр Калмана + фильтры спутников и воды",
        "baselines",
    ),
    ("Медианный фильтр", common.COORDS, "fixed"): ("zero", "Медианный фильтр", "baselines"),
    ("Фильтры спутников и воды", common.SENSORS, "fixed"): ("zero", "Фильтры спутников и воды", "baselines"),
}
VAL_OVERRIDES = {
    "Трансформер (спутники и вода, без задержки)": ("results/run_2/deep.csv", "Трансформер, спутники и вода, без задержки"),
}


def mean_mcc(path: str, method: str, regime: str, samples: list[str]) -> float:
    """Средний по судам MCC метода прежнего захода на выборках (стоянки в ряду); NaN — строк нет."""
    file = OLD / path
    if not file.is_file():
        return float("nan")
    frame = pd.read_csv(file, dtype={"vessel": str})
    part = frame[(frame["method"] == method) & (frame["regime"] == regime) & frame["sample"].isin(samples)]
    if "stands" in part:
        part = part[part["stands"] == common.STANDS]
    return float(part.groupby("vessel")["mcc"].mean().mean()) if len(part) else float("nan")


def load() -> pd.DataFrame:
    """Все строки результатов четвёртого захода."""
    files = [common.RESULTS_DIR / f"{name}.csv" for name in ("filters", "ml", "deep")]
    return pd.concat([pd.read_csv(file, dtype={"vessel": str}) for file in files if file.is_file()], ignore_index=True)


def main_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Главная таблица: метод, набор признаков и режим; средний и наименьший по судам MCC по выборкам."""
    keys = ["family", "method", "features", "regime"]
    table = None
    for label, sample in SAMPLES.items():
        part = common.summary(frame, sample)
        if part.empty:
            continue
        columns = {"mean": f"{label}_mean", "min": f"{label}_min"}
        if label == "holdout":
            columns |= {
                "no_disputed": "holdout_no_disputed",
                "episodes_5min": "holdout_episodes_5min",
                "false_per_day": "holdout_false_per_day",
                "seed_range": "holdout_seed_range",
            }
        if label == "val":
            columns |= {"lag_ok": "lag_ok", "seed_range": "val_seed_range"}
        part = part.rename(columns=columns)[list(columns.values())]
        table = part if table is None else table.join(part, how="outer")
    table = table.reset_index()
    table["degenerate"] = table["method"].isin(DEGENERATE)
    return table.sort_values(["features", "holdout_mean" if "holdout_mean" in table else "val_mean"], ascending=False)[
        keys + [column for column in table.columns if column not in keys]
    ]


def price_table(table: pd.DataFrame) -> pd.DataFrame:
    """Цена общих настроек: единые настройки против настройки на своём судне или без настройки."""
    blocks = [f"block{number}" for number in range(2, common.N_BLOCKS + 1)]
    rows = []
    for (method, features, regime), (old_regime, old_method, val_file) in REFERENCES.items():
        new = table[(table["method"] == method) & (table["features"] == features) & (table["regime"] == regime)]
        if new.empty:
            continue
        val_path, val_method = SECOND[0].format(val_file), old_method
        if old_method in VAL_OVERRIDES:
            val_path, val_method = VAL_OVERRIDES[old_method]
        row = {"method": method, "features": features, "regime": regime, "reference": old_regime}
        references = {
            "val": mean_mcc(val_path, val_method, old_regime, ["val"]),
            "holdout": mean_mcc(SECOND[1], old_method, old_regime, ["holdout"]),
            "blocks": mean_mcc(SECOND[2], old_method, old_regime, blocks),
        }
        for label, value in references.items():
            column = f"{label}_mean"
            row[label] = float(new[column].iloc[0]) if column in new else np.nan
            row[f"{label}_reference"] = value
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def main() -> None:
    """Собирает таблицы, сохраняет и печатает их."""
    table = main_table(load())
    table.to_csv(common.RESULTS_DIR / "summary.csv", index=False, float_format="%.3g")
    price = price_table(table)
    price.to_csv(common.RESULTS_DIR / "price.csv", index=False, float_format="%.3g")
    pd.set_option("display.width", 300, "display.max_colwidth", 60)
    print(table.drop(columns="family").to_string(index=False))
    print()
    print(price.to_string(index=False))


if __name__ == "__main__":
    main()
