"""Применение вердиктов ручной проверки карточек «Владимир Мономах» к размеченной копии.

Запуск из корня проекта: ``python research/scripts/apply_vladimir_verdicts.py``. Исходный CSV не меняется;
обновляет ``data/Владимир Мономах_labeled.csv`` (колонка status) и ``verdicts.csv`` в папке разметки.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import label_track as lt  # noqa: E402  pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "Владимир Мономах.csv"
LABELED = ROOT / "data" / "Владимир Мономах_labeled.csv"
OUT = ROOT / "research" / "labeling" / "vladimir_monomakh"

VERDICTS = {
    1: ("кандидаты", "эпизод штатный, кандидаты аномальны"),
    24: ("кандидаты", "эпизод штатный, кандидаты аномальны"),
    28: ("кандидаты", "эпизод штатный, кандидаты аномальны"),
    29: ("кандидаты", "эпизод штатный, кандидаты аномальны"),
    32: ("кандидаты", "эпизод штатный, кандидаты аномальны"),
    33: ("кандидаты", "эпизод штатный, кандидаты аномальны"),
    2: ("штатно", "кандидаты штатны"),
    4: ("штатно", "кандидаты штатны"),
    25: ("штатно", "кандидаты штатны"),
    30: ("штатно", "кандидаты штатны"),
    34: ("штатно", "кандидаты штатны"),
    3: ("всё аномалия", "кандидаты и эпизод аномальны"),
    5: ("всё аномалия", "кандидаты и эпизод аномальны"),
    6: ("всё аномалия", "кандидаты и эпизод аномальны"),
    7: ("всё аномалия", "кандидаты и эпизод аномальны"),
    8: ("всё аномалия", "кандидаты и эпизод аномальны"),
    9: ("всё аномалия", "кандидаты и эпизод аномальны"),
    10: ("всё аномалия", "кандидаты и эпизод аномальны"),
    11: ("всё аномалия", "кандидаты и эпизод аномальны"),
    13: ("всё аномалия", "кандидаты и эпизод аномальны"),
    14: ("всё аномалия", "кандидаты и эпизод аномальны"),
    15: ("всё аномалия", "кандидаты и эпизод аномальны"),
    20: ("всё аномалия", "кандидаты и эпизод аномальны"),
    21: ("всё аномалия", "кандидаты и эпизод аномальны"),
    22: ("всё аномалия", "кандидаты и эпизод аномальны"),
    23: ("всё аномалия", "кандидаты и эпизод аномальны"),
    31: ("всё аномалия", "кандидаты и эпизод аномальны"),
    36: ("всё аномалия", "кандидаты и эпизод аномальны"),
    37: ("всё аномалия", "кандидаты и эпизод аномальны"),
}


def main() -> None:
    """Строит маску аномалий по вердиктам и пишет таблицу и CSV."""
    _, arrays = lt.load_dataset(SOURCE)
    zero = lt.zero_mask(arrays)
    valid = ~zero
    flags = lt.kinematic_flags(arrays, valid)
    candidates = (flags["speed_edge"] | flags["accel_point"]) & valid & ~zero
    cand = pd.read_csv(OUT / "candidates_east.csv")
    anomaly = zero.copy()
    verdict_rows = []
    for number in sorted(VERDICTS):
        case_id = f"case_{number:03d}"
        row = cand[cand["case_id"] == case_id]
        if row.empty:
            continue
        row = row.iloc[0]
        first, last = int(row["row_start_0"]), int(row["row_end_0"])
        verdict, comment = VERDICTS[number]
        before = int(anomaly.sum())
        section = slice(first, last + 1)
        if verdict == "всё аномалия":
            anomaly[section] = True
        elif verdict == "кандидаты":
            anomaly[section] |= candidates[section]
        # "штатно" и прочие — дополнительных аномалий не вносим.
        added = int(anomaly.sum()) - before
        verdict_rows.append(
            {
                "case_id": case_id,
                "verdict": verdict,
                "comment": comment,
                "csv_line_start": int(row["csv_line_start"]),
                "csv_line_end": int(row["csv_line_end"]),
                "anomaly_rows_added": added,
            }
        )
    lt.write_marked_dataset(SOURCE, LABELED, arrays, anomaly & ~zero)
    pd.DataFrame(verdict_rows).to_csv(OUT / "verdicts.csv", index=False, encoding="utf-8-sig")
    print(f"anomaly rows: {int(anomaly.sum())}; blank: {int((~anomaly).sum())}; verdicts: {len(verdict_rows)}")


if __name__ == "__main__":
    main()
