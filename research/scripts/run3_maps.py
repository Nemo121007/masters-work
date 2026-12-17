"""Карты третьего захода для просмотра пользователем: серии дублей координат и выбросы невязки в штатном ходу.

Запуск из корня проекта: ``python research/scripts/run3_maps.py``. Результат — ``research/figures/run_3/*.png`` и
подписи в ``research/figures/run_3/README.md``. Эпизоды выбросов читаются из ``research/results/run_3/noise_outliers.csv``
(``run3_noise.py fit``); без этого файла строятся только карты дублей.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position
import make_maps  # noqa: E402  pylint: disable=wrong-import-position
from make_maps import plot_segment  # noqa: E402  pylint: disable=wrong-import-position
from run3_duplicates import series_table  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.data import STATUS_STAND  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import dev_track  # noqa: E402  pylint: disable=wrong-import-position

SERIES_PER_KIND = 2
EPISODES_PER_VESSEL = 3
FAST_ENTRY_MPS = 25.0
LABEL_CONTEXT_S = 900.0
DAY_S = 86400.0
DUPLICATE_KINDS = (
    ("1", "anomaly", "серия дублей в аномалии"),
    ("3", "anomaly", "серия дублей в аномалии"),
    ("3", "stand", "серия дублей на стоянке"),
)


def duplicate_maps() -> list[str]:
    """Карты самых длинных серий дублей: в аномалиях судов 1 и 3 и на стоянке судна 3."""
    lines = [
        "## Серии подряд идущих дублей координат (`dup_*.png`)",
        "",
        "Чёрным — серия точек с точно совпадающими координатами; показаны три часа до и после. У судна 1 серия —",
        "далёкая повторяющаяся координата (на карте обрезана рамкой); у судна 3 серия в аномалии и серия на стоянке",
        "выглядят одинаково. Вопрос: чем застывшая позиция судна 3 отличается от стоянки, кроме признака воды?",
        "",
        "| Файл | Судно | Вид | Начало, сут | Длительность, ч | Точек | Скачок на входе, м |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for vessel, kind, label in DUPLICATE_KINDS:
        track = dev_track(vessel)
        table = series_table(track)
        if kind == "anomaly":
            table = table[table["anomaly_share"] > 0.5]
        else:
            stand = np.array(
                [np.all(track.status[a : b + 1] == STATUS_STAND) for a, b in zip(table["first"], table["last"])]
            )
            table = table[stand]
        for number, row in enumerate(table.nlargest(SERIES_PER_KIND, "length").itertuples(), start=1):
            name = f"dup_{vessel}_{kind}_{number}.png"
            title = f"Судно {vessel}: {label}, {row.length} точек"
            plot_segment(track, int(row.first), int(row.last), common.FIGURES_DIR / name, title, label)
            start = track.time_s[int(row.first)] / DAY_S
            lines.append(
                f"| `{name}` | {vessel} | {label} | {start:.1f} | {row.duration_s / 3600:.1f} | {row.length} |"
                f" {row.jump_in_m:.0f} |"
            )
    return lines


def outlier_maps() -> list[str]:
    """Карты эпизодов выбросов невязки внутри размеченного штатного хода (обучающая выборка)."""
    path = common.RESULTS_DIR / "noise_outliers.csv"
    if not path.is_file():
        return []
    episodes = pd.read_csv(path, dtype={"vessel": str})
    # Участки короткие (минуты): трёхчасовое окно карт дублей скрыло бы скачок.
    make_maps.CONTEXT_S = LABEL_CONTEXT_S
    lines = [
        "",
        "## Выбросы невязки внутри размеченного штатного хода (`label_*.png`)",
        "",
        "Чёрным — участок штатного хода (по разметке), на котором устойчивая оценка шумов фильтра Калмана считает",
        "точки выбросами (нормированный квадрат невязки больше 13.8); показаны 15 минут до и после.",
        "Вопрос: это ошибка разметки (аномалия, оставшаяся",
        "штатным ходом), резкий манёвр или дефект записи?",
        "",
        "| Файл | Судно | Начало, сут | Точек на участке | Выбросов | Скачок на входе, м | Скорость входа, м/с |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for vessel, part in episodes.groupby("vessel"):
        track = dev_track(vessel)
        # Сначала эпизоды со скачком на входе (вероятная ошибка разметки), затем самые длинные.
        fast = part[part["speed_in_mps"] > FAST_ENTRY_MPS].nlargest(EPISODES_PER_VESSEL, "n_outliers")
        rest = part.drop(fast.index).nlargest(EPISODES_PER_VESSEL - len(fast), "n_outliers")
        for number, row in enumerate(pd.concat([fast, rest]).itertuples(), start=1):
            first = int(np.searchsorted(track.time_s, row.time_start_s))
            last = int(np.searchsorted(track.time_s, row.time_end_s))
            name = f"label_{vessel}_{number}.png"
            title = f"Судно {vessel}: выбросы невязки в штатном ходу, {row.n_outliers} точек"
            plot_segment(track, first, last, common.FIGURES_DIR / name, title, "участок с выбросами невязки")
            lines.append(
                f"| `{name}` | {vessel} | {row.time_start_s / DAY_S:.1f} | {row.n_points_span} | {row.n_outliers} |"
                f" {row.jump_in_m:.0f} | {row.speed_in_mps:.1f} |"
            )
    return lines


def main() -> None:
    """Строит карты и записывает подписи."""
    common.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Карты третьего захода", ""] + duplicate_maps() + outlier_maps()
    (common.FIGURES_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
