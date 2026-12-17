"""Карты для просмотра пользователем: неподвижные участки судна 2 и характерные ошибки финалиста.

Запуск из корня проекта: ``python research/scripts/make_maps.py``. Результат — ``research/figures/run_2/still_2_*.png``
и подписи в ``research/figures/run_2/README.md`` (дописываются скриптами карт).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  pylint: disable=wrong-import-position
import numpy as np  # noqa: E402  pylint: disable=wrong-import-position
import pandas as pd  # noqa: E402  pylint: disable=wrong-import-position

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.anomaly_research.data import (
    STATUS_ANOMALY,
    STATUS_MOVE,
    STATUS_STAND,
    UNLABELED_SETS,
    Track,
    load_track,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.metrics import (
    anomaly_episodes,
    anomaly_type_masks,
)  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research import filters  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import dev_track, sample_mask  # noqa: E402  pylint: disable=wrong-import-position

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures" / "run_2"
CONTEXT_S = 3 * 3600.0
N_SEGMENTS = 8
ERRORS_PER_KIND = 2
COLORS = {STATUS_MOVE: "tab:blue", STATUS_STAND: "tab:green", STATUS_ANOMALY: "lightcoral"}
LABELS = {STATUS_MOVE: "штатный ход", STATUS_STAND: "стоянка", STATUS_ANOMALY: "аномалия (прочие точки)"}


def plot_segment(
    track: Track, first: int, last: int, path: Path, title: str, label: str = "неподвижный участок (размечен аномалией)"
) -> None:
    """Карта и развёртка по времени неподвижного участка с тремя часами до и после.

    Args:
        track: Ряд судна.
        first: Первая точка участка.
        last: Последняя точка участка.
        path: Файл рисунка.
        title: Заголовок.
        label: Подпись выделенного участка в легенде.
    """
    window = (track.time_s >= track.time_s[first] - CONTEXT_S) & (track.time_s <= track.time_s[last] + CONTEXT_S)
    index = np.flatnonzero(window)
    segment = (index >= first) & (index <= last)
    x_km = (track.x_m[index] - track.x_m[first]) / 1000.0
    y_km = (track.y_m[index] - track.y_m[first]) / 1000.0
    hours = (track.time_s[index] - track.time_s[first]) / 3600.0
    status = track.status[index]
    normal = status != STATUS_ANOMALY
    reach = max(float(np.abs(np.r_[x_km[normal | segment], y_km[normal | segment]]).max()) * 1.2, 0.3)
    figure, axes = plt.subplots(1, 3, figsize=(19, 6))
    for code, color in COLORS.items():
        mask = (status == code) & ~segment
        axes[0].plot(x_km[mask], y_km[mask], ".", ms=3, color=color, label=LABELS[code])
        axes[1].plot(hours[mask], np.clip(y_km[mask], -reach, reach), ".", ms=3, color=color)
        axes[2].plot(hours[mask], np.clip(x_km[mask], -reach, reach), ".", ms=3, color=color)
    axes[0].plot(x_km[segment], y_km[segment], ".", ms=4, color="black", label=label)
    axes[1].plot(hours[segment], y_km[segment], ".", ms=4, color="black")
    axes[2].plot(hours[segment], x_km[segment], ".", ms=4, color="black")
    out_of_water = ~track.water[index]
    axes[1].plot(
        hours[out_of_water], np.full(int(out_of_water.sum()), -reach), "|", ms=6, color="tab:orange", label="вне воды"
    )
    axes[0].set_xlim(-reach, reach)
    axes[0].set_ylim(-reach, reach)
    axes[0].set_xlabel("Восток от начала участка, км (масштаб оси искажён)")
    axes[0].set_ylabel("Север от начала участка, км")
    axes[0].legend(markerscale=3, fontsize=8)
    for axis, axis_label in ((axes[1], "Север, км (обрезано)"), (axes[2], "Восток, км (обрезано)")):
        axis.set_ylim(-reach * 1.05, reach * 1.05)
        axis.set_xlabel("Время от начала участка, ч")
        axis.set_ylabel(axis_label)
    axes[1].legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=70)
    plt.close(figure)


def still_maps() -> None:
    """Строит карты самых длинных неподвижных участков внутри эпизодов судна 2 (часть разработки)."""
    track = dev_track("2")
    frozen = anomaly_type_masks(track.time_s, track.x_m, track.y_m, track.truth, track.water)["frozen"] & track.water
    starts, ends = anomaly_episodes(frozen)
    order = np.argsort(-(ends - starts))[:N_SEGMENTS]
    FIGURES_DIR.mkdir(exist_ok=True)
    lines = [
        "## Неподвижные участки внутри эпизодов аномалии судна 2 (`still_2_*.png`)",
        "",
        "Чёрным — точки, размеченные аномалией, но неподвижные (скорость меньше 0.5 м/с), в воде. Показаны три часа до",
        "и после участка. Вопрос: это застывшая позиция (аномалия) или стоянка судна, попавшая в размеченный эпизод?",
        "",
        "| Файл | Начало, сут | Длительность, ч | Точек | Спутников (медиана) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for number, k in enumerate(order, start=1):
        first, last = int(starts[k]), int(ends[k])
        day = track.time_s[first] / 86_400.0
        hours = (track.time_s[last] - track.time_s[first]) / 3600.0
        name = f"still_2_{number:02d}.png"
        title = f"Судно 2, неподвижный участок {number}: начало {day:.2f} сут, {hours:.1f} ч, {last - first + 1} точек"
        plot_segment(track, first, last, FIGURES_DIR / name, title)
        satellites = float(np.nanmedian(track.sat[first : last + 1]))
        lines.append(f"| `{name}` | {day:.2f} | {hours:.1f} | {last - first + 1} | {satellites:g} |")
    (FIGURES_DIR / "README_still.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def error_maps() -> None:
    """Карты самых длинных пропусков и ложных срабатываний финалиста без настройки на выборке ``val``.

    Финалист — двойной фильтр Калмана с водой на уровне кандидата. Ложные срабатывания делятся на стоянки
    (по разметке) и штатный ход.
    """
    lines = [
        "## Ошибки финалиста без настройки (`err_*.png`)",
        "",
        "Финалист — двойной фильтр Калмана с водой на уровне кандидата; выборка val части разработки. Чёрным —",
        "участок ошибки. Вопрос: пропуск — это действительно аномалия? ложное срабатывание — действительно штатная точка?",
        "",
        "| Файл | Судно | Вид ошибки | Начало, сут | Длительность, ч | Точек |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for vessel in ("1", "2", "3"):
        track = dev_track(vessel)
        predicted, _ = filters.dual_kalman_detector(
            track, switch_points=30, water=track.water, candidate_water_share=0.5
        )
        in_val = sample_mask(track, "val")
        kinds = (
            ("fn", "пропуск аномалии", track.truth & ~predicted & in_val, "пропущенный участок (размечен аномалией)"),
            (
                "fp_stand",
                "срабатывание на стоянке",
                (track.status == STATUS_STAND) & predicted & in_val,
                "срабатывание (размечено стоянкой)",
            ),
            (
                "fp_move",
                "срабатывание на штатном ходу",
                (track.status == STATUS_MOVE) & predicted & in_val,
                "срабатывание (размечено штатным ходом)",
            ),
        )
        for code, kind, mask, label in kinds:
            starts, ends = anomaly_episodes(mask)
            for number, k in enumerate(np.argsort(-(ends - starts))[:ERRORS_PER_KIND], start=1):
                first, last = int(starts[k]), int(ends[k])
                day = track.time_s[first] / 86_400.0
                hours = (track.time_s[last] - track.time_s[first]) / 3600.0
                name = f"err_{vessel}_{code}_{number}.png"
                title = (
                    f"Судно {vessel}, {kind} {number}: начало {day:.2f} сут, {hours:.1f} ч, {last - first + 1} точек"
                )
                plot_segment(track, first, last, FIGURES_DIR / name, title, label)
                lines.append(f"| `{name}` | {vessel} | {kind} | {day:.2f} | {hours:.1f} | {last - first + 1} |")
    (FIGURES_DIR / "README_errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def unlabeled_maps() -> None:
    """Развёртки по времени неразмеченных судов со срабатываниями двойного фильтра Калмана (без воды)."""
    lines = [
        "## Неразмеченные суда (`unlabeled_*.png`, `water_*.png`)",
        "",
        "`unlabeled_*.png` — координаты по времени; красным — срабатывания двойного фильтра Калмана без признака воды",
        "(значения обрезаны по размаху принятых точек), зелёным — принятые заведомо неподвижные точки. Вопрос: похожи ли",
        "красные участки на аномалии, а зелёные — на стоянки в порту?",
        "",
        "`water_*.png` — гладкий ход (принят фильтром, 1–15 м/с): оранжевым — точки вне воды. Вопрос: почему гладкий ход",
        "неразмеченных судов почти весь вне воды — нет полигонов для района или признак посчитан иначе?",
        "",
    ]
    for name in UNLABELED_SETS:
        track = load_track(name)
        rejected, _ = filters.dual_kalman_detector(track, switch_points=30)
        step = np.hypot(np.diff(track.x_m, prepend=track.x_m[0]), np.diff(track.y_m, prepend=track.y_m[0]))
        still = (pd.Series(step).rolling(60, min_periods=60).max().to_numpy() < 5.0) & ~rejected
        days = track.time_s / 86_400.0
        thin = max(len(track) // 150_000, 1)
        figure, axes = plt.subplots(2, 1, figsize=(17, 8), sharex=True)
        for axis, values, label in (
            (axes[0], track.y_m / 1000.0, "Север, км"),
            (axes[1], track.x_m / 1000.0, "Восток, км"),
        ):
            low, high = np.quantile(values[~rejected], [0.001, 0.999])
            pad = 0.15 * (high - low) + 1.0
            moving = ~rejected & ~still
            axis.plot(days[moving][::thin], values[moving][::thin], ".", ms=1, color="tab:blue", label="принято")
            axis.plot(
                days[still][::thin], values[still][::thin], ".", ms=1, color="tab:green", label="принято, неподвижно"
            )
            clipped = np.clip(values[rejected], low - pad, high + pad)
            axis.plot(
                days[rejected][::thin], clipped[::thin], ".", ms=1, color="tab:red", alpha=0.4, label="срабатывание"
            )
            axis.set_ylim(low - 1.05 * pad, high + 1.05 * pad)
            axis.set_ylabel(label)
        axes[0].legend(markerscale=8, fontsize=8)
        axes[1].set_xlabel("Время, сут")
        figure.suptitle(f"{name}: срабатываний {rejected.mean():.3f}, неподвижных принятых точек {still.mean():.3f}")
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / f"unlabeled_{name}.png", dpi=60)
        plt.close(figure)
        lines.append(f"- `unlabeled_{name}.png`, `water_{name}.png`")
    (FIGURES_DIR / "README_unlabeled.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Строит все карты."""
    still_maps()
    error_maps()
    unlabeled_maps()


if __name__ == "__main__":
    main()
