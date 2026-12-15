"""Временные метрики детекции аномалий."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.evaluation.series import TrajectorySeries


def _validate_time_axis(ground_truth: TrajectorySeries, prediction: TrajectorySeries) -> np.ndarray:
    """
    Возвращает время эталонной траектории в секундах после проверок для delay-метрик.
    Args:
        ground_truth: эталонная траектория.
        prediction: траектория с предсказаниями модели.

    Returns:
        np.ndarray: массив времени в секундах для эталонной траектории.
    Raises:
        ValueError: если траектории имеют несовпадающие индексы или некорректные значения времени.
    """
    ground_truth.assert_same_index(prediction)
    time_s = ground_truth.time_seconds
    if np.any(~np.isfinite(prediction.time_seconds)):
        raise ValueError("Время prediction должно быть конечным.")
    if time_s.size >= 2 and np.any(np.diff(time_s) <= 0.0):
        raise ValueError("Время ground truth должно строго возрастать.")
    return time_s


def _true_runs(mask: np.ndarray) -> list[Tuple[int, int]]:
    """
    Находит непрерывные участки, где mask истинен.

    Args:
        mask: массив булевых значений, где True указывает на наличие аномалии.

    Raises:
        ValueError: если mask не является массивом numpy.

    Returns:
        list[Tuple[int, int]]: список кортежей (start, end) для каждого непрерывного участка True.
    """
    if mask.size == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


class TemporalMetrics:
    """Задержка обнаружения и временная близость аномальных эпизодов."""

    @staticmethod
    def temporal_proximity(
        prediction: TrajectorySeries,
        ground_truth: TrajectorySeries,
        delta_s: float = 30.0,
    ) -> Dict[str, float]:
        """Временная близость: сопоставление предсказанных участков с эпизодами в окне допуска.

        Истинный эпизод расширяется окном ``[t_start - delta_s, t_end + delta_s]`` с обрезкой по границам
        выборки; предсказанный аномальный участок — максимальная серия подряд идущих точек с оценкой и
        ``hat l = 1``. Предсказанный участок сопоставляется с эпизодом, если их временные отрезки
        пересекаются с расширенным окном, взаимно однозначно: сначала максимизируется число пар, при
        равенстве — минимизируется сумма расстояний от участка до нерасширенного эпизода.

        Args:
            prediction: траектория с предсказаниями модели.
            ground_truth: эталонная траектория.
            delta_s: Полуширина окна допуска, с; по умолчанию 30 с.

        Returns:
            proximity_precision, proximity_recall, proximity_f1 (``nan``, если не определены).

        Raises:
            ValueError: ``delta_s`` не конечна или отрицательна; ряды несовместимы.
        """
        if not np.isfinite(delta_s) or delta_s < 0.0:
            raise ValueError("Полуширина окна допуска delta_s должна быть конечной и неотрицательной.")
        time_s = _validate_time_axis(ground_truth, prediction)
        true_runs = _true_runs(ground_truth.anomaly_mask)
        pred_runs = _true_runs(prediction.anomaly_mask)
        matched = TemporalMetrics._match_runs(true_runs, pred_runs, time_s, float(delta_s))
        return TemporalMetrics._proximity_scores(matched, len(true_runs), len(pred_runs))

    @staticmethod
    def _proximity_scores(matched: int, n_true: int, n_pred: int) -> Dict[str, float]:
        """Точность, полнота и F1 временной близости по числу сопоставленных пар.

        Args:
            matched: Число сопоставленных пар «эпизод — предсказанный участок».
            n_true: Число истинных эпизодов.
            n_pred: Число предсказанных аномальных участков.

        Returns:
            proximity_precision, proximity_recall, proximity_f1; неопределённые — ``nan``.
        """
        precision = matched / n_pred if n_pred else float("nan")
        recall = matched / n_true if n_true else float("nan")
        if n_true == 0 and n_pred == 0:
            f1 = float("nan")
        elif n_true == 0 or n_pred == 0 or precision + recall == 0.0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        return {
            "proximity_precision": float(precision),
            "proximity_recall": float(recall),
            "proximity_f1": float(f1),
        }

    @staticmethod
    def _match_runs(
        true_runs: List[Tuple[int, int]],
        pred_runs: List[Tuple[int, int]],
        time_s: np.ndarray,
        delta_s: float,
    ) -> int:
        """Число пар в сопоставлении эпизодов и предсказанных участков.

        Args:
            true_runs: Индексы начала и конца истинных эпизодов.
            pred_runs: Индексы начала и конца предсказанных аномальных участков.
            time_s: Время точек, с.
            delta_s: Полуширина окна допуска, с.

        Returns:
            Максимальное число пар среди допустимых сопоставлений.
        """
        if not true_runs or not pred_runs:
            return 0
        n_true, n_pred = len(true_runs), len(pred_runs)
        costs, allowed = TemporalMetrics._match_costs(true_runs, pred_runs, time_s, delta_s)
        if not np.any(allowed):
            return 0
        rows, cols = TemporalMetrics._optimal_assignment(costs, allowed)
        in_grid = (rows < n_true) & (cols < n_pred)
        return int(np.count_nonzero(allowed[rows[in_grid], cols[in_grid]]))

    @staticmethod
    def _match_costs(
        true_runs: List[Tuple[int, int]],
        pred_runs: List[Tuple[int, int]],
        time_s: np.ndarray,
        delta_s: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Матрицы расстояний до эпизодов и допустимости пар «эпизод — предсказанный участок».

        Args:
            true_runs: Индексы начала и конца истинных эпизодов.
            pred_runs: Индексы начала и конца предсказанных аномальных участков.
            time_s: Время точек, с.
            delta_s: Полуширина окна допуска, с.

        Returns:
            Матрица расстояний (с) и булева матрица допустимых пар.
        """
        n_true, n_pred = len(true_runs), len(pred_runs)
        costs = np.zeros((n_true, n_pred), dtype=np.float64)
        allowed = np.zeros((n_true, n_pred), dtype=bool)
        for i, (first, last) in enumerate(true_runs):
            episode_lo, episode_hi = float(time_s[first]), float(time_s[last])
            win_lo = max(float(time_s[0]), episode_lo - delta_s)
            win_hi = min(float(time_s[-1]), episode_hi + delta_s)
            for j in range(n_pred):
                pred_lo = float(time_s[pred_runs[j][0]])
                pred_hi = float(time_s[pred_runs[j][1]])
                if pred_lo <= win_hi and pred_hi >= win_lo:
                    allowed[i, j] = True
                    costs[i, j] = max(0.0, episode_lo - pred_hi, pred_lo - episode_hi)
        return costs, allowed

    @staticmethod
    def _optimal_assignment(costs: np.ndarray, allowed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Сопоставление с максимальным числом пар и минимальной суммой расстояний.

        Фиктивные строки и столбцы дают цену 0 для несопоставленных участков; большое смещение к
        отрицательным значениям заставляет сначала максимизировать число пар, затем расстояние.

        Args:
            costs: Матрица расстояний, с.
            allowed: Булева матрица допустимых пар.

        Returns:
            Индексы строк и столбцов назначения `linear_sum_assignment`.
        """
        n_true, n_pred = costs.shape
        max_cost = float(np.max(costs[allowed]))
        big = (min(n_true, n_pred) + 1.0) * (max_cost + 1.0)
        size = n_true + n_pred
        matrix = np.zeros((size, size), dtype=np.float64)
        matrix[:n_true, :n_pred] = np.where(allowed, costs - big, 0.0)
        return linear_sum_assignment(matrix)

    @staticmethod
    def compute(prediction: TrajectorySeries, ground_truth: TrajectorySeries) -> Dict[str, float]:
        """Считает задержки по эпизодам и агрегаты.

        В среднее, медиану, p95 и max входят задержки всех эпизодов аномалии, включая своевременные
        (delay = 0). Число своевременных эпизодов и число опозданий и пропусков выводятся отдельно;
        без эпизодов агрегаты не определены (``nan``).

        Returns:
            delay_mean, delay_median, delay_p95, delay_max, delay_n_on_time, delay_n_late_or_missed.
        """
        events = TemporalMetrics.per_event_delays(prediction, ground_truth)
        delays = [delay for delay, _, _, _ in events]
        n_on_time = sum(
            1 for delay, _, _, detected in events if detected and delay == 0.0
        )
        if not delays:
            aggregates = {
                "delay_mean": float("nan"),
                "delay_median": float("nan"),
                "delay_p95": float("nan"),
                "delay_max": float("nan"),
            }
        else:
            values = np.asarray(delays, dtype=np.float64)
            aggregates = {
                "delay_mean": float(np.mean(values)),
                "delay_median": float(np.median(values)),
                "delay_p95": float(np.percentile(values, 95)),
                "delay_max": float(np.max(values)),
            }
        aggregates["delay_n_on_time"] = float(n_on_time)
        aggregates["delay_n_late_or_missed"] = float(len(events) - n_on_time)
        return aggregates

    @staticmethod
    def per_event_delays(
        prediction: TrajectorySeries, ground_truth: TrajectorySeries
    ) -> List[Tuple[float, int, int, bool]]:
        """
        Задержка по каждому истинному эпизоду: (delay, start, end, detected).
        Args:
            prediction: траектория с предсказаниями модели.
            ground_truth: эталонная траектория.

        Returns:
            Список кортежей (delay, start, end, detected) для каждого истинного эпизода.
        """
        time_s = _validate_time_axis(ground_truth, prediction)
        pred_anomaly = prediction.anomaly_mask
        gt_anomaly = ground_truth.anomaly_mask
        result: List[Tuple[float, int, int, bool]] = []
        for start, end in _true_runs(gt_anomaly):
            detected_slice = pred_anomaly[start : end + 1]
            if np.any(detected_slice):
                detect_at = start + int(np.argmax(detected_slice))
                delay = float(time_s[detect_at] - time_s[start])
                result.append((delay, start, end, True))
            else:
                # Штраф — время до первой точки после эпизода: пропуск хуже любого обнаружения,
                # в том числе у эпизода из одной точки; у эпизода в конце ряда — его длительность.
                after = min(end + 1, time_s.size - 1)
                delay = float(time_s[after] - time_s[start])
                result.append((delay, start, end, False))
        return result


if __name__ == "__main__":
    # 21 точка: петля на индексах 8–12, задержка детекции и одно ложное срабатывание.
    # app.viz импортируется здесь: на уровне модуля он замыкает цикл app.viz → app.evaluation → app.viz.
    from app.viz import plot_track_maps

    count = 21
    time = np.arange(count, dtype=np.float64)
    latitude = 43.04 + 0.001 * time
    longitude = 131.87 + 0.001 * time
    labels = np.zeros(count, dtype=np.float64)
    labels[8:13] = 1.0
    latitude = latitude.copy()
    longitude = longitude.copy()
    latitude[8:13] += np.array([0.02, 0.05, 0.08, 0.05, 0.02])
    longitude[8:13] += np.array([0.01, 0.04, 0.01, -0.03, -0.01])
    predicted = labels.copy()
    predicted[8:10] = 0.0
    predicted[15] = 1.0
    ground_truth = TrajectorySeries(time, longitude, latitude, labels)
    prediction = TrajectorySeries(time, longitude.copy(), latitude.copy(), predicted)
    metrics = TemporalMetrics.compute(prediction, ground_truth)
    print("Временные метрики (демо-трек):")
    for name, value in metrics.items():
        if name.startswith("delay_n_"):
            print(f"  {name}: {int(value)}")
        elif math.isfinite(value):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: —")
    plot_track_maps(prediction, ground_truth)
    plt.show()
