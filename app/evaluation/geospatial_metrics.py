"""Геопространственные метрики на заполненных траекториях."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

from app.evaluation.series import TrajectorySeries
from app.geo.local_enu import LocalEnuConverter


def _path_length_xy(x_m: np.ndarray, y_m: np.ndarray) -> float:
    """Длина ломаной в локальной ENU (метры)."""
    if x_m.size < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(x_m), np.diff(y_m))))


def _fill_enu_by_time(
    time_s: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    is_anomaly: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Заполняет координаты ENU: точки ``is_anomaly`` — линейной интерполяцией по времени.

    Заменяются только точки между первой и последней точкой штатного хода; снаружи сохраняются
    исходные координаты. Время должно быть неубывающим.

    Args:
        time_s: Время точек, с.
        x_m: Координата ENU на восток, м.
        y_m: Координата ENU на север, м.
        is_anomaly: Маска заменяемых точек; длина как у ``time_s``.

    Returns:
        Заполненные массивы x и y, м.
    """
    anomaly = np.asarray(is_anomaly, dtype=bool)
    x_out = np.asarray(x_m, dtype=np.float64).copy()
    y_out = np.asarray(y_m, dtype=np.float64).copy()
    move = ~anomaly
    if np.count_nonzero(move) < 2:
        return x_out, y_out
    move_time = time_s[move]
    inside = anomaly & (time_s >= move_time[0]) & (time_s <= move_time[-1])
    x_out[inside] = np.interp(time_s[inside], move_time, x_out[move])
    y_out[inside] = np.interp(time_s[inside], move_time, y_out[move])
    return x_out, y_out


class GeospatialMetrics:
    """RMSE, максимальное отклонение и distance loss между траекториями."""

    @staticmethod
    def compute(prediction: TrajectorySeries, ground_truth: TrajectorySeries) -> Dict[str, float]:
        """
        Считает геопространственные метрики.
        Args:
            prediction: траектория с предсказаниями модели.
            ground_truth: эталонная траектория.

        Returns:
            Dict[str, float]: словарь с метриками.
        """
        deviations = GeospatialMetrics.pointwise_deviations_m(prediction, ground_truth)
        rmse = GeospatialMetrics.rmse_m(deviations)
        max_dev = float(np.max(deviations)) if deviations.size else 0.0
        distance_loss = GeospatialMetrics.distance_loss(prediction, ground_truth)
        return {
            "rmse_m": rmse,
            "max_deviation_m": max_dev,
            "distance_loss_m": distance_loss,
        }

    @staticmethod
    def filled_enus_m(
        prediction: TrajectorySeries, ground_truth: TrajectorySeries
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Координаты ENU заполненных эталонной и предсказанной траекторий, м.

        Аномальные точки эталона и отвергнутые или неоценённые точки предсказания заполняются линейной
        интерполяцией по времени между соседними точками штатного хода в плоскости ENU с началом координат
        в первой точке эталона.

        Args:
            prediction: траектория с предсказаниями модели.
            ground_truth: эталонная траектория.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: x и y эталона и предсказания, м.
        """
        ground_truth.assert_same_index(prediction)
        time_s = ground_truth.time_seconds
        converter = LocalEnuConverter(float(ground_truth.lat[0]), float(ground_truth.lon[0]))
        gt_x, gt_y = converter.to_local_xy(ground_truth.lat, ground_truth.lon)
        pred_x, pred_y = converter.to_local_xy(prediction.lat, prediction.lon)
        gt_x, gt_y = _fill_enu_by_time(time_s, gt_x, gt_y, ground_truth.anomaly_mask)
        pred_mask = prediction.anomaly_mask | prediction.unscored_mask
        pred_x, pred_y = _fill_enu_by_time(time_s, pred_x, pred_y, pred_mask)
        return gt_x, gt_y, pred_x, pred_y

    @staticmethod
    def pointwise_deviations_m(prediction: TrajectorySeries, ground_truth: TrajectorySeries) -> np.ndarray:
        """
        Расстояние $d_i$ в локальной ENU (м) между заполненными траекториями в каждой точке.
        Args:
            prediction: траектория с предсказаниями модели.
            ground_truth: эталонная траектория.

        Returns:
            np.ndarray: массив геодезических расстояний между точками.
        """
        gt_x, gt_y, pred_x, pred_y = GeospatialMetrics.filled_enus_m(prediction, ground_truth)
        return np.hypot(pred_x - gt_x, pred_y - gt_y)

    @staticmethod
    def rmse_m(deviations: np.ndarray) -> float:
        """RMSE по всем точкам выборки, м; NaN для пустой выборки."""
        values = np.asarray(deviations, dtype=np.float64)
        if values.size == 0:
            return float("nan")
        return float(np.sqrt(np.mean(np.square(values))))

    @staticmethod
    def distance_loss(prediction: TrajectorySeries, ground_truth: TrajectorySeries) -> float:
        """
        Абсолютный distance loss длин заполненных траекторий.
        Args:
            prediction: траектория с предсказаниями модели.
            ground_truth: эталонная траектория.

        Returns:
            float: значение distance loss.
        """
        gt_x, gt_y, pred_x, pred_y = GeospatialMetrics.filled_enus_m(prediction, ground_truth)
        length_truth = _path_length_xy(gt_x, gt_y)
        length_prediction = _path_length_xy(pred_x, pred_y)
        loss = abs(length_prediction - length_truth)
        return loss

    @staticmethod
    def reference_path_length_m(ground_truth: TrajectorySeries) -> float:
        """
        Длина заполненной эталонной траектории (для сравнения в экспериментах).
        Args:
            ground_truth: эталонная траектория.

        Returns:
            float: длина заполненной эталонной траектории.
        """
        time_s = ground_truth.time_seconds
        converter = LocalEnuConverter(float(ground_truth.lat[0]), float(ground_truth.lon[0]))
        x_m, y_m = converter.to_local_xy(ground_truth.lat, ground_truth.lon)
        x_m, y_m = _fill_enu_by_time(time_s, x_m, y_m, ground_truth.anomaly_mask)
        return _path_length_xy(x_m, y_m)

    @staticmethod
    def prediction_path_length_m(prediction: TrajectorySeries) -> float:
        """
        Длина заполненной траектории prediction.
        Args:
            prediction: траектория с предсказаниями модели.

        Returns:
            float: длина заполненной траектории prediction.
        """
        time_s = prediction.time_seconds
        converter = LocalEnuConverter(float(prediction.lat[0]), float(prediction.lon[0]))
        x_m, y_m = converter.to_local_xy(prediction.lat, prediction.lon)
        x_m, y_m = _fill_enu_by_time(time_s, x_m, y_m, prediction.anomaly_mask | prediction.unscored_mask)
        return _path_length_xy(x_m, y_m)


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
    metrics = GeospatialMetrics.compute(prediction, ground_truth)
    print("Геопространственные метрики (демо-трек):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.2f}" if math.isfinite(value) else f"  {name}: —")
    plot_track_maps(prediction, ground_truth)
    plt.show()
