"""Обнаружение смены режима: CUSUM, байесовское онлайн-обнаружение (BOCPD), скрытая марковская модель."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp  # pylint: disable=no-name-in-module
from sklearn.mixture import GaussianMixture


def cusum_scores(values: np.ndarray, drift: float, cap: float = np.inf) -> np.ndarray:
    """Односторонняя накопленная сумма $g_i=\\min(\\max(0,\\,g_{i-1}+z_i-k),\\,c)$.

    Args:
        values: Ряд $z_i$; NaN считается нулевым вкладом (сумма убывает на ``drift``).
        drift: Снос $k$.
        cap: Верхняя граница $c$: ограничивает время возврата после длинного эпизода.

    Returns:
        Накопленные суммы (N,).
    """
    increments = (np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0) - drift).tolist()
    result = np.empty(len(increments))
    total = 0.0
    for index, increment in enumerate(increments):
        total += increment
        if total < 0.0:
            total = 0.0
        elif total > cap:
            total = cap
        result[index] = total
    return result


def bocpd_short_run_scores(
    values: np.ndarray, hazard: float = 1.0 / 200.0, short_run: int = 20, max_run: int = 300
) -> np.ndarray:
    """BOCPD с нормальной моделью неизвестных среднего и дисперсии: апостериорная масса коротких серий.

    Оценка аномальности — вероятность того, что текущая серия короче ``short_run`` точек: она велика сразу
    после смены режима и держится, пока режимы сменяются часто.

    Args:
        values: Одномерный ряд (например, логарифм скорости); NaN заменяется предыдущим значением.
        hazard: Априорная вероятность смены режима на шаге.
        short_run: Длина серии, до которой серия считается короткой, точки.
        max_run: Наибольшая отслеживаемая длина серии (старшие гипотезы объединяются).

    Returns:
        Оценки (N,).
    """
    series = np.asarray(values, dtype=np.float64).copy()
    for index in np.flatnonzero(~np.isfinite(series)):
        series[index] = series[index - 1] if index else 0.0
    mu0, kappa0, alpha0, beta0 = 0.0, 0.1, 1.0, 1.0
    log_h, log_1mh = np.log(hazard), np.log1p(-hazard)
    log_run = np.array([0.0])
    mu, kappa, alpha, beta = np.array([mu0]), np.array([kappa0]), np.array([alpha0]), np.array([beta0])
    scores = np.empty(series.size)
    for index, value in enumerate(series.tolist()):
        scale_sq = beta * (kappa + 1.0) / (alpha * kappa)
        degrees = 2.0 * alpha
        log_pred = (
            gammaln((degrees + 1.0) / 2.0)
            - gammaln(degrees / 2.0)
            - 0.5 * np.log(degrees * np.pi * scale_sq)
            - (degrees + 1.0) / 2.0 * np.log1p((value - mu) ** 2 / (degrees * scale_sq))
        )
        joint = log_run + log_pred
        growth = joint + log_1mh
        change = logsumexp(joint + log_h)
        log_run = np.concatenate(([change], growth))
        new_mu = (kappa * mu + value) / (kappa + 1.0)
        new_beta = beta + kappa * (value - mu) ** 2 / (2.0 * (kappa + 1.0))
        mu = np.concatenate(([mu0], new_mu))
        beta = np.concatenate(([beta0], new_beta))
        kappa = np.concatenate(([kappa0], kappa + 1.0))
        alpha = np.concatenate(([alpha0], alpha + 0.5))
        if log_run.size > max_run:
            log_run[max_run - 1] = np.logaddexp(log_run[max_run - 1], log_run[max_run])
            log_run, mu, kappa, alpha, beta = (
                log_run[:max_run],
                mu[:max_run],
                kappa[:max_run],
                alpha[:max_run],
                beta[:max_run],
            )
        log_run -= logsumexp(log_run)
        scores[index] = float(np.exp(logsumexp(log_run[:short_run])))
    return scores


class SupervisedHmm:
    """Скрытая марковская модель с двумя режимами (штатный ход, аномалия), оценённая по разметке.

    Плотности признаков в режимах — смеси нормальных распределений; матрица переходов — по частотам переходов
    разметки. Оценка аномальности — вероятность режима аномалии по наблюдениям до точки (прямой фильтр) или
    до точки через ``lag`` шагов (сглаживание с фиксированным запаздыванием).
    """

    def __init__(self, n_components: int = 4, seed: int = 0) -> None:
        self.n_components = n_components
        self.seed = seed
        self.mixtures: list[GaussianMixture] = []
        self.log_transition = np.zeros((2, 2))
        self.log_start = np.zeros(2)

    def fit(self, parts: list[tuple[np.ndarray, np.ndarray]], max_points: int = 100_000) -> "SupervisedHmm":
        """Оценивает плотности и переходы по размеченным рядам.

        Args:
            parts: По рядам — признаки (N, F) и маска эталонных аномалий.
            max_points: Наибольшее число точек одного режима одного ряда в оценке плотности.

        Returns:
            Обученная модель.
        """
        rng = np.random.default_rng(self.seed)
        counts = np.ones((2, 2))
        samples: list[list[np.ndarray]] = [[], []]
        for features, truth in parts:
            labels = truth.astype(np.int64)
            np.add.at(counts, (labels[:-1], labels[1:]), 1.0)
            for state in (0, 1):
                rows = np.flatnonzero(labels == state)
                if rows.size > max_points:
                    rows = rng.choice(rows, max_points, replace=False)
                samples[state].append(features[rows])
        # Доли режимов в переходах уравниваются по строкам; начальное распределение — равномерное.
        self.log_transition = np.log(counts / counts.sum(axis=1, keepdims=True))
        self.log_start = np.log(np.array([0.5, 0.5]))
        self.mixtures = [
            GaussianMixture(self.n_components, covariance_type="full", reg_covar=1e-3, random_state=self.seed).fit(
                np.concatenate(samples[state])
            )
            for state in (0, 1)
        ]
        return self

    def scores(self, features: np.ndarray, lag: int = 0) -> np.ndarray:
        """Вероятность режима аномалии по точкам ряда.

        Args:
            features: Признаки (N, F).
            lag: Запаздывание сглаживания, точки; 0 — прямой фильтр.

        Returns:
            Вероятности (N,).
        """
        log_like = np.column_stack([mixture.score_samples(features) for mixture in self.mixtures])
        count = log_like.shape[0]
        transition = np.exp(self.log_transition)
        alpha = np.empty((count, 2))
        current = np.exp(self.log_start)
        shifted = np.exp(log_like - log_like.max(axis=1, keepdims=True))
        for index in range(count):
            current = (current @ transition if index else current) * shifted[index]
            current = current / current.sum()
            alpha[index] = current
        if lag <= 0:
            return alpha[:, 1]
        # Сглаживание с запаздыванием: обратный проход длиной lag от каждой точки, векторно по точкам.
        beta = np.ones((count, 2))
        for step in range(lag, 0, -1):
            emission = np.ones((count, 2))
            emission[: count - step] = shifted[step:]
            reachable = np.zeros(count, dtype=bool)
            reachable[: count - step] = True
            updated = (emission * beta) @ transition.T
            updated /= updated.sum(axis=1, keepdims=True)
            beta = np.where(reachable[:, None], updated, beta)
        posterior = alpha * beta
        return posterior[:, 1] / posterior.sum(axis=1)
