"""Фильтры состояния как оценки аномальности: робастные фильтры Калмана, переключаемый фильтр, фильтр частиц."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from app.anomaly_research.data import Track

TIME_GAP_S = 180.0
WEIGHTINGS = ("plain", "gate", "imq", "student")
INIT_SPEED_MAX_MPS = 50.0


def kalman_scores(
    track: Track,
    sigma_acc: float = 0.03,
    sigma_meas: float = 5.0,
    weighting: str = "plain",
    scale: float = 13.8,
    velocity_sd_cap: float = math.inf,
    loglike: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Квадрат нормированной инновации фильтра постоянной скорости с выбранным правилом веса измерения.

    Правила: ``plain`` — обычное обновление; ``gate`` — точка с оценкой выше ``scale`` состояние не обновляет;
    ``imq`` — вес $(1+s/c^2)^{-1/2}$, шум измерения делится на квадрат веса (фильтр WoLF, обобщённый Байес);
    ``student`` — вес $(\\nu+2)/(\\nu+s)$, шум измерения делится на вес (приближение фильтра Стьюдента).
    После разрыва по времени больше 180 с фильтр начинается заново по двум точкам; перезапуска после серии
    отвергнутых точек нет.

    Args:
        track: Ряд судна.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        weighting: Правило веса из ``WEIGHTINGS``.
        scale: Порог для ``gate``, $c^2$ для ``imq``, число степеней свободы $\\nu$ для ``student``.
        velocity_sd_cap: Верхняя граница стандартного отклонения скорости в прогнозе, м/с: ограничивает рост
            неопределённости положения конусом достижимости.
        loglike: Массив длины ряда, в который записывается логарифм плотности инновации точки
            (правдоподобие точки при прогнозе фильтра); ``None`` — не считать.

    Returns:
        Оценки аномальности (N,), NaN — точка без оценки.

    Raises:
        ValueError: Неизвестное правило веса.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Правило веса — одно из {WEIGHTINGS}.")
    xs, ys, times = track.x_m.tolist(), track.y_m.tolist(), track.time_s.tolist()
    acc_var, meas_var = sigma_acc**2, sigma_meas**2
    velocity_var_cap = velocity_sd_cap**2
    scores = np.full(len(times), np.nan)
    phase = 0
    prev_time = first_time = first_x = first_y = 0.0
    pos_x = pos_y = vel_x = vel_y = p11 = p12 = p22 = 0.0
    for index, moment in enumerate(times):
        if index and moment <= prev_time:
            continue
        if index == 0 or moment - prev_time > TIME_GAP_S:
            phase = 0
        if phase == 0:
            first_time, first_x, first_y = moment, xs[index], ys[index]
            phase, prev_time = 1, moment
            continue
        if phase == 1:
            dt = moment - first_time
            pos_x, pos_y = xs[index], ys[index]
            vel_x, vel_y = (pos_x - first_x) / dt, (pos_y - first_y) / dt
            if vel_x * vel_x + vel_y * vel_y > INIT_SPEED_MAX_MPS**2:
                # Пара точек с недостижимой скоростью фильтр не начинает: началом становится текущая точка.
                first_time, first_x, first_y, prev_time = moment, pos_x, pos_y, moment
                continue
            p11, p12, p22 = meas_var, meas_var / dt, 2.0 * meas_var / dt**2
            if p22 > velocity_var_cap:
                p12, p22 = p12 * math.sqrt(velocity_var_cap / p22), velocity_var_cap
            phase, prev_time = 2, moment
            continue
        dt = moment - prev_time
        pos_x += dt * vel_x
        pos_y += dt * vel_y
        p11, p12, p22 = (
            p11 + 2.0 * dt * p12 + dt * dt * p22 + acc_var * dt**4 / 4.0,
            p12 + dt * p22 + acc_var * dt**3 / 2.0,
            p22 + acc_var * dt * dt,
        )
        if p22 > velocity_var_cap:
            p12, p22 = p12 * math.sqrt(velocity_var_cap / p22), velocity_var_cap
        inn_x, inn_y = xs[index] - pos_x, ys[index] - pos_y
        nis = (inn_x * inn_x + inn_y * inn_y) / (p11 + meas_var)
        scores[index] = nis
        if loglike is not None:
            loglike[index] = -math.log(2.0 * math.pi * (p11 + meas_var)) - 0.5 * nis
        if weighting == "plain":
            noise = meas_var
        elif weighting == "gate":
            noise = meas_var if nis <= scale else math.inf
        elif weighting == "imq":
            noise = meas_var * (1.0 + nis / scale)
        else:
            noise = meas_var * (scale + nis) / (scale + 2.0)
        if noise != math.inf:
            inn_var = p11 + noise
            gain_pos, gain_vel = p11 / inn_var, p12 / inn_var
            pos_x += gain_pos * inn_x
            vel_x += gain_vel * inn_x
            pos_y += gain_pos * inn_y
            vel_y += gain_vel * inn_y
            p11, p12, p22 = p11 * (1.0 - gain_pos), p12 * (1.0 - gain_pos), p22 - gain_vel * p12
        prev_time = moment
    return scores


def switching_kalman_scores(
    track: Track,
    sigma_acc: float = 0.03,
    sigma_meas: float = 5.0,
    enter_probability: float = 1e-3,
    exit_probability: float = 1e-2,
    anomaly_radius_m: float = 100_000.0,
    velocity_sd_cap: float = 5.0,
) -> np.ndarray:
    """Переключаемый фильтр Калмана: скрытый режим датчика «исправен / аномалия» с липкими переходами.

    В режиме «исправен» измерение — положение с шумом ``sigma_meas``; в режиме «аномалия» — точка, равномерно
    распределённая в круге радиуса ``anomaly_radius_m`` (о состоянии не говорит); стандартное отклонение
    положения в прогнозе ограничено четвертью этого радиуса. Апостериорная вероятность
    аномалии — оценка аномальности; состояние обновляется точкой, если эта вероятность меньше 0.5.
    Рост неопределённости скорости ограничен ``velocity_sd_cap``.

    Args:
        track: Ряд судна.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        enter_probability: Вероятность перехода «исправен → аномалия» за шаг.
        exit_probability: Вероятность перехода «аномалия → исправен» за шаг.
        anomaly_radius_m: Радиус области аномальных положений, м.
        velocity_sd_cap: Верхняя граница стандартного отклонения скорости в прогнозе, м/с.

    Returns:
        Вероятности аномалии (N,), NaN — точка без оценки.
    """
    xs, ys, times = track.x_m.tolist(), track.y_m.tolist(), track.time_s.tolist()
    acc_var, meas_var = sigma_acc**2, sigma_meas**2
    velocity_var_cap = velocity_sd_cap**2
    anomaly_density = 1.0 / (math.pi * anomaly_radius_m**2)
    position_var_cap = (anomaly_radius_m / 4.0) ** 2
    scores = np.full(len(times), np.nan)
    phase = 0
    prob_anomaly = enter_probability
    prev_time = first_time = first_x = first_y = 0.0
    pos_x = pos_y = vel_x = vel_y = p11 = p12 = p22 = 0.0
    for index, moment in enumerate(times):
        if index and moment <= prev_time:
            continue
        if index == 0 or moment - prev_time > TIME_GAP_S and prob_anomaly < 0.5:
            phase = 0
        if phase == 0:
            first_time, first_x, first_y = moment, xs[index], ys[index]
            phase, prev_time, prob_anomaly = 1, moment, enter_probability
            continue
        if phase == 1:
            dt = moment - first_time
            pos_x, pos_y = xs[index], ys[index]
            vel_x, vel_y = (pos_x - first_x) / dt, (pos_y - first_y) / dt
            if vel_x * vel_x + vel_y * vel_y > INIT_SPEED_MAX_MPS**2:
                # Пара точек с недостижимой скоростью фильтр не начинает: началом становится текущая точка.
                first_time, first_x, first_y, prev_time = moment, pos_x, pos_y, moment
                continue
            p11, p12, p22 = meas_var, meas_var / dt, 2.0 * meas_var / dt**2
            if p22 > velocity_var_cap:
                p12, p22 = p12 * math.sqrt(velocity_var_cap / p22), velocity_var_cap
            phase, prev_time = 2, moment
            continue
        dt = moment - prev_time
        pos_x += dt * vel_x
        pos_y += dt * vel_y
        p11, p12, p22 = (
            p11 + 2.0 * dt * p12 + dt * dt * p22 + acc_var * dt**4 / 4.0,
            p12 + dt * p22 + acc_var * dt**3 / 2.0,
            p22 + acc_var * dt * dt,
        )
        if p22 > velocity_var_cap:
            p12, p22 = p12 * math.sqrt(velocity_var_cap / p22), velocity_var_cap
        if p11 > position_var_cap:
            # Неопределённость положения не шире области аномалий: иначе после длинного эпизода исправный
            # режим всегда менее правдоподобен, чем аномалия, и фильтр не возвращается.
            p12, p11 = p12 * math.sqrt(position_var_cap / p11), position_var_cap
        inn_x, inn_y = xs[index] - pos_x, ys[index] - pos_y
        inn_var = p11 + meas_var
        nis = (inn_x * inn_x + inn_y * inn_y) / inn_var
        normal_density = math.exp(-0.5 * min(nis, 1400.0)) / (2.0 * math.pi * inn_var)
        prior = prob_anomaly * (1.0 - exit_probability) + (1.0 - prob_anomaly) * enter_probability
        evidence = prior * anomaly_density + (1.0 - prior) * normal_density
        prob_anomaly = prior * anomaly_density / evidence if evidence > 0.0 else 1.0
        scores[index] = prob_anomaly
        if prob_anomaly < 0.5:
            # Жёсткое решение: мягкое обновление с весом сдвигает состояние на долю огромной инновации.
            gain_pos, gain_vel = p11 / inn_var, p12 / inn_var
            pos_x += gain_pos * inn_x
            vel_x += gain_vel * inn_x
            pos_y += gain_pos * inn_y
            vel_y += gain_vel * inn_y
            p11, p12, p22 = p11 * (1.0 - gain_pos), p12 * (1.0 - gain_pos), p22 - gain_vel * p12
        prev_time = moment
    return scores


def particle_filter_scores(
    track: Track,
    n_particles: int = 200,
    sigma_acc: float = 0.05,
    sigma_meas: float = 10.0,
    enter_probability: float = 1e-3,
    exit_probability: float = 1e-2,
    anomaly_radius_m: float = 100_000.0,
    speed_cap_mps: float = 15.0,
    seed: int = 0,
) -> np.ndarray:
    """Фильтр частиц с режимом датчика: частица — положение, скорость и режим «исправен / аномалия».

    Скорость частицы — случайное блуждание с ограничением модуля ``speed_cap_mps``; режим — марковская цепь.
    Правдоподобие в исправном режиме — нормальное с ``sigma_meas``, в аномальном — равномерное в круге
    ``anomaly_radius_m``. Частица в аномальном режиме положение не уточняет и запоминает последнее доверенное
    положение; при переходе «аномалия → исправен» она ставится в измеренную точку, а её правдоподобие —
    равномерное в круге достижимости от последнего доверенного положения (ноль вне круга): без такого
    предложения облако частиц после длинного эпизода не накрывает измерение. Оценка аномальности —
    апостериорная доля веса частиц аномального режима.

    Args:
        track: Ряд судна.
        n_particles: Число частиц.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        enter_probability: Вероятность перехода «исправен → аномалия» за шаг.
        exit_probability: Вероятность перехода «аномалия → исправен» за шаг.
        anomaly_radius_m: Радиус области аномальных положений, м.
        speed_cap_mps: Наибольший модуль скорости частицы, м/с.
        seed: Начальное значение генератора случайных чисел.

    Returns:
        Вероятности аномалии (N,), NaN — точка без оценки.
    """
    rng = np.random.default_rng(seed)
    xy = np.column_stack([track.x_m, track.y_m])
    time_s = track.time_s
    scores = np.full(len(track), np.nan)
    anomaly_density = 1.0 / (math.pi * anomaly_radius_m**2)
    norm = 1.0 / (2.0 * math.pi * sigma_meas**2)
    pos = vel = mode = trusted_pos = trusted_time = None
    prev_time = 0.0
    for index in range(len(track)):
        moment = time_s[index]
        if index and moment <= prev_time:
            continue
        if pos is None:
            pos = xy[index] + rng.normal(0.0, sigma_meas, (n_particles, 2))
            vel = rng.normal(0.0, speed_cap_mps / 3.0, (n_particles, 2))
            mode = np.zeros(n_particles, dtype=bool)
            trusted_pos, trusted_time = pos.copy(), np.full(n_particles, moment)
            prev_time = moment
            continue
        dt = moment - prev_time
        vel = vel + rng.normal(0.0, sigma_acc * dt, (n_particles, 2))
        speed = np.hypot(vel[:, 0], vel[:, 1])
        vel *= np.minimum(1.0, speed_cap_mps / np.maximum(speed, 1e-9))[:, None]
        pos = pos + vel * dt
        flip = rng.random(n_particles)
        returned = mode & (flip < exit_probability)
        entered = ~mode & (flip < enter_probability)  # pylint: disable=invalid-unary-operand-type
        mode = (mode & ~returned) | entered
        squared = np.sum((xy[index] - pos) ** 2, axis=1)
        weight = np.where(mode, anomaly_density, norm * np.exp(-0.5 * squared / sigma_meas**2))
        if returned.any():
            reach = speed_cap_mps * (moment - trusted_time[returned]) + 3.0 * sigma_meas
            offset = np.hypot(*(xy[index] - trusted_pos[returned]).T)
            weight[returned] = np.where(offset <= reach, 1.0 / (math.pi * reach**2), 0.0)
            pos[returned] = xy[index] + rng.normal(0.0, sigma_meas, (int(returned.sum()), 2))
        total = weight.sum()
        if total <= 0.0:
            scores[index] = 1.0
            mode = np.ones(n_particles, dtype=bool)
            prev_time = moment
            continue
        weight /= total
        scores[index] = float(weight[mode].sum())
        normal = ~mode
        trusted_pos[normal], trusted_time[normal] = pos[normal], moment
        # Систематическая перевыборка на каждом шаге.
        picks = np.searchsorted(np.cumsum(weight), (rng.random() + np.arange(n_particles)) / n_particles)
        picks = np.minimum(picks, n_particles - 1)
        pos, vel, mode = pos[picks], vel[picks], mode[picks]
        trusted_pos, trusted_time = trusted_pos[picks], trusted_time[picks]
        prev_time = moment
    return scores


def hampel_scores(track: Track, half_window_s: float = 150.0, max_points: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Фильтр Хэмпела с задержкой: отклонение точки от медианы окна вокруг неё в единицах робастного разброса.

    Окно — до ``max_points`` точек с каждой стороны не дальше ``half_window_s`` по времени; решение известно
    в момент последней точки окна.

    Args:
        track: Ряд судна.
        half_window_s: Половина окна по времени, с.
        max_points: Наибольшее число точек с каждой стороны.

    Returns:
        Оценки аномальности (N,) и моменты решения, с.
    """
    count = len(track)
    offsets = np.arange(-max_points, max_points + 1)
    index = np.clip(np.arange(count)[:, None] + offsets[None, :], 0, count - 1)
    inside = np.abs(track.time_s[index] - track.time_s[:, None]) <= half_window_s
    window_x = np.where(inside, track.x_m[index], np.nan)
    window_y = np.where(inside, track.y_m[index], np.nan)
    median_x, median_y = np.nanmedian(window_x, axis=1), np.nanmedian(window_y, axis=1)
    radial = np.hypot(window_x - median_x[:, None], window_y - median_y[:, None])
    spread = 1.4826 * np.nanmedian(radial, axis=1)
    scores = np.hypot(track.x_m - median_x, track.y_m - median_y) / np.maximum(spread, 1.0)
    decided = np.nanmax(np.where(inside, track.time_s[index], np.nan), axis=1)
    return scores, decided


class _ConstantVelocityFilter:
    """Фильтр Калмана постоянной скорости с одинаковой дисперсией по осям (скалярные блоки ковариации)."""

    def __init__(self, acc_var: float, meas_var: float, velocity_var_cap: float) -> None:
        self.acc_var, self.meas_var, self.velocity_var_cap = acc_var, meas_var, velocity_var_cap
        self.init_speed_max = INIT_SPEED_MAX_MPS
        # Нормированная невязка последней точки, прошедшей прогноз (NaN — прогноза не было).
        self.z_x = self.z_y = math.nan
        self.points = 0
        self.time = self.pos_x = self.pos_y = self.vel_x = self.vel_y = 0.0
        self.p11 = self.p12 = self.p22 = 0.0

    def start(self, moment: float, x_m: float, y_m: float) -> None:
        """Начинает фильтр с одной точки: скорость неизвестна."""
        self.points, self.time, self.pos_x, self.pos_y = 1, moment, x_m, y_m

    def step(self, moment: float, x_m: float, y_m: float, tau: float) -> bool:
        """Обрабатывает точку: возвращает ``True``, если точка согласована с фильтром и принята.

        Вторая точка задаёт скорость (при скорости выше ``init_speed_max`` — отказ). Отвергнутая точка
        состояние не меняет: прогноз продолжается.
        """
        dt = moment - self.time
        if dt <= 0.0:
            return True
        if self.points == 1:
            vel_x, vel_y = (x_m - self.pos_x) / dt, (y_m - self.pos_y) / dt
            if vel_x * vel_x + vel_y * vel_y > self.init_speed_max**2:
                return False
            self.vel_x, self.vel_y, self.pos_x, self.pos_y, self.time, self.points = vel_x, vel_y, x_m, y_m, moment, 2
            self.p11, self.p12, self.p22 = self.meas_var, self.meas_var / dt, 2.0 * self.meas_var / dt**2
            self._cap()
            return True
        self.pos_x += dt * self.vel_x
        self.pos_y += dt * self.vel_y
        self.p11, self.p12, self.p22 = (
            self.p11 + 2.0 * dt * self.p12 + dt * dt * self.p22 + self.acc_var * dt**4 / 4.0,
            self.p12 + dt * self.p22 + self.acc_var * dt**3 / 2.0,
            self.p22 + self.acc_var * dt * dt,
        )
        self._cap()
        self.time = moment
        inn_x, inn_y = x_m - self.pos_x, y_m - self.pos_y
        inn_var = self.p11 + self.meas_var
        scale = math.sqrt(inn_var)
        self.z_x, self.z_y = inn_x / scale, inn_y / scale
        if (inn_x * inn_x + inn_y * inn_y) / inn_var > tau:
            return False
        gain_pos, gain_vel = self.p11 / inn_var, self.p12 / inn_var
        self.pos_x += gain_pos * inn_x
        self.vel_x += gain_vel * inn_x
        self.pos_y += gain_pos * inn_y
        self.vel_y += gain_vel * inn_y
        self.p11, self.p12, self.p22 = (
            self.p11 * (1.0 - gain_pos),
            self.p12 * (1.0 - gain_pos),
            self.p22 - gain_vel * self.p12,
        )
        self.points += 1
        return True

    def _cap(self) -> None:
        if self.p22 > self.velocity_var_cap:
            self.p12 *= math.sqrt(self.velocity_var_cap / self.p22)
            self.p22 = self.velocity_var_cap


def dual_kalman_detector(
    track: Track,
    sigma_acc: float = 0.03,
    sigma_meas: float = 5.0,
    tau: float = 13.8,
    confirm_points: int = 6,
    speed_limit_mps: float = 25.0,
    margin_m: float = 100.0,
    velocity_sd_cap: float = 5.0,
    max_confirm_s: float = 300.0,
    switch_points: int = 0,
    switch_travel_m: float = 200.0,
    reacquire_travel_m: float = 0.0,
    lost_after_s: float = 60.0,
    water: Optional[np.ndarray] = None,
    candidate_water_share: float = 0.0,
    start_speed_limit_mps: Optional[float] = None,
    innovations: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Два фильтра Калмана: доверенный и кандидатный с подтверждением повторного захвата.

    Доверенный фильтр отвергает точку с оценкой выше ``tau`` и продолжает прогноз. Отвергнутые точки ведёт
    кандидатный фильтр (начинается заново на каждой точке, не согласованной с ним). Кандидат становится
    доверенным, когда принял ``confirm_points`` точек подряд и его положение достижимо от последней принятой
    доверенной точки со скоростью не выше ``speed_limit_mps``; точки кандидата не старше ``max_confirm_s``
    задним числом становятся штатными (задержка решения ограничена).

    Смена доверенного состояния (при ``switch_points`` > 0): недостижимый кандидат становится доверенным, если
    принял ``switch_points`` точек подряд и прошёл от своего начала не меньше ``switch_travel_m`` — выход из
    ошибочного захвата аномального участка, в том числе в начале ряда.

    Args:
        track: Ряд судна.
        sigma_acc: Стандартное отклонение ускорения, м/с².
        sigma_meas: Стандартное отклонение шума измерения, м.
        tau: Порог оценки для обоих фильтров.
        confirm_points: Число подряд принятых точек кандидата для повторного захвата.
        speed_limit_mps: Предел скорости для проверки достижимости, м/с.
        margin_m: Допуск на шум положения, м.
        velocity_sd_cap: Верхняя граница стандартного отклонения скорости в прогнозе, м/с.
        max_confirm_s: Наибольший возраст точки кандидата, которая становится штатной задним числом, с.
        switch_points: Число подряд принятых точек недостижимого кандидата для смены доверенного состояния;
            0 — смена выключена.
        switch_travel_m: Наименьшее смещение кандидата от его начала для смены, м.
        reacquire_travel_m: Наименьшее смещение достижимого кандидата от его начала для повторного захвата,
            если доверенная точка старше ``lost_after_s``; 0 — без требования. Неподвижный участок после
            эпизода аномалии тогда остаётся аномалией, пока судно не пойдёт.
        lost_after_s: Возраст доверенной точки, с которого действует ``reacquire_travel_m``, с.
        water: Признак «в воде» по точкам; ``None`` — признак не используется.
        candidate_water_share: Наименьшая доля точек кандидата в воде для повторного захвата и смены
            доверенного состояния (вода на уровне кандидата, а не точки); 0 — без требования.
        start_speed_limit_mps: Достоверный старт кандидата: скорость по двум стартовым точкам не выше этого
            предела, м/с, и третья точка согласована с прогнозом; иначе первая стартовая точка отбрасывается,
            и старт повторяется со второй. ``None`` — прежнее правило (предел ``INIT_SPEED_MAX_MPS``, при
            отказе третьей точки кандидат начинается с неё).
        innovations: Массив (N, 2) для записи нормированных невязок доверенного фильтра (невязка, делённая на
            корень из её дисперсии, по осям); точки, не прошедшие прогноз доверенного фильтра, — NaN.
            ``None`` — невязки не записываются.

    Returns:
        Маска точек, отнесённых к аномалии, и моменты решения по точкам, с.
    """
    xs, ys, times = track.x_m.tolist(), track.y_m.tolist(), track.time_s.tolist()
    arguments = (sigma_acc**2, sigma_meas**2, velocity_sd_cap**2)
    if innovations is not None:
        innovations[:] = np.nan
    rejected = np.zeros(len(times), dtype=bool)
    decided = track.time_s.copy()
    trusted = _ConstantVelocityFilter(*arguments)
    candidate = _ConstantVelocityFilter(*arguments)
    verified_start = start_speed_limit_mps is not None
    if verified_start:
        candidate.init_speed_max = start_speed_limit_mps
    candidate_start = 0
    anchor = None
    use_water = water is not None and candidate_water_share > 0.0
    water_before = np.concatenate(([0], np.cumsum(water))).tolist() if use_water else []
    for index, moment in enumerate(times):
        x_m, y_m = xs[index], ys[index]
        if anchor is None:
            # До первого подтверждения доверенного состояния все точки ведёт кандидат.
            accepted = False
        elif moment - anchor[2] > TIME_GAP_S:
            # После долгого отсутствия принятых точек прогноз скорости не имеет смысла: остаётся достижимость.
            accepted = False
        else:
            accepted = trusted.step(moment, x_m, y_m, tau)
            if innovations is not None and trusted.points > 2:
                innovations[index, 0], innovations[index, 1] = trusted.z_x, trusted.z_y
        if accepted:
            anchor = (x_m, y_m, moment)
            candidate.points = 0
            continue
        rejected[index] = True
        if candidate.points == 0:
            candidate.start(moment, x_m, y_m)
            candidate_start = index
            continue
        retry_from = index - 1 if verified_start and candidate.points == 2 else -1
        if not candidate.step(moment, x_m, y_m, tau):
            if retry_from > candidate_start:
                # Третья точка не согласована со стартовой парой: первая точка пары отбрасывается, старт
                # повторяется со второй точки и текущей.
                candidate.start(times[retry_from], xs[retry_from], ys[retry_from])
                candidate_start = retry_from
                if candidate.step(moment, x_m, y_m, tau):
                    continue
            candidate.start(moment, x_m, y_m)
            candidate_start = index
            continue
        if candidate.points < confirm_points:
            continue
        if use_water:
            in_water = water_before[index + 1] - water_before[candidate_start]
            if in_water < candidate_water_share * (index + 1 - candidate_start):
                continue
        if anchor is not None:
            reach = speed_limit_mps * (moment - anchor[2]) + margin_m
            if (x_m - anchor[0]) ** 2 + (y_m - anchor[1]) ** 2 > reach * reach:
                travel_sq = (x_m - xs[candidate_start]) ** 2 + (y_m - ys[candidate_start]) ** 2
                if not 0 < switch_points <= candidate.points or travel_sq < switch_travel_m**2:
                    continue
            elif reacquire_travel_m > 0.0 and moment - anchor[2] > lost_after_s:
                travel_sq = (x_m - xs[candidate_start]) ** 2 + (y_m - ys[candidate_start]) ** 2
                if travel_sq < reacquire_travel_m**2:
                    continue
        first = candidate_start
        while times[first] < moment - max_confirm_s:
            first += 1
        rejected[first : index + 1] = False
        decided[first : index + 1] = moment
        trusted, candidate = candidate, _ConstantVelocityFilter(*arguments)
        candidate.init_speed_max = trusted.init_speed_max
        anchor = (x_m, y_m, moment)
    return rejected, decided


def shore_tolerant_water_mask(
    track: Track, rejected: np.ndarray, slow_speed_mps: float = 1.5, radius_m: float = 300.0, lag_points: int = 6
) -> np.ndarray:
    """Фильтр воды с допуском у берега поверх кинематического детектора.

    Точка — аномалия, если её отверг детектор или она вне воды. Исключение (допуск у берега): принятая детектором
    точка вне воды остаётся штатной, если судно идёт медленно (скорость по смещению за ``lag_points`` точек не
    выше ``slow_speed_mps``) и точка не дальше ``radius_m`` от последней принятой точки в воде — причал и
    стоянка у берега лежат у границы полигона воды.

    Args:
        track: Ряд судна.
        rejected: Маска точек, отвергнутых кинематическим детектором.
        slow_speed_mps: Наибольшая скорость для допуска, м/с.
        radius_m: Наибольшее удаление от последней принятой точки в воде, м.
        lag_points: Число точек назад для оценки скорости.

    Returns:
        Маска точек, отнесённых к аномалии.
    """
    index = np.arange(len(track))
    reference = np.maximum.accumulate(np.where(~rejected & track.water, index, -1))
    has_reference = reference >= 0
    reference = np.where(has_reference, reference, 0)
    offset = np.hypot(track.x_m - track.x_m[reference], track.y_m - track.y_m[reference])
    earlier = np.maximum(index - lag_points, 0)
    elapsed = track.time_s - track.time_s[earlier]
    travel = np.hypot(track.x_m - track.x_m[earlier], track.y_m - track.y_m[earlier])
    slow = travel <= slow_speed_mps * np.maximum(elapsed, 1.0)
    tolerated = ~rejected & ~track.water & has_reference & slow & (offset <= radius_m)
    return rejected | (~track.water & ~tolerated)
