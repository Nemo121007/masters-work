"""Глубокое обучение на CPU: причинные модели разметки ряда (GRU, TCN, трансформер) и модель прогноза шага."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn

from app.anomaly_research.data import Track

ARCHITECTURES = ("gru", "tcn", "transformer")
DELAY_POINTS = 20
MAX_DECISION_LAG_S = 300.0
STEP_SCALE_M = 10.0
N_KINEMATIC_INPUTS = 6
ATTENTION_WINDOW = 128
INFERENCE_BLOCK = {"gru": 50_000, "tcn": 50_000, "transformer": 1024}
INFERENCE_WARMUP = 512


def signed_log(values: np.ndarray, scale: float) -> np.ndarray:
    """Знаковый логарифм $\\mathrm{sign}(v)\\ln(1+|v|/c)$: сжимает шаги от метров до тысяч километров."""
    return np.sign(values) * np.log1p(np.abs(values) / scale)


def make_inputs(track: Track, sensors: bool) -> np.ndarray:
    """Входы модели по точкам: шаг от предыдущей точки, время, скорость, повтор, пропуски; датчики — по выбору.

    Args:
        track: Ряд судна.
        sensors: Добавлять число спутников и признак воды.

    Returns:
        Массив (N, 6) или (N, 8), ``np.float32``.
    """
    dt = np.diff(track.time_s, prepend=track.time_s[0])
    step_x = np.diff(track.x_m, prepend=track.x_m[0])
    step_y = np.diff(track.y_m, prepend=track.y_m[0])
    step = np.hypot(step_x, step_y)
    speed = np.where(dt > 0, step / np.where(dt > 0, dt, 1.0), 0.0)
    columns = [
        signed_log(step_x, STEP_SCALE_M),
        signed_log(step_y, STEP_SCALE_M),
        np.log1p(dt) / 3.0,
        np.log1p(speed) / 3.0,
        (step == 0.0).astype(np.float64),
        np.log1p(track.missing_before) / 3.0,
    ]
    if sensors:
        columns += [np.nan_to_num(track.sat, nan=0.0) / 20.0, track.water.astype(np.float64)]
    return np.column_stack(columns).astype(np.float32)


class _CausalConvBlock(nn.Module):
    """Блок причинной свёртки с расширением и остаточной связью."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Свёртка по прошлым точкам: вход дополняется слева."""
        return inputs + self.activation(self.conv(nn.functional.pad(inputs, (self.pad, 0))))


class SequenceModel(nn.Module):
    """Причинная модель последовательности с несколькими выходами на точку.

    Архитектуры: ``gru`` — однонаправленная GRU; ``tcn`` — причинные свёртки с расширением 1…32;
    ``transformer`` — кодировщик с причинной маской и окном внимания 128 точек.
    """

    def __init__(self, n_inputs: int, n_outputs: int, architecture: str = "gru", hidden: int = 64) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Архитектура — одна из {ARCHITECTURES}.")
        self.architecture = architecture
        self.embed = nn.Linear(n_inputs, hidden)
        if architecture == "gru":
            self.body = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        elif architecture == "tcn":
            self.body = nn.Sequential(*[_CausalConvBlock(hidden, 2**power) for power in range(6)])
        else:
            layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout=0.0, batch_first=True)
            self.body = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(hidden, n_outputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Выходы (B, T, n_outputs) по входам (B, T, n_inputs); выход точки зависит только от прошлого."""
        hidden = self.embed(inputs)
        if self.architecture == "gru":
            hidden, _ = self.body(hidden)
        elif self.architecture == "tcn":
            hidden = self.body(hidden.transpose(1, 2)).transpose(1, 2)
        else:
            length = hidden.shape[1]
            position = torch.arange(length, device=hidden.device)
            offset = position[None, :] - position[:, None]
            blocked = (offset > 0) | (offset < -ATTENTION_WINDOW)
            hidden = self.body(hidden, mask=blocked)
        return self.head(hidden)


def _chunks(length: int, chunk: int, rng: np.random.Generator) -> np.ndarray:
    """Начала отрезков длины ``chunk`` со случайным сдвигом сетки."""
    if length <= chunk:
        return np.array([0])
    return np.arange(int(rng.integers(0, chunk)), length - chunk, chunk)


def _rotate(batch: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Случайный поворот шагов отрезка: модель не должна зависеть от направления хода и масштаба осей."""
    angle = torch.tensor(rng.uniform(0.0, 2.0 * np.pi, batch.shape[0]), dtype=torch.float32)
    cos, sin = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    rotated = batch.clone()
    rotated[:, :, 0] = cos * batch[:, :, 0] - sin * batch[:, :, 1]
    rotated[:, :, 1] = sin * batch[:, :, 0] + cos * batch[:, :, 1]
    return rotated


def train_tagger(
    parts: list[tuple[np.ndarray, np.ndarray]],
    architecture: str = "gru",
    epochs: int = 6,
    chunk: int = 512,
    batch_size: int = 32,
    learning_rate: float = 2e-3,
    seed: int = 0,
    pretrained: Optional[SequenceModel] = None,
) -> SequenceModel:
    """Обучает модель разметки: два выхода на точку — решение без задержки и с задержкой ``DELAY_POINTS``.

    Выход с задержкой в точке $i$ предсказывает метку точки $i-20$: модель видит 20 точек после неё.
    Отрезки судов берутся поровну; шаги отрезка случайно поворачиваются.

    Args:
        parts: По обучающим рядам — входы (N, F) и маска эталонных аномалий.
        architecture: Архитектура из ``ARCHITECTURES``.
        epochs: Число эпох.
        chunk: Длина отрезка, точки.
        batch_size: Размер пакета, отрезки.
        learning_rate: Шаг обучения Adam.
        seed: Начальное значение генераторов.
        pretrained: Модель прогноза шага, веса тела которой берутся как начальные (предобучение).

    Returns:
        Обученная модель.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SequenceModel(parts[0][0].shape[1], 2, architecture)
    if pretrained is not None:
        model.embed.load_state_dict(pretrained.embed.state_dict())
        model.body.load_state_dict(pretrained.body.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    tensors = [(torch.from_numpy(inputs), torch.from_numpy(truth.astype(np.float32))) for inputs, truth in parts]
    per_epoch = max(len(_chunks(len(inputs), chunk, rng)) for inputs, _ in parts)
    for _ in range(epochs):
        picks = []
        for number, (inputs, _) in enumerate(parts):
            starts = _chunks(len(inputs), chunk, rng)
            picks += [(number, int(start)) for start in rng.choice(starts, per_epoch, replace=len(starts) < per_epoch)]
        order = rng.permutation(len(picks))
        for first in range(0, len(order), batch_size):
            batch = [picks[k] for k in order[first : first + batch_size]]
            inputs = torch.stack([tensors[number][0][start : start + chunk] for number, start in batch])
            labels = torch.stack([tensors[number][1][start : start + chunk] for number, start in batch])
            if inputs.shape[1] < chunk:
                continue
            logits = model(_rotate(inputs, rng))
            loss_now = loss_function(logits[:, :, 0], labels).mean()
            loss_late = loss_function(logits[:, DELAY_POINTS:, 1], labels[:, :-DELAY_POINTS]).mean()
            optimizer.zero_grad()
            (loss_now + loss_late).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


def tagger_scores(model: SequenceModel, track: Track, inputs: np.ndarray) -> dict[str, np.ndarray]:
    """Вероятности аномалии по точкам ряда: без задержки и с задержкой 20 точек (не больше 5 минут).

    Ряд проходится блоками с перекрытием 512 точек: состояние в начале блока прогревается перекрытием. Блок
    трансформера — 1 024 точки: память внимания растёт квадратично по длине блока.
    Точка, у которой 20-я следующая точка дальше 5 минут или за краем ряда, получает решение без задержки.

    Args:
        model: Обученная модель разметки.
        track: Ряд судна.
        inputs: Входы ``make_inputs`` (N, F).

    Returns:
        Словарь: ``now`` — вероятности без задержки; ``late`` — с задержкой; ``decided`` — моменты решения
        для ``late``, с.
    """
    count = len(track)
    logits = np.empty((count, 2), dtype=np.float32)
    block, warm = INFERENCE_BLOCK[model.architecture], INFERENCE_WARMUP
    with torch.no_grad():
        for first in range(0, count, block):
            start = max(0, first - warm)
            output = model(torch.from_numpy(inputs[start : first + block])[None])[0].numpy()
            logits[first : first + block] = output[first - start :]
    probability = 1.0 / (1.0 + np.exp(-logits))
    now = probability[:, 0]
    edge = np.arange(count) + DELAY_POINTS
    valid = edge < count
    edge = np.minimum(edge, count - 1)
    valid &= track.time_s[edge] - track.time_s <= MAX_DECISION_LAG_S
    late = np.where(valid, probability[edge, 1], now)
    decided = np.where(valid, track.time_s[edge], track.time_s)
    return {"now": now, "late": late, "decided": decided}


def train_forecaster(
    series: list[np.ndarray],
    architecture: str = "gru",
    epochs: int = 3,
    chunk: int = 512,
    batch_size: int = 32,
    learning_rate: float = 2e-3,
    max_chunks_per_series: int = 400,
    seed: int = 0,
) -> SequenceModel:
    """Обучает модель прогноза шага без разметки: по точкам до $i$ предсказываются кинематические входы $i+1$.

    Args:
        series: Входы ``make_inputs`` по рядам (в том числе неразмеченным).
        architecture: Архитектура из ``ARCHITECTURES``.
        epochs: Число эпох.
        chunk: Длина отрезка, точки.
        batch_size: Размер пакета, отрезки.
        learning_rate: Шаг обучения Adam.
        max_chunks_per_series: Наибольшее число отрезков одного ряда за эпоху.
        seed: Начальное значение генераторов.

    Returns:
        Обученная модель; выходы — прогноз первых четырёх входов следующей точки.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SequenceModel(series[0].shape[1], 4, architecture)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tensors = [torch.from_numpy(inputs) for inputs in series]
    for _ in range(epochs):
        picks = []
        for number, inputs in enumerate(series):
            starts = _chunks(len(inputs), chunk, rng)
            keep = min(len(starts), max_chunks_per_series)
            picks += [(number, int(start)) for start in rng.choice(starts, keep, replace=False)]
        order = rng.permutation(len(picks))
        for first in range(0, len(order), batch_size):
            batch = [picks[k] for k in order[first : first + batch_size]]
            inputs = torch.stack([tensors[number][start : start + chunk] for number, start in batch])
            if inputs.shape[1] < chunk:
                continue
            inputs = _rotate(inputs, rng)
            prediction = model(inputs[:, :-1])
            loss = nn.functional.huber_loss(prediction, inputs[:, 1:, :4])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


def forecaster_scores(model: SequenceModel, inputs: np.ndarray) -> np.ndarray:
    """Ошибка прогноза шага по точкам: норма разности прогноза и фактических кинематических входов.

    Args:
        model: Обученная модель прогноза.
        inputs: Входы ``make_inputs`` (N, F).

    Returns:
        Оценки аномальности (N,); первая точка — 0.
    """
    count = inputs.shape[0]
    scores = np.zeros(count)
    block, warm = INFERENCE_BLOCK[model.architecture], INFERENCE_WARMUP
    with torch.no_grad():
        for first in range(0, count, block):
            start = max(0, first - warm)
            piece = torch.from_numpy(inputs[start : first + block])[None]
            if piece.shape[1] < 2:
                continue
            prediction = model(piece[:, :-1])[0].numpy()
            error = np.linalg.norm(prediction - piece[0, 1:, :4].numpy(), axis=1)
            # Ошибка с номером p относится к точке start + 1 + p; из перекрытия берутся только точки блока.
            skip = max(first - start - 1, 0)
            scores[start + 1 + skip : start + 1 + error.size] = error[skip:]
    return scores
