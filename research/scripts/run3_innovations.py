"""Шаг 3 третьего захода: оконные тесты невязок доверенного фильтра (Oliva, Mazzà, Setola 2026).

Запуск из корня проекта: ``python research/scripts/run3_innovations.py``. Результаты —
``research/results/run_3/innovations_auc.csv`` (разделимость пропущенных аномалий и штатных точек по статистикам),
``innovations_null.csv`` (согласованность невязок штатного хода с нулевой гипотезой) и ``innovations.csv``
(правило поверх двойного фильтра и признаки бустинга, выборка ``val``).

Правило: точка, принятая двойным фильтром, относится к аномалии, если оконная статистика невязок выходит за порог;
порог и хвост (верхний или нижний) выбираются на обучающей выборке судна (режим ``own``). Пороги из распределений
при нулевой гипотезе неприменимы: невязки штатного хода ей не соответствуют (``innovations_null.csv``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run3_common as common  # noqa: E402  pylint: disable=wrong-import-position

from app.anomaly_research.data import (  # noqa: E402  pylint: disable=wrong-import-position
    LABELED_SETS,
    STATUS_MOVE,
    STATUS_STAND,
    Track,
)
from app.anomaly_research.features import (  # noqa: E402  pylint: disable=wrong-import-position
    innovation_features,
    innovation_statistics,
)
from app.anomaly_research.metrics import anomaly_type_masks  # noqa: E402  pylint: disable=wrong-import-position
from app.anomaly_research.protocol import dev_track  # noqa: E402  pylint: disable=wrong-import-position

STATISTICS = ("inn_nis10", "inn_bias10", "inn_acf10", "inn_nis30", "inn_bias30", "inn_acf30")
N_THRESHOLDS = 60
NULL_LEVEL = 0.95


def auc_rows(track: Track, rejected: np.ndarray, stats: pd.DataFrame) -> list[dict[str, object]]:
    """Разделимость аномалий, принятых двойным фильтром, и принятых штатных точек по каждой статистике."""
    accepted = ~rejected
    types = anomaly_type_masks(track.time_s, track.x_m, track.y_m, track.truth, track.water)
    positives = {"все": track.truth, "застывшие": types["frozen"], "смещённые": types["displaced"]}
    negatives = {"штатный ход": track.status == STATUS_MOVE, "стоянка": track.status == STATUS_STAND}
    rows = []
    for name in STATISTICS:
        values = stats[name].to_numpy()
        usable = accepted & np.isfinite(values)
        for positive_name, positive in positives.items():
            for negative_name, negative in negatives.items():
                picked = usable & (positive | negative)
                labels = positive[picked]
                both = labels.any() and (~labels).any()
                rows.append(
                    {
                        "vessel": track.name,
                        "statistic": name,
                        "anomalies": positive_name,
                        "against": negative_name,
                        "n_anomaly": int(labels.sum()),
                        "auc": float(roc_auc_score(labels, values[picked])) if both else np.nan,
                    }
                )
    return rows


def null_rows(track: Track, rejected: np.ndarray, stats: pd.DataFrame) -> list[dict[str, object]]:
    """Невязки принятого штатного хода против нулевой гипотезы: медианы статистик и доля отказов тестов."""
    move = ~rejected & (track.status == STATUS_MOVE)
    rows = []
    for window in (10, 30):
        nis, bias, acf = (stats[f"inn_{kind}{window}"].to_numpy()[move] for kind in ("nis", "bias", "acf"))
        full = stats[f"inn_share{window}"].to_numpy()[move] == 1.0
        rows.append(
            {
                "vessel": track.name,
                "window": window,
                "nis_median": float(np.nanmedian(nis)),
                "nis_expected": 2.0,
                "nis_reject_share": float(np.mean(nis[full] * window > chi2.ppf(NULL_LEVEL, 2 * window))),
                "bias_median": float(np.nanmedian(bias)),
                "bias_expected_median": float(chi2.ppf(0.5, 2)),
                "bias_reject_share": float(np.mean(bias[full] > chi2.ppf(NULL_LEVEL, 2))),
                "acf_median": float(np.nanmedian(acf)),
                "acf_reject_share": float(np.mean(np.abs(acf[full]) > 1.96 / np.sqrt(2 * window))),
            }
        )
    return rows


def best_rule(values: np.ndarray, rejected: np.ndarray, truth: np.ndarray, train: np.ndarray) -> tuple[str, float]:
    """Хвост и порог статистики с наибольшим MCC маски «отвергнута или статистика за порогом» на обучении."""
    finite = values[train & np.isfinite(values)]
    grid = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, N_THRESHOLDS)))
    best = ("upper", np.inf, common.mcc_of(rejected[train], truth[train]))
    for tail in ("upper", "lower"):
        for tau in grid:
            flagged = rejected | (np.nan_to_num(values, nan=tau) > tau if tail == "upper" else values < tau)
            value = common.mcc_of(flagged[train], truth[train])
            if value > best[2]:
                best = (tail, float(tau), value)
    return best[0], best[1]


def vessel_job(vessel: str) -> tuple[list, list, list]:
    """Диагностика, правило поверх двойного фильтра и бустинг с признаками невязок на судне."""
    track = dev_track(vessel)
    train = common.train_mask(track)
    rows = []
    diagnostics: tuple[list, list] = ([], [])
    for method, mode in ((common.DUAL_ZERO, "none"), (common.DUAL_WATER, "candidate")):
        rejected, decided, _ = common.dual_zero(track, mode)
        options = {"water": track.water, "candidate_water_share": 0.5} if mode == "candidate" else {}
        stats = innovation_statistics(track, **options)
        if mode == "none":
            diagnostics = (auc_rows(track, rejected, stats), null_rows(track, rejected, stats))
        for name in STATISTICS:
            values = stats[name].to_numpy()
            tail, tau = best_rule(values, rejected, track.truth, train)
            flagged = rejected | (np.nan_to_num(values, nan=tau) > tau if tail == "upper" else values < tau)
            note = f"{name}, хвост {tail}, порог {tau:.4g}"
            rows.append(common.val_row(method, "own", f"правило {name}", track, flagged, decided, None, note))
    predicted, decided, note = common.boosting_own(track, train, innovation_features(track))
    rows.append(common.val_row(common.BOOSTING, "own", "признаки невязок", track, predicted, decided, None, note))
    return rows, diagnostics[0], diagnostics[1]


def main() -> None:
    """Считает диагностику и варианты по судам, печатает сводки."""
    outputs = Parallel(n_jobs=3)(delayed(vessel_job)(vessel) for vessel in LABELED_SETS)
    rows = [row for part, _, _ in outputs for row in part]
    auc = pd.DataFrame([row for _, part, _ in outputs for row in part])
    null = pd.DataFrame([row for _, _, part in outputs for row in part])
    common.save_table(auc.to_dict("records"), "innovations_auc")
    common.save_table(null.to_dict("records"), "innovations_null")
    print("Результаты:", common.save_table(rows, "innovations"))
    print(null.round(3).to_string(index=False))
    wide = auc.pivot_table(index=["statistic", "anomalies", "against"], columns="vessel", values="auc", sort=False)
    print(wide.round(3).to_string())
    base = pd.read_csv(common.RESULTS_DIR / "base.csv", dtype={"vessel": str}).to_dict("records")
    print(common.summary(base + rows, ("mcc", "recall_frozen", "recall_displaced", "fp_stand_share")).to_string())
    notes = pd.DataFrame(rows)[["method", "variant", "vessel", "note"]]
    print(notes.to_string(index=False))


if __name__ == "__main__":
    main()
