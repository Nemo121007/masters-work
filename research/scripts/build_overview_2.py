"""Собирает и выполняет сводный блокнот второго прогона ``research/runs/run_2/results_overview_2.ipynb``.

Запуск из корня проекта: ``python research/scripts/build_overview_2.py`` (нужны пакеты nbformat и nbclient).
"""

from __future__ import annotations

# Тексты ячеек блокнота — длинные строки без переносов.
# pylint: disable=line-too-long

from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "runs" / "run_2" / "results_overview_2.ipynb"

INTRO = """# Онлайн-детекция аномалий GPS-телеметрии судов: сводка второго прогона

Блокнот читает таблицы результатов второго прогона и строит сводные таблицы и рисунки. Расчёты методов выполняются скриптами исследования. Описание протокола, ход экспериментов и выводы — в журнале и отчёте второго прогона.

Режимы настройки: zero — без настройки; lovo — настройка на частях разработки двух других судов; own — настройка на прошлом того же судна. Выборка val — конец части разработки ($0.4T\\le t<0.7T$), holdout — отложенная часть ($t\\ge 0.7T$), block2–block5 — блоки по времени варианта (б); $T$ — наибольшее время набора."""

IMPORTS = """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

path_root = Path.cwd().parents[1]
if str(path_root) not in sys.path:
    sys.path.insert(0, str(path_root))

RESULTS_DIR = path_root / "research" / "results" / "run_2"
DEV_EXPERIMENTS = ("baselines", "filters", "changepoint", "ml", "unsupervised", "deep")
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.max_rows", 250)"""

HELPERS = '''def load_results(experiments: tuple[str, ...]) -> pd.DataFrame:
    """Читает таблицы результатов экспериментов и склеивает их.

    Args:
        experiments: Имена файлов результатов без расширения.

    Returns:
        Таблица: строка — метод, режим, судно, выборка, режим стоянок; столбцы — метрики.
    """
    return pd.concat([pd.read_csv(RESULTS_DIR / f"{name}.csv") for name in experiments], ignore_index=True)


def mcc_table(frame: pd.DataFrame, stands: str, top: int = 0) -> pd.DataFrame:
    """Сводка по методам: MCC по судам, среднее, медиана, событийные метрики, допустимость по задержке.

    Args:
        frame: Таблица результатов одной выборки (или нескольких блоков — усредняются).
        stands: Режим стоянок: keep — стоянки в ряду, drop — удалены.
        top: Число строк с наибольшим средним MCC; 0 — все строки.

    Returns:
        Таблица: строка — семейство, метод и режим настройки.
    """
    part = frame[frame["stands"] == stands]
    keys = ["family", "method", "regime"]
    wide = part.groupby(keys + ["vessel"], sort=False)["mcc"].mean().unstack("vessel")
    wide.columns = [f"MCC, судно {name}" for name in wide.columns]
    wide["MCC, среднее"] = wide.mean(axis=1)
    wide["MCC, медиана"] = wide.drop(columns="MCC, среднее").median(axis=1)
    extra = part.groupby(keys, sort=False).agg(
        **{
            "MCC без спорных точек": ("mcc_no_disputed", "mean"),
            "Доля ложных": ("fp_share", "mean"),
            "Ложных на стоянках": ("fp_stand_share", "mean"),
            "Эпизодов за 5 мин": ("episode_recall_5min", "mean"),
            "Ложных эпизодов в сутки": ("false_episodes_per_day", "mean"),
            "Задержка допустима": ("lag_ok", "min"),
        }
    )
    table = wide.join(extra).sort_values("MCC, среднее", ascending=False).round(3)
    return table.head(top) if top else table


results = load_results(DEV_EXPERIMENTS)
print(f"Строк результатов: {len(results)}; методов: {results['method'].nunique()}.")'''

CELLS = [
    ("md", INTRO),
    ("code", IMPORTS),
    ("code", HELPERS),
    (
        "md",
        "# Аудит данных\n\nПрофиль девяти наборов: пропуски координат, диапазоны, доля времени «в воде» на ходу и на стоянке.",
    ),
    ("code", 'audit = pd.read_csv(RESULTS_DIR / "audit.csv", index_col=0)\ndisplay(audit.T.round(3))'),
    (
        "md",
        "# Признак воды по судам\n\nГладкий ход — точки, принятые двойным фильтром Калмана вместе с 30 соседями с каждой стороны, со скоростью 1–15 м/с. Если гладкий ход «вне воды», признак воды для судна непригоден.",
    ),
    ("code", 'water = pd.read_csv(RESULTS_DIR / "water_check.csv", index_col=0)\ndisplay(water.T.round(3))'),
    (
        "md",
        "# Часть разработки: все методы\n\nВыборка val, стоянки остаются в ряду как штатные точки. Строки упорядочены по среднему MCC трёх судов.",
    ),
    ("code", 'display(mcc_table(results[results["sample"] == "val"], "keep"))'),
    ("md", "Та же выборка, стоянки удалены из ряда; показаны 25 лучших строк."),
    ("code", 'display(mcc_table(results[results["sample"] == "val"], "drop", top=25))'),
    (
        "md",
        "# Полнота по видам аномалий\n\nДвойной фильтр Калмана и бустинг на выборке val: полнота на коротких сериях, смещённых эпизодах, застывших точках, точках вне воды и на спорных точках (застывшие, в воде, достижимые от последней штатной точки).",
    ),
    (
        "code",
        """KEY_METHODS = (
    ("Двойной фильтр Калмана", "zero"),
    ("Двойной фильтр Калмана + вода на уровне кандидата", "zero"),
    ("Двойной фильтр Калмана + фильтры спутников и воды", "zero"),
    ("Градиентный бустинг (задержка 5 мин, спутники и вода, фильтры Калмана)", "own"),
)
RECALLS = {
    "recall_short": "Короткие серии", "recall_displaced": "Смещённые эпизоды", "recall_frozen": "Застывшие",
    "recall_out_water": "Вне воды", "recall_in_water": "В воде", "recall_disputed": "Спорные",
}
part = results[(results["sample"] == "val") & (results["stands"] == "keep")]
picked = pd.concat([part[(part["method"] == method) & (part["regime"] == regime)] for method, regime in KEY_METHODS])
display(picked.set_index(["method", "regime", "vessel"])[list(RECALLS)].rename(columns=RECALLS).round(3))""",
    ),
    ("md", "# Отложенная часть, вариант (а)\n\nПрежняя граница $0.7T$; проверка не независимая. Стоянки в ряду."),
    ("code", 'holdout = load_results(("holdout",))\ndisplay(mcc_table(holdout, "keep"))'),
    ("md", "Стоянки удалены из ряда; 20 лучших строк."),
    ("code", 'display(mcc_table(holdout, "drop", top=20))'),
    (
        "md",
        "# Отложенная часть, вариант (б): блоки по времени\n\nСреднее по блокам 2–5 (режим own настраивается на всех предыдущих блоках) и разброс MCC по блокам.",
    ),
    (
        "code",
        """blocks = load_results(("holdout_b",))
display(mcc_table(blocks, "keep"))
spread = blocks.groupby(["method", "regime", "vessel"], sort=False)["mcc"].agg(["mean", "min", "max"]).round(3)
top_methods = mcc_table(blocks, "keep", top=8).index.get_level_values("method")
display(spread[spread.index.get_level_values("method").isin(top_methods)])""",
    ),
    (
        "code",
        """fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
SHOWN = (
    ("Двойной фильтр Калмана + вода на уровне кандидата", "zero"),
    ("Двойной фильтр Калмана", "zero"),
    ("Градиентный бустинг и фильтры Калмана (задержка 5 мин, спутники и вода)", "own"),
    ("Фильтры спутников и воды", "zero"),
)
for axis, vessel in zip(axes, (1, 2, 3)):
    for method, regime in SHOWN:
        line = blocks[(blocks["method"] == method) & (blocks["regime"] == regime) & (blocks["vessel"] == vessel)]
        axis.plot(line["sample"].str[-1].astype(int), line["mcc"], marker="o", label=f"{method} ({regime})")
    axis.set_title(f"Судно {vessel}")
    axis.set_xlabel("Блок")
    axis.set_xticks([2, 3, 4, 5])
axes[0].set_ylabel("MCC")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()""",
    ),
    (
        "md",
        "# Неразмеченные суда\n\nМетоды без настройки на шести неразмеченных судах: доля срабатываний, число переходов между принятыми точками со скоростью выше 25 м/с, доля срабатываний на заведомо неподвижных точках.",
    ),
    (
        "code",
        """unlabeled = pd.read_csv(RESULTS_DIR / "unlabeled.csv")
TITLES = {
    "alarm_share": "Доля срабатываний",
    "implausible_steps": "Переходов быстрее 25 м/с между принятыми точками",
    "alarm_share_still": "Доля срабатываний на неподвижных точках",
}
for key, title in TITLES.items():
    print(title)
    display(unlabeled.pivot_table(index="method", columns="vessel", values=key, sort=False).round(3))""",
    ),
]


def main() -> None:
    """Собирает блокнот из ячеек, выполняет его и сохраняет с выходами."""
    notebook = nbformat.v4.new_notebook()
    for kind, source in CELLS:
        maker = nbformat.v4.new_markdown_cell if kind == "md" else nbformat.v4.new_code_cell
        notebook.cells.append(maker(source))
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NotebookClient(
        notebook, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}}
    ).execute()
    nbformat.write(notebook, NOTEBOOK_PATH)
    errors = [
        out for cell in notebook.cells if cell.cell_type == "code" for out in cell.outputs if out.output_type == "error"
    ]
    print(f"Ячеек: {len(notebook.cells)}; ошибок: {len(errors)}; файл: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
