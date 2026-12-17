# Research: карта материалов

Исследовательские прогоны и общие материалы. Документы каждого прогона лежат в `runs/run_N/`, таблицы результатов — в
`results/run_N/`, рисунки — в `figures/run_N/`. Исходные данные (`data/*.csv`) и сгенерированные таблицы, рисунки и
кэши в git не входят; скрипты создают их заново.

| Прогон | Документы | Результаты | Рисунки |
| --- | --- | --- | --- |
| 1 | `runs/run_1/` (`BRIEF.md`, `JOURNAL.md`, `REPORT.md`, `results_overview.ipynb`) | `results/run_1/` | — |
| 2 | `runs/run_2/` (`BRIEF_2.md`, `JOURNAL_2.md`, `REPORT_2.md`, `results_overview_2.ipynb`) | `results/run_2/` | `figures/run_2/` (`README.md`) |
| 3 | `runs/run_3/` (`BRIEF_3.md`, `JOURNAL_3.md`, `REPORT_3.md`) | `results/run_3/` | `figures/run_3/` (`README.md`) |
| 4 | `runs/run_4/` (`BRIEF_4.md`, `JOURNAL_4.md`, `REPORT_4.md`) | `results/run_4/` | `figures/run_4/` (`README.md`) |

Общие материалы: `LITERATURE.md`, `DATA_CHECKS.md`, `env.sh`; разметка — `labeling/`.

Скрипты прогонов — в `scripts/`: первый прогон — `run_*.py`, второй — `audit_data.py`, `water_check.py`, `make_maps.py`,
`build_overview_2.py`, третий — `run3_*.py`, четвёртый — `run4_*.py`. Запуск из корня проекта:
`python research/scripts/<имя>.py`. Временные файлы и кэши складываются в `tmp/` и `cache/` и в git не входят.

Прежние каталоги `results` (первый прогон), `results_2`, `results_3`, `results_4`, `figures_2`, `figures_3`,
`figures_4` заменены на `results/run_N/` и `figures/run_N/`; заметка `online_methods.md` перенесена в `docs/notes/`.
