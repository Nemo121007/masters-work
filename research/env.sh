# Окружение исследования: все кэши и временные файлы — внутри проекта (research/runs/run_1/BRIEF.md, раздел 5).
# Использование: source research/env.sh (из корня проекта).
export PROJECT_ROOT="$(pwd)"
export TMPDIR="$PROJECT_ROOT/research/tmp"
export PIP_CACHE_DIR="$PROJECT_ROOT/research/cache/pip"
export TORCH_HOME="$PROJECT_ROOT/research/cache/torch"
export HF_HOME="$PROJECT_ROOT/research/cache/hf"
export XDG_CACHE_HOME="$PROJECT_ROOT/research/cache/xdg"
export MPLCONFIGDIR="$PROJECT_ROOT/research/cache/mpl"
export NUMBA_CACHE_DIR="$PROJECT_ROOT/research/cache/numba"
export PYTHONPYCACHEPREFIX="$PROJECT_ROOT/research/cache/pycache"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=5
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
source "$PROJECT_ROOT/.venv/bin/activate"
# Предел виртуальной памяти на процесс — 12 ГБ: ошибка в расчёте не должна занять память общей машины.
ulimit -v 12582912
