#!/usr/bin/env bash
# Full reproduction of the project (same as `make all`), with timing of each stage.
# Usage: bash scripts/run_all.sh [JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="${1:-12}"
PY="${PY:-.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

stage() { echo; echo "=== $1 ($(date +%H:%M:%S))"; }

stage "tests";          "$PY" -m pytest -q
stage "baselines";      "$PY" scripts/evaluate.py baselines --jobs "$JOBS"
stage "hp search";      "$PY" scripts/run_grid.py hpsearch --jobs "$JOBS"
                        "$PY" scripts/collect_runs.py hpsearch
stage "main grid";      "$PY" scripts/run_grid.py main --jobs "$JOBS"
stage "ablations";      "$PY" scripts/run_grid.py ablations --jobs "$JOBS"
stage "diagnostic";     "$PY" scripts/run_grid.py diagnostic --jobs "$JOBS"
stage "collect";        "$PY" scripts/collect_runs.py main
                        "$PY" scripts/collect_runs.py ablations
                        "$PY" scripts/collect_runs.py diagnostic
stage "evaluate";       "$PY" scripts/evaluate.py agents --runs-dir runs/main --jobs "$JOBS"
                        "$PY" scripts/evaluate.py agents --runs-dir runs/ablations --jobs "$JOBS"
                        "$PY" scripts/evaluate.py agents --runs-dir runs/diagnostic --jobs "$JOBS"
stage "link failure";   "$PY" scripts/evaluate_failure.py --runs-dir runs/main
stage "figures";        "$PY" scripts/make_figures.py
stage "done"
