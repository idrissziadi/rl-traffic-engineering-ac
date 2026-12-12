# Reproduce every result of the project. See README.md for the expected run times.
PY ?= .venv/bin/python
JOBS ?= 12
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: slides slides-tex install test lint baselines hpsearch train eval figures report all quick clean

install:            ## create the virtual env and install pinned CPU dependencies
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e . --no-deps

test:               ## unit tests (a few seconds)
	$(PY) -m pytest

lint:               ## static checks
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

baselines:          ## evaluate SP / ECMP / InvCap / LP / greedy on the frozen test sets
	$(PY) scripts/evaluate.py baselines --jobs $(JOBS)

hpsearch:           ## small validation-only hyper-parameter search
	$(PY) scripts/run_grid.py hpsearch --jobs $(JOBS)
	$(PY) scripts/collect_runs.py hpsearch

train:              ## main grid (80 runs), ablations (30 runs), post-hoc diagnostic (20 runs)
	$(PY) scripts/run_grid.py main --jobs $(JOBS)
	$(PY) scripts/run_grid.py ablations --jobs $(JOBS)
	$(PY) scripts/run_grid.py diagnostic --jobs $(JOBS)

eval:               ## evaluate every trained agent, robustness to a link failure
	$(PY) scripts/collect_runs.py main
	$(PY) scripts/collect_runs.py ablations
	$(PY) scripts/collect_runs.py diagnostic
	$(PY) scripts/evaluate.py agents --runs-dir runs/main --jobs $(JOBS)
	$(PY) scripts/evaluate.py agents --runs-dir runs/ablations --jobs $(JOBS)
	$(PY) scripts/evaluate.py agents --runs-dir runs/diagnostic --jobs $(JOBS)
	$(PY) scripts/evaluate_failure.py --runs-dir runs/main

figures:            ## all figures and tables of the report, from results/csv only
	$(PY) scripts/make_figures.py

report:             ## compile report/rapport.tex into report/rapport.pdf
	cd report && pdflatex -interaction=nonstopmode rapport.tex >/dev/null && bibtex rapport >/dev/null && pdflatex -interaction=nonstopmode rapport.tex >/dev/null && pdflatex -interaction=nonstopmode rapport.tex >/dev/null

slides:             ## compile presentation/main.typ into presentation/main.pdf
	cd presentation && typst compile --root .. main.typ

slides-tex:         ## compile presentation/main-latex.tex (Beamer) into presentation/main-latex.pdf
	cd presentation && pdflatex -interaction=nonstopmode main-latex.tex >/dev/null && pdflatex -interaction=nonstopmode main-latex.tex >/dev/null

all: baselines hpsearch train eval figures

quick:              ## reduced end-to-end pipeline (< 5 min), results in results/quick/
	$(PY) scripts/evaluate.py baselines --quick --jobs $(JOBS)
	$(PY) scripts/run_grid.py quick --jobs 4
	$(PY) scripts/collect_runs.py main --quick
	$(PY) scripts/evaluate.py agents --quick --runs-dir runs/quick/main --jobs $(JOBS)
	$(PY) scripts/evaluate_failure.py --quick --runs-dir runs/quick/main
	$(PY) scripts/make_figures.py --quick

clean:              ## remove caches, runs and quick results (keeps results/csv)
	rm -rf data runs results/quick .pytest_cache .ruff_cache
