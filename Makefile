.DEFAULT_GOAL := help

.PHONY: help setup install check test lint fmt format format-check build bench reproduce paper arxiv release clean

VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
RUFF ?= $(if $(wildcard $(VENV)/bin/ruff),$(VENV)/bin/ruff,ruff)

help:
	@echo "MatSeal: Post-Quantum & Physical Provenance for Materials Informatics"
	@echo "====================================================================="
	@echo "  make setup         Create $(VENV) and install editable package + dev deps"
	@echo "  make check         Run ruff lint + format-check + pytest suite"
	@echo "  make test          Run pytest suite"
	@echo "  make lint          Run ruff checks"
	@echo "  make fmt           Format src, tests, and scripts with ruff"
	@echo "  make format-check  Check formatting without modifying files"
	@echo "  make build         Build wheel distribution into dist/"
	@echo "  make bench         Run MatPoisonBench offline benchmark suite"
	@echo "  make reproduce     Reproduce paper tables and reports (scripts/reproduce_paper.py)"
	@echo "  make paper         Compile paper/main.pdf via pdflatex + bibtex"
	@echo "  make arxiv         Build and verify artifacts/matseal_arxiv_submission.tar.gz"
	@echo "  make release VERSION=x.y.z  Tag and push vVERSION to trigger GoReleaser + PyPI"
	@echo "  make clean         Remove build and cache artifacts"

setup: install

install:
	@test -d $(VENV) || python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install --only-binary=:all: -e ".[dev]"

check: lint format-check test

test:
	$(PYTHON) -m pytest -v

lint:
	$(RUFF) check src tests scripts

fmt: format

format:
	$(RUFF) format src tests scripts

format-check:
	$(RUFF) format --check src tests scripts

build:
	$(PYTHON) -m build --no-isolation

bench:
	$(PYTHON) -m matseal.cli bench --sizes 100 500 2000 --trials 50

reproduce:
	$(PYTHON) scripts/reproduce_paper.py

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex > /dev/null && bibtex main > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null
	@rm -f paper/main.aux paper/main.blg paper/main.log paper/main.out
	@echo "Built paper/main.pdf"

arxiv: paper
	@mkdir -p artifacts
	cd paper && tar -czf ../artifacts/matseal_arxiv_submission.tar.gz main.tex main.bbl
	@rm -rf /tmp/ms_arxiv_check && mkdir -p /tmp/ms_arxiv_check
	tar -xzf artifacts/matseal_arxiv_submission.tar.gz -C /tmp/ms_arxiv_check
	cd /tmp/ms_arxiv_check && pdflatex -interaction=nonstopmode main.tex > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null
	@rm -rf /tmp/ms_arxiv_check
	@echo "Verified isolated arXiv tarball in artifacts/matseal_arxiv_submission.tar.gz"

release:
	@test -n "$(VERSION)" || (echo "Usage: make release VERSION=0.2.0" && exit 1)
	git tag -a "v$(VERSION)" -m "release: v$(VERSION)"
	git push origin "v$(VERSION)"

clean:
	rm -rf build dist py_dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
