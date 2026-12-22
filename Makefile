.DEFAULT_GOAL := help

.PHONY: help setup install check test lint fmt format build bench paper clean

VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
RUFF ?= $(if $(wildcard $(VENV)/bin/ruff),$(VENV)/bin/ruff,ruff)

help:
	@echo "MatSeal: Post-Quantum & Physical Provenance for Materials Informatics"
	@echo "====================================================================="
	@echo "  make setup         Create $(VENV) and install editable package + dev deps"
	@echo "  make check         Run ruff lint + pytest suite"
	@echo "  make test          Run pytest suite"
	@echo "  make lint          Run ruff checks"
	@echo "  make fmt           Format src and tests with ruff"
	@echo "  make build         Build wheel distribution into dist/"
	@echo "  make bench         Run MatPoisonBench offline benchmark suite"
	@echo "  make paper         Compile paper/main.pdf via pdflatex + bibtex"
	@echo "  make clean         Remove build and cache artifacts"

setup: install

install:
	@test -d $(VENV) || python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install --only-binary=:all: -e ".[dev]"

check: lint test

test:
	$(PYTHON) -m pytest -v

lint:
	$(RUFF) check src tests

fmt: format

format:
	$(RUFF) format src tests

build:
	$(PYTHON) -m build --no-isolation

bench:
	$(PYTHON) -m matseal.cli bench --sizes 100 500 2000 --trials 50

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex > /dev/null && bibtex main > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null
	@rm -f paper/main.aux paper/main.blg paper/main.log paper/main.out
	@echo "Built paper/main.pdf"

clean:
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
