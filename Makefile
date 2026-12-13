# Ledger Lens developer commands. Run `make help` for the list.
SHELL := /bin/bash
PY    := uv run
BUILD := build
CMAKE_FLAGS := -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(CURDIR)/.venv/bin/python
N ?= 100000

.PHONY: help setup build test test-cpp test-py lint format bench data reconcile train demo run clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## install Python deps, git hooks, build the C++ core
	uv sync --all-extras
	$(PY) pre-commit install
	$(MAKE) build

build:  ## configure + build the C++ core, tests and Python module
	cmake -S . -B $(BUILD) $(CMAKE_FLAGS)
	cmake --build $(BUILD)

test: test-cpp test-py  ## run all tests

test-cpp: build  ## GoogleTest suite
	ctest --test-dir $(BUILD) --output-on-failure

test-py: build  ## pytest suite
	$(PY) pytest

lint:  ## ruff, black --check, clang-format --dry-run
	$(PY) ruff check .
	$(PY) black --check .
	clang-format --dry-run --Werror core/include/ledgerlens/*.hpp core/src/*.cpp core/tests/*.cpp core/tools/*.cpp core/python/*.cpp

format:  ## auto-format Python and C++
	$(PY) ruff check --fix .
	$(PY) black .
	clang-format -i core/include/ledgerlens/*.hpp core/src/*.cpp core/tests/*.cpp core/tools/*.cpp core/python/*.cpp

data:  ## generate N synthetic transactions (default 100000) into data/generated
	$(PY) ledgerlens generate --n $(N) --seed 42

reconcile: build  ## reconcile data/generated with the C++ engine
	$(PY) ledgerlens reconcile --engine cpp

bench: build  ## reconciliation + fraud benchmarks -> benchmarks/*.md
	$(PY) python benchmarks/bench_recon.py
	$(PY) python benchmarks/bench_fraud.py

train: build  ## train the ML fraud model -> models/, benchmarks/ml_results.md
	$(PY) ledgerlens train

demo: build  ## fill data/ledgerlens.db for the dashboard
	$(PY) ledgerlens demo

run: build  ## start the API + dashboard on http://127.0.0.1:8000
	$(PY) uvicorn ledgerlens.api.app:app --host 127.0.0.1 --port 8000

clean:  ## remove build output (keeps data/ and models/)
	rm -rf $(BUILD) ledgerlens/_core*.so .pytest_cache .ruff_cache
