SHELL := /bin/bash

VENV := .venv
PYTHON ?= python3.12
PY := $(VENV)/bin/python
PIP := $(PY) -m pip
OLLAMA_MODEL ?= llama3.2

MANIFEST := data/manifest/Corpus.csv
MANIFEST_ENRICHED := data/manifest/manifest.enriched.csv
CORPUS_LOCK := data/manifest/corpus.lock.csv

EVAL_QUERIES := data/eval/queries.jsonl

RAW_DIR := data/raw
PROCESSED_DIR := data/processed
LOG_DIR := logs
CHUNKS_DIR := data/chunks
CHUNKS_PATH := $(CHUNKS_DIR)/chunks.jsonl
INDEX_DIR := data/index

ifeq ($(OS),Windows_NT)
NULLDEV := NUL
else
NULLDEV := /dev/null
endif

K ?= 5

# Benchmark: make bench CONFIG=configs/v2.yaml SPLIT=dev [BENCH_ARGS="--limit 10 --retrieval-only"]
# v2 is the tuned default; pass CONFIG=configs/baseline.yaml for the course pipeline.
CONFIG ?= configs/v2.yaml
SPLIT ?= dev
GOLD ?= data/eval/gold_v2.jsonl
BENCH_ARGS ?=
# make bench-report RUNS="results/<run_a> results/<run_b>" (default: the most recent run)
RUNS ?= $(shell ls -dt results/2*/ 2>$(NULLDEV) | head -1)
# make bench-judge RUN=results/<run_id> (default: the most recent run); needs GEMINI_API_KEY
RUN ?= $(shell ls -dt results/2*/ 2>$(NULLDEV) | head -1)
JUDGE_CONFIG ?= configs/judge.yaml
# make grading-sample RUNS="results/<run_a> results/<run_b>" [N=50], then grade on the portal and run make judge-agreement
N ?= 50
# make judge-agreement GRADES=data/eval/ai_grades.jsonl to score a review file other than your own hand grades
GRADES ?= data/eval/hand_grades.jsonl
# make ablations [SPLIT=dev]: the baseline plus every config in configs/ablations/, each judged; re-running resumes
ABLATIONS ?= configs/baseline.yaml $(sort $(wildcard configs/ablations/*.yaml))

.PHONY: help demo demo-open-corpus portal-index portal-hosted streamlit venv setup setup-dev fetch ingest corpus-qa test bench bench-judge bench-report bench-leaderboard bench-failures ablations grading-sample judge-agreement clean

help:
	@echo "make demo    - one command: install, fetch and parse the corpus, pull the model, build the index, start the portal"
	@echo "make portal-hosted - run the public-demo entry point locally (needs GEMINI_API_KEY and make demo-open-corpus)"
	@echo "make venv    - create virtual environment"
	@echo "make setup   - install pinned dependencies"
	@echo "make setup-dev - also install test dependencies"
	@echo "make fetch   - download corpus PDFs and verify their sha256"
	@echo "make ingest  - parse PDFs -> cleaned text + updated manifest"
	@echo "make corpus-qa - check manifest + lock, ingestion QA report, near-duplicate chunks"
	@echo "make test    - run the test suite"
	@echo "make bench   - run a benchmark config over the gold set (CONFIG, SPLIT, GOLD, BENCH_ARGS)"
	@echo "make bench-judge - grade a finished run with the LLM judge (RUN, JUDGE_CONFIG)"
	@echo "make bench-report - compare benchmark runs (RUNS)"
	@echo "make bench-leaderboard - one row per run in RUNS, with differences from the baseline run"
	@echo "make bench-failures - give each failed question in RUNS a root cause (writes failures.jsonl)"
	@echo "make ablations - run and judge the baseline and every Phase 5 ablation config (SPLIT); re-running resumes"
	@echo "make grading-sample - add judged answers from RUNS to the hand-grading sample (N)"
	@echo "make judge-agreement - compare grades in GRADES with the judge (agreement, Cohen's kappa, Scott's pi)"
	@echo "make clean   - remove generated artifacts"

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

setup: venv
	$(PIP) install -r requirements.txt -c constraints.txt

setup-dev: setup
	$(PIP) install -r requirements-dev.txt

test:
	$(PY) -m pytest -q

fetch:
	$(PY) scripts/fetch_corpus.py --lock $(CORPUS_LOCK)

ingest:
	$(PY) -m src.ingest --manifest $(MANIFEST) --raw_dir $(RAW_DIR) --out_dir $(PROCESSED_DIR) --log_dir $(LOG_DIR) --lock $(CORPUS_LOCK)

clean:
	rm -rf $(PROCESSED_DIR) $(LOG_DIR)

chunk:
	mkdir -p $(CHUNKS_DIR)
	$(PY) -m src.chunk --manifest data/manifest/manifest.enriched.csv --out $(CHUNKS_PATH) --chunk_size_chars 3200 --overlap_chars 400 --log_dir $(LOG_DIR)

index:
	mkdir -p $(INDEX_DIR)
	$(PY) -m src.index --chunks data/chunks/chunks.jsonl --index_dir $(INDEX_DIR) --log_dir $(LOG_DIR) --use_cosine

# Run after fetch ingest chunk index; see docs/CORPUS_POLICY.md
corpus-qa:
	$(PY) scripts/check_corpus.py --manifest $(MANIFEST) --lock $(CORPUS_LOCK)
	$(PY) scripts/ingest_report.py --manifest $(MANIFEST_ENRICHED) --chunks $(CHUNKS_PATH) --out data/manifest/ingest_report.csv
	$(PY) scripts/near_duplicates.py --index_dir $(INDEX_DIR) --out data/manifest/near_duplicates.csv

query:
	$(PY) -m src.query --question "$(Q)" --k $(K) --index_dir $(INDEX_DIR) --chunks_path $(CHUNKS_PATH) --log_dir $(LOG_DIR) --local_model "$(OLLAMA_MODEL)" --manifest_path "$(MANIFEST_ENRICHED)"

eval:
	$(PY) -m src.eval --queries $(EVAL_QUERIES) --index_dir $(INDEX_DIR) --chunks_path $(CHUNKS_PATH) --log_dir $(LOG_DIR) --local_model "$(OLLAMA_MODEL)" --manifest_path "$(MANIFEST_ENRICHED)"

bench:
	$(PY) -m src.bench.run --config $(CONFIG) --gold $(GOLD) --split $(SPLIT) $(BENCH_ARGS)

bench-judge:
	$(PY) -m src.bench.judge $(RUN) --judge-config $(JUDGE_CONFIG)

bench-report:
	$(PY) -m src.bench.report $(RUNS)

bench-leaderboard:
	$(PY) -m src.bench.report --leaderboard $(RUNS)

bench-failures:
	$(PY) -m src.bench.failures $(RUNS)

ablations:
	$(PY) -m src.bench.sweep $(ABLATIONS) --split $(SPLIT) --judge

grading-sample:
	$(PY) -m src.bench.grading sample $(RUNS) --n $(N)

# Blind human check of the judge: draw a fresh sample from the two held-out runs once, grade it on the portal with the
# system hidden (make grading-blind), then report kappa against the judge and against the second AI reviewer
BLIND_SAMPLE := data/eval/grading_sample_blind.jsonl
TEST_RUNS := results/20260916-013820_baseline_test results/20260916-015943_v2_test

grading-sample-blind:
	$(PY) -m src.bench.grading blind-sample $(TEST_RUNS) --n $(N) --out $(BLIND_SAMPLE)

grading-blind:
	GRADING_SAMPLE_PATH=$(BLIND_SAMPLE) $(PY) -m streamlit run src/app/Home.py --server.port $(PORT) --server.headless true --browser.gatherUsageStats false

judge-agreement-blind:
	$(PY) -m src.bench.grading agreement --grades $(GRADES) --out results/judge_agreement_blind.json
	$(PY) -m src.bench.grading agreement --grades $(GRADES) --against data/eval/ai_grades_blind.jsonl --out results/ai_reviewer_agreement_blind.json

judge-agreement:
	$(PY) -m src.bench.grading agreement --grades $(GRADES) --out results/judge_agreement.json

# ---------------------------------------------------------------- portal
# make demo: the whole local portal from a fresh clone. Needs Python 3.12 and Ollama (https://ollama.com/download).
# Re-running is cheap: existing PDFs, parsed text, models and the index are reused.
DEMO_MODEL ?= qwen2.5:7b-instruct
PORTAL_CONFIG ?= configs/v2.yaml
PORT ?= 8501

demo:
	@test -x $(PY) || $(MAKE) setup
	$(MAKE) fetch
	@ls $(PROCESSED_DIR)/*.txt >$(NULLDEV) 2>&1 || $(MAKE) ingest
	@command -v ollama >$(NULLDEV) || { echo "Ollama is not installed: get it from https://ollama.com/download, then re-run make demo"; exit 1; }
	@curl -sf http://localhost:11434/api/version >$(NULLDEV) || { echo "starting ollama serve"; (ollama serve >$(NULLDEV) 2>&1 &); sleep 5; }
	ollama pull $(DEMO_MODEL)
	$(MAKE) portal-index
	$(PY) -m streamlit run src/app/Home.py --server.port $(PORT) --server.headless true --browser.gatherUsageStats false

# Build (or load) the portal's index and download its models, so the first question isn't slow
portal-index:
	$(PY) -m src.app.pipeline --config $(PORTAL_CONFIG)

# The public demo's corpus: fetch, parse and index only the openly licensed papers (deploy/hf_space/Dockerfile runs this)
demo-open-corpus:
	$(PY) scripts/open_subset.py
	$(PY) scripts/fetch_corpus.py --lock $(CORPUS_LOCK) --only $$($(PY) scripts/open_subset.py --ids)
	$(PY) -m src.ingest --manifest data/manifest/open/Corpus.csv --raw_dir $(RAW_DIR) --out_dir $(PROCESSED_DIR) --log_dir $(LOG_DIR) --lock $(CORPUS_LOCK)
	$(PY) -m src.app.pipeline --config configs/demo_open.yaml --mode hosted

# The hosted entry point, run locally: GEMINI_API_KEY=... make portal-hosted
portal-hosted:
	PORTAL_MODE=hosted PORTAL_CONFIG=configs/demo_open.yaml $(PY) -m streamlit run src/app/hosted.py --server.port $(PORT) --server.headless true --browser.gatherUsageStats false

# The full portal, without the setup steps of make demo
streamlit:
	$(PY) -m streamlit run src/app/Home.py > $(NULLDEV) 2>&1