#!/usr/bin/env bash
set -e

python -m cord_fraud_bench.cli build \
  --out-dir data \
  --split validation \
  --max-docs 100 \
  --variants-per-doc 5 \
  --inpaint-backend simple_lama \
  --use-llm \
  --llm-model qwen2.5:7b-instruct \
  --llm-base-url http://localhost:11434 \
  --llm-timeout 180 \
  --verbose