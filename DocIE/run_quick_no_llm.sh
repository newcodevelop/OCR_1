#!/usr/bin/env bash
set -e
python -m cord_fraud_bench.cli build --out-dir data --split validation --max-docs 20 --variants-per-doc 2 --verbose
