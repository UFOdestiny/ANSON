#!/usr/bin/env bash
# Every stage for one backbone:
#   1. GPU stages (scripts/run_gpu.sh) on the test sets and training pools;
#   2. the second sampling run of the training pools (<model>-x8 in configs/models.yaml: same decoding, independent
#      seeds), which gives K = 8 responses per training question;
#   3. labels and answer clusters of both runs together (scripts/run_labels.sh; Anthropic Message Batches, needs
#      ANTHROPIC_API_KEY);
#   4. evaluation (scripts/run_cpu.sh): fit on the training pools, score the test sets, write the metrics.
# Usage: bash scripts/run_benchmark.sh <model> [gpus=0,1,2,3]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/datasets.sh
MODEL="${1:?usage: run_benchmark.sh <model> [gpus]}"
GPUS="${2:-0,1,2,3}"
SECOND="$(second_run "$MODEL")"
read -r -a POOLS <<< "$(pool_sets)"
bash scripts/run_gpu.sh "$MODEL" "$GPUS"
bash scripts/run_gpu.sh "$SECOND" "$GPUS" "${POOLS[@]}"
bash scripts/run_labels.sh "$MODEL" "$SECOND"
bash scripts/run_cpu.sh "$MODEL"
