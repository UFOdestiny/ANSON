#!/usr/bin/env bash
# GPU stages for one run: sampling (vLLM) and teacher-forced replay (token statistics and hidden states). With extra
# estimator stages installed under baselines/pipeline, their GPU signals are computed as well. Sampling and replay
# skip finished questions and files, so an interrupted run resumes.
# Usage: bash scripts/run_gpu.sh <model> [gpus=0,1,2,3] [dataset ...]
#   Default datasets: the generated datasets of the test sets and training pools (configs/benchmark.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/datasets.sh
MODEL="${1:?usage: run_gpu.sh <model> [gpus] [dataset ...]}"
GPUS="${2:-0,1,2,3}"
if [ $# -gt 2 ]; then SETS=("${@:3}"); else read -r -a SETS <<< "$(sets)"; fi
for stage in generate replay; do
  "$PY" -m uqbench.pipeline.$stage --model "$MODEL" --gpus "$GPUS" --datasets "${SETS[@]}"
done
if [ -d baselines/pipeline ]; then
  for stage in energy followup reward; do
    "$PY" -m baselines.pipeline.$stage --model "$MODEL" --gpus "$GPUS" --datasets "${SETS[@]}"
  done
fi
