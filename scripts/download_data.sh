#!/usr/bin/env bash
# Download the raw benchmark datasets into $DATASETS_DIR/raw at the revisions behind the paper's frozen splits, then
# build the processed jsonl files (python -m uqbench.pipeline.data).
# GPQA is gated: accept its terms on Hugging Face and set HF_TOKEN first.
# Usage: bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
RAW="${DATASETS_DIR:-datasets}/raw"
mkdir -p "$RAW"
fetch() {   # fetch <repo> <revision> [hf download options]
  hf download --repo-type dataset "$1" --revision "$2" --local-dir "$RAW/${1//\//_}" "${@:3}" > /dev/null
  echo "downloaded $1"
}
fetch HuggingFaceH4/MATH-500     6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be
fetch math-ai/olympiadbench      4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84
fetch math-ai/minervamath        ee46ddc498933b1977577953250ca5c66be64f96
fetch math-ai/aime24             83a7f387baaa524a8bda0022eac0541582297103
fetch math-ai/aime25             563bb8404243c5f09de6ec262f2db674fe5bce9b
fetch MathArena/aime_2026        d2de22f3c656b4f56cf8981212186377d1e23bc3
fetch Idavidrein/gpqa            83022cefff930aea54f654c0b282e74b9eeda5c6
fetch TIGER-Lab/MMLU-Pro         b189ec765aa7ed75c8acfea42df31fdae71f97be
fetch m-a-p/SuperGPQA            4430d4458112c7d4497fdcf94d7cc223313d6acf
fetch EleutherAI/hendrycks_math  21a5633873b6a120296cce3e2df9d5550074f4a3
fetch mandarjoshi/trivia_qa      0f7faf33a3908546c6fd5b73a660e0f8ff173c2f --include "rc.nocontext/validation-*"
"$PY" -m uqbench.pipeline.data
