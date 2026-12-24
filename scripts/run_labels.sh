#!/usr/bin/env bash
# Labels and answer clusters of generated runs (LLM steps use paid Anthropic Message Batches; needs
# ANTHROPIC_API_KEY): the answer clusters are cached, math answers the rules reject are graded against the reference,
# math answer pairs are judged for equivalence (clusters), and short-answer responses without a boxed answer get an
# extracted answer. Verdicts are cached per answer string, so reruns only send new requests.
# Usage: bash scripts/run_labels.sh <model> [<model> ...]
#   Runs whose responses are pooled (a backbone and its second run, e.g. qwen3-8b qwen3-8b-x8) are passed together.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
[ $# -ge 1 ] || { echo "usage: run_labels.sh <model> [<model> ...]" >&2; exit 1; }
R="$PY -m uqbench.labeling.regrade"
E="$PY -m uqbench.labeling.extract"
$R clusters --models "$@"
$R rules --models "$@"
$R submit --models "$@" && $R status --wait --interval 60
$R apply --models "$@"
group=$(IFS=,; echo "$*")
$R pairs-submit --groups "$group" && $R status --wait --interval 60
$R pairs-apply --models "$@"
$E submit --models "$@" && $E status --wait --interval 60
$E apply --models "$@"
