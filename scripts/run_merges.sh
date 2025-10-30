#!/usr/bin/env bash
# Example baseline merges using MergeKit. This script is for reference only.
# Update CONFIG_DIR and OUT_DIR to your environment before using.

set -euo pipefail

CONFIG_DIR=${1:-"configs"}
OUT_DIR=${2:-"merged_models"}
FLAGS=${FLAGS:-"--copy-tokenizer --cuda --allow-crimes --out-shard-size 5B"}

mkdir -p "$OUT_DIR"

echo "Running linear merge..."
mergekit-yaml "$CONFIG_DIR/linear.yaml" "$OUT_DIR/merged_BioMistral_TachyHealth_Linear" $FLAGS || true

echo "Running slerp merge..."
mergekit-yaml "$CONFIG_DIR/slerp_final.yaml" "$OUT_DIR/merged_BioMistral_TachyHealth_SLERP" $FLAGS || true

echo "Running task arithmetic merge..."
mergekit-yaml "$CONFIG_DIR/task_arith.yaml" "$OUT_DIR/merged_BioMistral_TachyHealth_TaskArith" $FLAGS || true

echo "Running uniform DARE-TIES merge..."
mergekit-yaml "$CONFIG_DIR/uniform_dare_ties_fixed.yaml" "$OUT_DIR/merged_BioMistral_TachyHealth_UniformDARE" $FLAGS || true

echo "Baseline merges finished (check above for any errors)."
