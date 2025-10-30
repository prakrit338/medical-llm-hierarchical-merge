#!/usr/bin/env bash
# Example evaluation using lm-eval-harness. For reference only.
# Usage:
#   bash scripts/run_eval.sh <MODEL_PATH> <MODEL_NAME> <OUTPUT_BASE>
# Example:
#   bash scripts/run_eval.sh \
#     /path/to/merged_models/merged_BioMistral_TachyHealth_Linear \
#     Merge_Linear \
#     /path/to/eval_results_A100_bf16_5shot

set -euo pipefail

MODEL_PATH=${1:?"Model path required"}
MODEL_NAME=${2:?"Model name required"}
OUTPUT_BASE=${3:?"Output base dir required"}
TASKS=${TASKS:-"medqa_4options,pubmedqa,mmlu_professional_medicine"}
DEVICE=${DEVICE:-"cuda:0"}
BATCH_SIZE=${BATCH_SIZE:-"auto"}
DTYPE=${DTYPE:-"bfloat16"}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-"True"}
FEWSHOT=${FEWSHOT:-5}

mkdir -p "$OUTPUT_BASE/$MODEL_NAME"

MODEL_ARGS="pretrained=${MODEL_PATH},dtype=${DTYPE},trust_remote_code=${TRUST_REMOTE_CODE}"

CMD=(
  lm_eval --model hf \
    --model_args "$MODEL_ARGS" \
    --tasks "$TASKS" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --output_path "$OUTPUT_BASE/$MODEL_NAME" \
    --log_samples \
    --num_fewshot "$FEWSHOT"
)

echo "Running: ${CMD[*]}"
"${CMD[@]}" || true

echo "Done. Check $OUTPUT_BASE/$MODEL_NAME for results.json."
