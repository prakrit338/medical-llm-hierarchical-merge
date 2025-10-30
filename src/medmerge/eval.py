import os
from typing import Dict, List


def build_lm_eval_command(
    model_name: str,
    model_path: str,
    output_base: str,
    tasks: str = "medqa_4options,pubmedqa,mmlu_professional_medicine",
    device: str = "cuda:0",
    batch_size: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = True,
    num_fewshot: int = 5,
) -> str:
    """Return an lm-eval-harness command string that mirrors the notebook usage."""
    output_path = os.path.join(output_base, model_name)
    model_args = f"pretrained={model_path},dtype={dtype},trust_remote_code={str(trust_remote_code)}"
    cmd = (
        f"lm_eval --model hf --model_args \"{model_args}\" --tasks {tasks} "
        f"--device {device} --batch_size {batch_size} --output_path {output_path} "
        f"--log_samples --num_fewshot {num_fewshot}"
    )
    return cmd
