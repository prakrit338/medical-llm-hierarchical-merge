from .utils import write_text, ensure_dir
from typing import Optional
import os


def create_yaml_files(
    yaml_output_dir: str,
    base_model_path: str,
    model_a_path: str,
    model_b_path: str,
    dtype: str = "bfloat16",
) -> None:
    """Create MergeKit YAML config files in a target directory.

    This mirrors the notebook configs for linear, slerp, task_arithmetic, and uniform DARE-TIES.
    Paths should point to local directories containing model weights and config.json.
    """
    ensure_dir(yaml_output_dir)

    linear = f"""
models:
  - model: {model_a_path}
    parameters: {{weight: 0.5}}
  - model: {model_b_path}
    parameters: {{weight: 0.5}}
merge_method: linear
dtype: {dtype}
tokenizer: {{source: base, source_path: {base_model_path}}}
""".strip()

    slerp_final = f"""
models:
  - model: {model_a_path}
  - model: {model_b_path}
merge_method: slerp
base_model: {base_model_path}
parameters:
  t: 0.5
dtype: {dtype}
tokenizer: {{source: base, source_path: {base_model_path}}}
""".strip()

    task_arith = f"""
base_model: {base_model_path}
models:
  - model: {model_a_path}
    parameters: {{weight: 0.5}}
  - model: {model_b_path}
    parameters: {{weight: 0.5}}
merge_method: task_arithmetic
dtype: {dtype}
tokenizer: {{source: base, source_path: {base_model_path}}}
""".strip()

    uniform_dare_ties_fixed = f"""
models:
  - model: {model_a_path}
    parameters: {{weight: 1.0}}
  - model: {model_b_path}
    parameters: {{weight: 1.0}}
base_model: {base_model_path}
merge_method: dare_ties
parameters:
  density: 0.6
dtype: {dtype}
tokenizer: {{source: base, source_path: {base_model_path}}}
""".strip()

    write_text(os.path.join(yaml_output_dir, "linear.yaml"), linear + "\n")
    write_text(os.path.join(yaml_output_dir, "slerp_final.yaml"), slerp_final + "\n")
    write_text(os.path.join(yaml_output_dir, "task_arith.yaml"), task_arith + "\n")
    write_text(os.path.join(yaml_output_dir, "uniform_dare_ties_fixed.yaml"), uniform_dare_ties_fixed + "\n")
