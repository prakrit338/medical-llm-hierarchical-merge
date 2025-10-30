from typing import Dict, List
import os

DEFAULT_FLAGS = "--copy-tokenizer --cuda --allow-crimes --out-shard-size 5B"


def build_merge_commands(yaml_dir: str, merged_base_dir: str, flags: str = DEFAULT_FLAGS) -> List[str]:
    """Return example MergeKit commands for baseline merges.

    These are strings intended to be run manually in a suitable environment.
    """
    merges = [
        ("linear.yaml", "merged_BioMistral_TachyHealth_Linear"),
        ("slerp_final.yaml", "merged_BioMistral_TachyHealth_SLERP"),
        ("task_arith.yaml", "merged_BioMistral_TachyHealth_TaskArith"),
        ("uniform_dare_ties_fixed.yaml", "merged_BioMistral_TachyHealth_UniformDARE"),
    ]
    cmds: List[str] = []
    for yaml_file, out_name in merges:
        out_dir = os.path.join(merged_base_dir, out_name)
        yaml_path = os.path.join(yaml_dir, yaml_file)
        cmds.append(
            f"mergekit-yaml {yaml_path} \"{out_dir}\" {flags}"
        )
    return cmds
