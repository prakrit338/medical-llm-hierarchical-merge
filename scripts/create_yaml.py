#!/usr/bin/env python3
import argparse
from medmerge.merge_yaml import create_yaml_files


def main():
    p = argparse.ArgumentParser(description="Create MergeKit YAML configs")
    p.add_argument("--yaml-dir", required=True, help="Directory to write YAML files into")
    p.add_argument("--base", required=True, help="Path to base model directory")
    p.add_argument("--a", required=True, help="Path to model A directory")
    p.add_argument("--b", required=True, help="Path to model B directory")
    p.add_argument("--dtype", default="bfloat16", help="dtype to set in YAML (default: bfloat16)")
    args = p.parse_args()

    create_yaml_files(
        yaml_output_dir=args.yaml_dir,
        base_model_path=args.base,
        model_a_path=args.a,
        model_b_path=args.b,
        dtype=args.dtype,
    )
    print(f"YAML configs written to {args.yaml_dir}")


if __name__ == "__main__":
    main()
