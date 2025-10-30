#!/usr/bin/env python3
import argparse
from medmerge.parse_results import parse_results_to_dataframe, save_dataframe_to_csv


def main():
    p = argparse.ArgumentParser(description="Parse lm-eval results into a summary CSV")
    p.add_argument("--eval-dir", required=True, help="Evaluation results base directory")
    p.add_argument("--tasks", required=True, help="Comma-separated task names")
    p.add_argument("--out", required=True, help="Output CSV path")
    args = p.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    df = parse_results_to_dataframe(args.eval_dir, tasks)
    save_dataframe_to_csv(df, args.out)
    print(f"Saved summary to {args.out}")


if __name__ == "__main__":
    main()
