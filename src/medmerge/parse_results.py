import json
import os
from typing import Iterable, List, Dict, Optional

import pandas as pd


def _read_results_json(results_path: str) -> Optional[Dict]:
    if not os.path.isfile(results_path):
        return None
    try:
        with open(results_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def parse_results_to_dataframe(eval_dir: str, tasks: Iterable[str]) -> pd.DataFrame:
    """Parse lm-eval-harness results.json files into a summary DataFrame.

    - eval_dir: directory containing one subfolder per model run, each with results.json
    - tasks: iterable of task names (e.g., ["medqa_4options", "pubmedqa", "mmlu_professional_medicine"])

    Returns a DataFrame with models as rows and tasks as columns, containing percentages as strings.
    Missing files/metrics are labeled clearly.
    """
    tasks = list(tasks)
    rows: List[Dict[str, str]] = []

    if not os.path.isdir(eval_dir):
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")

    for entry in sorted(os.listdir(eval_dir)):
        model_dir = os.path.join(eval_dir, entry)
        if not os.path.isdir(model_dir):
            continue
        results_path = os.path.join(model_dir, "results.json")
        data = _read_results_json(results_path)
        row: Dict[str, str] = {"Model": entry}

        if not data or "results" not in data:
            for t in tasks:
                row[t] = "Not Found"
            rows.append(row)
            continue

        for t in tasks:
            val = None
            task_blob = data["results"].get(t)
            if isinstance(task_blob, dict):
                # Try common keys
                for key in ("acc_norm,none", "acc,none", "acc"):
                    if key in task_blob:
                        try:
                            num = float(task_blob[key])
                            val = f"{num * 100:.2f}%"
                            break
                        except Exception:
                            pass
            row[t] = val if val is not None else "N/A"

        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["Model"] + tasks).set_index("Model")

    df = pd.DataFrame(rows).set_index("Model")
    # Order columns as tasks
    ordered = [t for t in tasks if t in df.columns]
    return df[ordered]


def save_dataframe_to_csv(df: pd.DataFrame, out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv)
