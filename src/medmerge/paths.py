from dataclasses import dataclass
import os

@dataclass
class ProjectPaths:
    base_dir: str
    models_dir: str
    merged_models_dir: str
    eval_results_dir: str

    def ensure(self) -> None:
        os.makedirs(self.base_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.merged_models_dir, exist_ok=True)
        os.makedirs(self.eval_results_dir, exist_ok=True)
