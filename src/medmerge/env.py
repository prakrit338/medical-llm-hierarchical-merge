import subprocess
import torch


def get_gpu_name() -> str:
    if not torch.cuda.is_available():
        return "No GPU"
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "Unknown GPU"


def nvidia_smi() -> str:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
    except Exception as e:
        return f"nvidia-smi unavailable: {e}"
    return out.stdout
