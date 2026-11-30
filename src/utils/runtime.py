"""Runtime helpers: deterministic seeding, GPU memory cleanup, environment snapshot, and timing."""

import gc
import os
import platform
import random
import subprocess
import time
from typing import Dict

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_gpu() -> None:
    """Release unused Python and CUDA cached memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def configure_cuda(require_gpu: bool = True) -> torch.device:
    """Configure CUDA backend flags (TF32 & cuDNN benchmark) and return the active device."""
    if not torch.cuda.is_available():
        if require_gpu:
            raise RuntimeError("CUDA GPU not found. CR-IT2-Former experiments require a GPU.")
        return torch.device("cpu")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return device


def collect_env_info(device: torch.device) -> Dict[str, object]:
    """Collect hardware and software environment metadata for reproducibility."""
    import huggingface_hub
    import transformers

    info: Dict[str, object] = {
        "device": str(device),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "python": platform.python_version(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_total_memory_GB"] = round(
            torch.cuda.get_device_properties(device).total_memory / (1024**3), 2
        )
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            info["driver"] = (
                smi.stdout.strip().splitlines()[0] if smi.returncode == 0 and smi.stdout.strip() else "unknown"
            )
        except Exception:
            info["driver"] = "unknown"
    return info


class Timer:
    """Wall-clock elapsed time helper formatted in hours."""

    def __init__(self) -> None:
        self.t_start = time.time()

    def elapsed(self) -> str:
        return f"{(time.time() - self.t_start) / 3600:.2f} h"
