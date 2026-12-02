"""Device inspection, seeding, and GPU memory management helpers."""

from __future__ import annotations

import gc
import os
import random
from typing import Any, Dict


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch if available."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_gpu_info() -> Dict[str, Any]:
    """Return current CUDA device and VRAM statistics without requiring torch locally."""
    try:
        import torch
    except ImportError:
        return {"torch_available": False, "cuda_available": False}

    if not torch.cuda.is_available():
        return {"torch_available": True, "cuda_available": False, "device": "cpu"}

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    allocated_mb = torch.cuda.memory_allocated(idx) / (1024**2)
    reserved_mb = torch.cuda.memory_reserved(idx) / (1024**2)
    total_mb = props.total_memory / (1024**2)
    return {
        "torch_available": True,
        "cuda_available": True,
        "device_name": props.name,
        "vram_total_mb": round(total_mb, 1),
        "vram_allocated_mb": round(allocated_mb, 1),
        "vram_reserved_mb": round(reserved_mb, 1),
        "vram_free_mb": round(total_mb - reserved_mb, 1),
    }


def clear_gpu_memory() -> None:
    """Release Python garbage and PyTorch CUDA cache between model stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
