"""Environment-aware configuration and path resolution (local & Colab Drive)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def is_colab() -> bool:
    """Detect whether execution is running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content/drive")


def load_config(
    config_path: str | Path = "configs/default.json",
    data_dir: Optional[str | Path] = None,
    drive_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load JSON configuration and resolve local vs. Colab paths cleanly."""
    cfg_file = Path(config_path)
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = json.load(fh)

    paths = cfg["paths"]
    colab_mode = is_colab()

    if drive_root is not None:
        artifact_root = Path(drive_root)
    elif colab_mode:
        artifact_root = Path(paths["colab_drive_root"])
    else:
        artifact_root = Path(paths["local_root"]).resolve()

    if data_dir is not None:
        resolved_data_dir = Path(data_dir)
    elif colab_mode and Path(paths["colab_data_dir"]).exists():
        resolved_data_dir = Path(paths["colab_data_dir"])
    elif colab_mode:
        # Fallback if user placed English folder directly under Drive root
        candidate = artifact_root / "English"
        resolved_data_dir = candidate if candidate.exists() else Path(paths["colab_data_dir"])
    else:
        resolved_data_dir = Path(paths["local_data_dir"]).resolve()

    cfg["runtime"]["is_colab"] = colab_mode
    cfg["resolved"] = {
        "artifact_root": str(artifact_root),
        "data_dir": str(resolved_data_dir),
    }
    return cfg


def get_data_file(cfg: Dict[str, Any], file_key: str) -> Path:
    """Return full path to one of the named dataset files in config."""
    rel = cfg["paths"]["files"][file_key]
    return Path(cfg["resolved"]["data_dir"]) / rel


def get_artifact_dir(cfg: Dict[str, Any], dir_key: str, create: bool = True) -> Path:
    """Return full path to a persistent artifact/cache directory."""
    rel = cfg["paths"]["artifacts"][dir_key]
    p = Path(cfg["resolved"]["artifact_root"]) / rel
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_project_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Create all configured artifact/cache/output directories."""
    return {k: get_artifact_dir(cfg, k, create=True) for k in cfg["paths"]["artifacts"]}
