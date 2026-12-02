"""Atomic file I/O and resumable JSONL checkpoint utilities."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set


def atomic_write_json(path: str | Path, obj: Any, indent: int | None = 2) -> Path:
    """Write JSON atomically via a temporary file to prevent Colab partial-write corruption."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=indent)
    os.replace(tmp, target)
    return target


def read_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_pickle(path: str | Path, obj: Any) -> Path:
    """Serialize an object to pickle atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, target)
    return target


def read_pickle(path: str | Path) -> Any:
    """Load a pickle file."""
    with Path(path).open("rb") as fh:
        return pickle.load(fh)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read all valid JSON lines from a checkpoint file (ignoring a truncated tail line if any)."""
    target = Path(path)
    if not target.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Tolerate an incomplete trailing line after sudden session termination.
                continue
    return rows


def load_processed_keys(path: str | Path, key_field: str = "claim_idx") -> Set[Any]:
    """Return the set of already-checkpointed keys from a JSONL cache."""
    return {row[key_field] for row in load_jsonl(path) if key_field in row}


def append_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    """Append records to a JSONL checkpoint and flush immediately to disk/Drive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        fh.flush()
        os.fsync(fh.fileno())
    return count
