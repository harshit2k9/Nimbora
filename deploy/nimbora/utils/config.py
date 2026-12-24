"""Configuration loading and path helpers."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_ROOT_MARKER = "config/config.yaml"


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from this file / cwd until the repo root (contains config/config.yaml)."""
    p = Path(start or __file__).resolve()
    if p.is_file():
        p = p.parent
    for cand in [p, *p.parents]:
        if (cand / _ROOT_MARKER).exists():
            return cand
    # Fallback: cwd
    cwd = Path.cwd().resolve()
    if (cwd / _ROOT_MARKER).exists():
        return cwd
    raise FileNotFoundError("Could not locate Nimbora project root (config/config.yaml)")


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    root = find_project_root()
    cfg_path = Path(path) if path else root / _ROOT_MARKER
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root() -> Path:
    return find_project_root()


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


def ensure_dirs(*paths: str | Path) -> None:
    for p in paths:
        resolve(p).mkdir(parents=True, exist_ok=True)
