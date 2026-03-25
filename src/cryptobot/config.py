from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update nested dicts (pure function)."""
    out = copy.deepcopy(base)
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_extends(path: Path, seen: Optional[set[Path]] = None) -> Dict[str, Any]:
    path = Path(path).resolve()
    seen = set(seen or set())
    if path in seen:
        raise ValueError(f"Config extends cycle detected at {path}")
    seen.add(path)

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} is not a YAML mapping.")
    parent_ref = cfg.pop("extends", None)
    if parent_ref:
        parent_path = (path.parent / str(parent_ref)).resolve()
        base = _load_yaml_with_extends(parent_path, seen=seen)
        cfg = deep_update(base, cfg)
    return cfg


def load_config(path: str | Path, mode: Optional[str] = None) -> Dict[str, Any]:
    path = Path(path)
    cfg = _load_yaml_with_extends(path)
    if mode:
        modes = cfg.get("modes", {})
        if mode not in modes:
            raise ValueError(f"Unknown mode={mode}. Available: {list(modes.keys())}")
        cfg = deep_update(cfg, modes.get(mode, {}))

    cfg["_config_path"] = str(path.resolve())

    return cfg
