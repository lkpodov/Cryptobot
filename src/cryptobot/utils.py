from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


UTC = "UTC"
RUN_ID_RE = re.compile(r"^\d{8}_\d{6}$")
RUN_ID_FRIENDLY_RE = re.compile(r"^r\d{8}_\d{3}$")
DOCTOR_RUN_ID_RE = re.compile(r"^doctor_\d{8}_\d{6}$")
DOCTOR_RUN_ID_FRIENDLY_RE = re.compile(r"^doctor_\d{8}_\d{3}$")


def utc_now() -> pd.Timestamp:
    now = pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        return now.tz_localize(UTC)
    return now.tz_convert(UTC)


def parse_utc_date(s: Optional[str]) -> Optional[pd.Timestamp]:
    if s is None:
        return None
    ts = pd.Timestamp(s)
    if ts.tzinfo is None:
        ts = ts.tz_localize(UTC)
    else:
        ts = ts.tz_convert(UTC)
    return ts


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if str(path).endswith(".gz"):
        return pd.read_csv(path, compression="gzip")
    return pd.read_csv(path)


def write_csv(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    if str(path).endswith(".gz"):
        df.to_csv(path, index=index, compression="gzip")
    else:
        df.to_csv(path, index=index)


def atomic_write_text(text: str, path: str | Path, encoding: str = "utf-8") -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def atomic_write_json(obj: Any, path: str | Path) -> None:
    atomic_write_text(json.dumps(obj, ensure_ascii=False, indent=2), path)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_dict(obj: Dict[str, Any]) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_metadata(path: str | Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = Path(path)
    out: Dict[str, Any] = {
        "path": str(p),
        "exists": p.exists(),
        "size_bytes": 0,
        "mtime_utc": None,
        "sha256": None,
    }
    if p.exists():
        st = p.stat()
        out["size_bytes"] = int(st.st_size)
        out["mtime_utc"] = pd.Timestamp(st.st_mtime, unit="s", tz=UTC).isoformat()
        out["sha256"] = sha256_file(p)
    if extra:
        out.update(extra)
    return out


def filter_kwargs_by_signature(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(callable_obj).parameters
    return {k: v for k, v in kwargs.items() if k in sig}


def _is_valid_run_dir(p: Path, require_models: bool = True) -> bool:
    if not p.is_dir():
        return False
    if not (
        RUN_ID_RE.match(p.name)
        or RUN_ID_FRIENDLY_RE.match(p.name)
        or DOCTOR_RUN_ID_RE.match(p.name)
        or DOCTOR_RUN_ID_FRIENDLY_RE.match(p.name)
    ):
        return False
    if not require_models:
        return True
    modern = p / "models" / "binary_up_down" / "ensemble" / "model.joblib"
    legacy = p / "models" / "binary_ensemble.joblib"
    return modern.exists() or legacy.exists()


def find_latest_run_id(artifacts_dir: str | Path, require_models: bool = True) -> Optional[str]:
    artifacts_dir = Path(artifacts_dir)
    ptr = artifacts_dir / "predictions" / "latest_run_id.txt"
    if ptr.exists():
        rid = ptr.read_text(encoding="utf-8").strip()
        if rid and _is_valid_run_dir(artifacts_dir / "runs" / rid, require_models=require_models):
            return rid

    runs_dir = artifacts_dir / "runs"
    if not runs_dir.exists():
        return None
    candidates = [p.name for p in runs_dir.iterdir() if _is_valid_run_dir(p, require_models=require_models)]
    if not candidates:
        return None
    return max(candidates, key=lambda rid: (runs_dir / rid).stat().st_mtime)


def make_run_id(artifacts_dir: str | Path, prefix: str = "r") -> str:
    artifacts_dir = Path(artifacts_dir)
    runs_dir = ensure_dir(artifacts_dir / "runs")
    day_str = utc_now().strftime("%Y%m%d")
    base_prefix = f"{prefix}{day_str}_"
    max_seq = 0
    for p in runs_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if not name.startswith(base_prefix):
            continue
        tail = name[len(base_prefix):]
        if len(tail) == 3 and tail.isdigit():
            max_seq = max(max_seq, int(tail))
    return f"{base_prefix}{max_seq + 1:03d}"


def make_doctor_run_id(artifacts_dir: str | Path) -> str:
    artifacts_dir = Path(artifacts_dir)
    runs_dir = ensure_dir(artifacts_dir / "runs")
    day_str = utc_now().strftime("%Y%m%d")
    base_prefix = f"doctor_{day_str}_"
    max_seq = 0
    for p in runs_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if not name.startswith(base_prefix):
            continue
        tail = name[len(base_prefix):]
        if len(tail) == 3 and tail.isdigit():
            max_seq = max(max_seq, int(tail))
    return f"{base_prefix}{max_seq + 1:03d}"


def write_latest_run_pointer(artifacts_dir: str | Path, run_id: str) -> None:
    artifacts_dir = Path(artifacts_dir)
    predictions_dir = ensure_dir(artifacts_dir / "predictions")
    runs_dir = ensure_dir(artifacts_dir / "runs")
    atomic_write_text(run_id + os.linesep, predictions_dir / "latest_run_id.txt")
    atomic_write_text(run_id + os.linesep, runs_dir / "latest.txt")

    link_path = runs_dir / "latest"
    target = runs_dir / run_id
    try:
        if link_path.exists() or link_path.is_symlink():
            if link_path.is_symlink() or link_path.is_file():
                link_path.unlink()
        link_path.symlink_to(target, target_is_directory=True)
    except Exception:
        # Windows often forbids symlink creation without elevated privileges.
        pass


def safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def safe_int(x: Any) -> int:
    try:
        return int(x)
    except Exception:
        return 0
