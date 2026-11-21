"""Run metadata stamped into every results file."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_sha() -> str:
    sha = _run(["git", "rev-parse", "HEAD"]) or "unknown"
    dirty = _run(["git", "status", "--porcelain", "--untracked-files=no"])
    return sha + ("-dirty" if dirty else "")


_START_SHA = git_sha()  # the code that is running, even if commits land while it runs


def run_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": _START_SHA,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "python": platform.python_version(),
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if torch.cuda.is_available():
        meta["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        meta["driver"] = driver.splitlines()[0] if driver else None
    else:
        meta["gpus"] = []
        meta["device"] = platform.processor() or platform.machine()
    return meta


def write_result(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write ``payload`` plus run metadata to ``path`` (JSON)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": run_metadata(), **payload}, indent=2) + "\n")
    return path


def read_result(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
