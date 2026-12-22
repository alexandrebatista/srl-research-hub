"""What every experiment job records: a JSON file that is never half written, the run's
environment, its time limit and the engine's memory."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import resource
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

from srltransfer.data import Fold


def save(result: dict, path: Path) -> None:
    """Write ``result`` to ``path`` in one step, so the file is never half written."""
    result["updated"] = _now()
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(partial, path)


def environment() -> dict:
    """Where and with which code the job runs."""
    return {
        "commit": os.environ.get("SRLTRANSFER_COMMIT"),  # set by cluster/run_job.sh
        "host": platform.node(),
        "python": platform.python_version(),
        "memory_limit_mb": os.environ.get("SRLTRANSFER_MEMORY_MB"),
        "started": _now(),
    }


def failure(error: Exception, work_dir: Path) -> dict:
    """The error and the end of the engine's last log under ``work_dir``."""
    logs = sorted(work_dir.rglob("*.log"), key=lambda log: log.stat().st_mtime)
    return {
        "status": "failed",
        "error": f"{type(error).__name__}: {error}",
        "engine_log_tail": logs[-1].read_text()[-4000:] if logs else "",
    }


def size(fold: Fold) -> dict[str, int]:
    return {"pos": len(fold.pos), "neg": len(fold.neg), "facts": len(fold.facts)}


def engine_peak_mb() -> float:
    """Peak resident memory of the largest engine process so far."""
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)  # bytes on macOS, else KB


@contextlib.contextmanager
def time_limit(hours: float):
    """Raise ``TimeoutError`` in the block after ``hours``."""
    def stop(signum, frame):
        raise TimeoutError("the job reached its time limit (--max-hours)")

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, hours * 3600)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
