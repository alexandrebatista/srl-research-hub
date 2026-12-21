"""Check that a node can run the hub: Python, Java, the datasets and the engine.

Trains RDN-B with 2 trees on imdb's first fold, tests it on the second, and writes
check-<host>.json in the current directory (HTCondor sends it back). Run it as a job
with run_job.sh, or locally with the hub importable.
"""

import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from srltransfer import RDNBoost, load_fold

start = time.time()
java = subprocess.run(["java", "-version"], capture_output=True, text=True)
work_dir = Path(tempfile.mkdtemp(prefix="check-", dir="."))
try:
    model = RDNBoost(n_trees=2, seed=1, work_dir=work_dir).fit(load_fold("imdb", 0))
    auc_pr = model.evaluate(load_fold("imdb", 1)).auc_pr
finally:
    shutil.rmtree(work_dir)

host = platform.node() or "unknown"
report = {
    "host": host,
    "python": platform.python_version(),
    # The first line that names the version: with JAVA_TOOL_OPTIONS set (run_job.sh sets
    # it), java says "Picked up JAVA_TOOL_OPTIONS" first.
    "java": next(line for line in (java.stderr + java.stdout).splitlines() if " version " in line),
    "auc_pr": auc_pr,
    "seconds": round(time.time() - start, 1),
}
Path(f"check-{host}.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
