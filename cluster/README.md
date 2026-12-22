# Running the hub on an HTCondor cluster

The library needs Python 3.10+ and Java 11+, nothing else. Clusters often have an older
Python, no Java, and no root access, and their execute nodes may not see the submit
machine's files. These scripts build a self-contained environment once and send it,
with the hub's code and data, to every job.

| File | What it does |
| --- | --- |
| `setup_env.sh` | Builds, without root, three archives: Python 3.10 (micromamba and conda-forge, packed with conda-pack), a Java 17 runtime with only the modules the engine jars use (`jdeps` and `jlink`), and the hub's code; checks them by running `check_node.py` through `run_job.sh` |
| `run_job.sh` | The job's executable: unpacks the archives in the job's scratch directory, runs `python <arguments>` with the hub importable and that Java first on the PATH, caps Java's heap, removes what it unpacked and the job's temporary files |
| `job.sub` | Submit file: one job per line of `jobs.txt` |
| `jobs.txt` | One line per job, the arguments of `python`; starts with the node check |
| `check_node.py` | Trains a small RDN-B on imdb and writes `check-<host>.json`: shows that a node has working Python, Java, data and engine |

## Setting up

On the submit machine, from a clone of the hub:

```bash
cluster/setup_env.sh ~/srltransfer-cluster
```

It downloads micromamba (checked against a pinned SHA-256) and the packages into the
given directory, about 0.9 GB with the package cache. micromamba also leaves a few
small files in the home directory (`~/.conda/environments.txt`, `~/.mamba/`,
`~/.cache/conda/`). The three archives together were about 70 MB on macOS (Python
33 MB, Java 29 MB, code 7 MB); the script prints their sizes at the end, to check
against the cluster's limits on transferred files. The code archive is the clone's
HEAD; uncommitted changes are left out, and `code-commit.txt` records the commit.
Re-run it after pulling new code. Its last step trains a small model on the submit
machine; where that is not welcome, `cluster/setup_env.sh --no-check ~/srltransfer-cluster`
leaves the check to the first job.

## Running jobs

```bash
cd ~/srltransfer-cluster && condor_submit job.sub
```

Start with the node check alone (the `jobs.txt` that setup writes). Each job sends back
`check-<host>.json`; `logs/` holds each job's output and errors. Then replace the lines
of `jobs.txt` with real jobs, one per line: a script of the hub, by its path in the
repository, and its arguments, such as `cluster/check_node.py`. Keep the arguments
free of spaces and quotes, which HTCondor splits and passes in its own way. A job
script should write its results as files in the current directory: HTCondor sends
those back, while `run_job.sh` removes the unpacked environment and code. It should
write them as it advances and record all that a later analysis may need (each example's
score, the model, times, memory, settings), since repeating a slow job costs hours.
`SRLTRANSFER_COMMIT` holds the commit of the code, to record too. HTCondor sends the
files back when the job exits, even with an error, but not when the job is removed
(`condor_rm`): a script should stop itself at a time limit, as
[`recursion_leak.py`](../experiments/recursion_leak.py) does. Scripts run
from the code archive, so commit them and re-run the setup before submitting.

## Sharing the cluster

`job.sub` queues every job of `jobs.txt` but gives the cluster at most 20 at a time
(`max_materialize`), after other users' jobs (`nice_user`). HTCondor may have no limit
per user and may not interrupt a running job for someone else's, so that number is what
leaves slots free for others: keep it below the number of slots. Each job uses one core.
Before submitting, look at the queue (`condor_q -allusers -totals`) and the free slots
(`condor_status -avail`); stop jobs by their exact number (`condor_rm <number>`).

## Memory

A job only runs on a slot with the memory and disk it asks for. Set `memory_mb` in
`job.sub` to the peak memory of one job, measured on a few jobs first (the recursion
measurement used up to 502 MB and 0.42 GB of disk). HTCondor reserves that much, and `run_job.sh` caps Java's heap at three quarters
of it, so a job that needs more fails with an out-of-memory error instead of making the
node swap. Without the cap, Java sizes its heap from the whole machine's memory.

## To confirm on a new cluster

- Whether the nodes share a file system with the submit machine: if they do, jobs could
  read the environment in place instead of receiving it.
- The limits on transferred files, per file and per job.
- Whether the nodes reach the internet: the setup downloads, the jobs never do.
