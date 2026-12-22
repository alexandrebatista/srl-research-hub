#!/usr/bin/env bash
# Run one srltransfer job on an HTCondor execute node (see cluster/README.md).
#
# Usage: run_job.sh <arguments of python...>
#
# The job's scratch directory (the current directory) must hold the three archives that
# setup_env.sh makes, sent with transfer_input_files:
#   srltransfer-env.tar.gz    Python, packed with conda-pack
#   srltransfer-java.tar.gz   a Java runtime with the modules the engine jars use (jlink)
#   srltransfer-code.tar.gz   the hub at one commit
# They are unpacked, `python <arguments>` runs with the hub importable and that Java
# first on the PATH, and what was unpacked is removed again, with the job's temporary
# files, so
# HTCondor sends back only the files the job wrote. A first argument that names a file
# of the hub, such as cluster/check_node.py, runs that file.
#
# SRLTRANSFER_MEMORY_MB, the job's request_memory, caps Java's heap at three quarters
# of it, leaving the rest to Python and to the JVM itself. The exit status is the job's.
set -euo pipefail

scratch=$PWD
env_dir=$scratch/srltransfer-env
java_dir=$scratch/srltransfer-java
code_dir=$scratch/srltransfer-code
tmp_dir=$scratch/srltransfer-tmp

for archive in srltransfer-env.tar.gz srltransfer-java.tar.gz srltransfer-code.tar.gz; do
    if [[ ! -f $scratch/$archive ]]; then
        echo "run_job.sh: $archive is missing from $scratch; list it in transfer_input_files" >&2
        exit 2
    fi
done
if [[ -n ${SRLTRANSFER_MEMORY_MB:-} && ! $SRLTRANSFER_MEMORY_MB =~ ^[0-9]+$ ]]; then
    echo "run_job.sh: SRLTRANSFER_MEMORY_MB must be a number of megabytes, not '$SRLTRANSFER_MEMORY_MB'" >&2
    exit 2
fi

trap 'rm -rf "$env_dir" "$java_dir" "$code_dir" "$tmp_dir"' EXIT
mkdir -p "$env_dir" "$java_dir" "$code_dir" "$tmp_dir"
tar -xzf "$scratch/srltransfer-env.tar.gz" -C "$env_dir"
tar -xzf "$scratch/srltransfer-java.tar.gz" -C "$java_dir"
tar -xzf "$scratch/srltransfer-code.tar.gz" -C "$code_dir"
# conda-unpack fixes the paths inside the environment; it is a Python script.
"$env_dir/bin/python" "$env_dir/bin/conda-unpack"

export SRLTRANSFER_ENV=$env_dir
# The commit of the code, which git archive writes in the archive's header, for the job's
# results to record.
SRLTRANSFER_COMMIT=$("$env_dir/bin/python" -c 'import sys, tarfile
print(tarfile.open(sys.argv[1]).pax_headers.get("comment", ""))' "$scratch/srltransfer-code.tar.gz")
export SRLTRANSFER_COMMIT
# The engines' temporary directories (when a job gives no work_dir) go here and are
# removed with the rest, instead of piling up in the node's /tmp.
export TMPDIR=$tmp_dir
export JAVA_HOME=$java_dir
export PATH=$java_dir/bin:$env_dir/bin:$PATH
export PYTHONPATH=$code_dir/src${PYTHONPATH:+:$PYTHONPATH}
if [[ -n ${SRLTRANSFER_MEMORY_MB:-} ]]; then
    heap="-Xmx$((SRLTRANSFER_MEMORY_MB * 3 / 4))m"
    export JAVA_TOOL_OPTIONS=${JAVA_TOOL_OPTIONS:+$JAVA_TOOL_OPTIONS }$heap
fi

if [[ $# -gt 0 && -f $code_dir/$1 ]]; then
    set -- "$code_dir/$1" "${@:2}"
fi
"$env_dir/bin/python" "$@"
