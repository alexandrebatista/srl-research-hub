#!/usr/bin/env bash
# Build, without root, what srltransfer jobs need on an HTCondor cluster (see README.md).
#
# Usage: cluster/setup_env.sh [--no-check] [DIR]      (default: ~/srltransfer-cluster)
#
# Run it from a clone of the hub, on the cluster's submit machine (or any machine of
# the same platform as the execute nodes). It writes to DIR:
#   micromamba                 a pinned micromamba, checked against its SHA-256
#   env/                       Python 3.10 from conda-forge
#   tools/                     conda-pack and OpenJDK 17, to build the archives
#   packages.txt               the exact packages of env/ and tools/
#   srltransfer-env.tar.gz     env/ packed with conda-pack, to send to the nodes
#   java/                      a Java runtime with only the modules the engine jars use
#   srltransfer-java.tar.gz    java/, to send to the nodes (much smaller than a JDK)
#   srltransfer-code.tar.gz    the hub at the clone's HEAD (git archive)
#   code-commit.txt            that commit
#   run_job.sh, job.sub, jobs.txt, logs/   ready for condor_submit job.sub
# It ends by running cluster/check_node.py through run_job.sh with those archives, which
# trains a small model on this machine; --no-check leaves that to the first job.
# Re-running rebuilds everything but the package cache, DIR/mamba, and jobs.txt.
set -euo pipefail

MICROMAMBA_VERSION=2.10.0-0
PYTHON=python=3.10
JDK=openjdk=17

check_archives=true
if [[ ${1:-} == --no-check ]]; then
    check_archives=false
    shift
fi
if [[ ${1:-} == -* || $# -gt 1 ]]; then
    echo "usage: setup_env.sh [--no-check] [DIR]" >&2
    exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dir=${1:-$HOME/srltransfer-cluster}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)
        platform=linux-64
        expected=443d1d661dae658b6759b11202ab3f914678e4a0fff571d27c0d574182d1b520 ;;
    Darwin-arm64)  # to try the setup on a Mac; the nodes need the Linux build
        platform=osx-arm64
        expected=ac64879196cd2dac613001da3ca6692d50a2ae1610abea22de054de24dae6476 ;;
    *) echo "setup_env.sh: no micromamba pinned for $(uname -s) $(uname -m)" >&2; exit 2 ;;
esac

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

micromamba=$dir/micromamba
if [[ ! -x $micromamba || $(sha256 "$micromamba") != "$expected" ]]; then
    echo "Downloading micromamba $MICROMAMBA_VERSION ($platform)"
    curl -fsSL -o "$micromamba.part" \
        "https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-$platform"
    if [[ $(sha256 "$micromamba.part") != "$expected" ]]; then
        rm -f "$micromamba.part"
        echo "setup_env.sh: the downloaded micromamba does not match its pinned SHA-256" >&2
        exit 1
    fi
    chmod +x "$micromamba.part"
    mv "$micromamba.part" "$micromamba"
fi

export MAMBA_ROOT_PREFIX=$dir/mamba   # package cache, kept inside DIR
# --no-rc: ignore the user's .condarc/.mambarc, so the environment is the same for everyone.
mamba() { "$micromamba" "$@" --no-rc --yes --override-channels --channel conda-forge; }
echo "Creating the environment in $dir/env"
mamba create --prefix "$dir/env" "$PYTHON"
mamba create --prefix "$dir/tools" python conda-pack "$JDK"
{ "$micromamba" list --no-rc --prefix "$dir/env"; "$micromamba" list --no-rc --prefix "$dir/tools"; } \
    > "$dir/packages.txt"

echo "Building a Java runtime for the engine jars"
jdk_bin=$(dirname "$(find "$dir/tools" -name jlink -path '*/bin/*' | head -n 1)")
if [[ ! -x $jdk_bin/jlink || ! -x $jdk_bin/jdeps ]]; then
    echo "setup_env.sh: no jlink and jdeps in $dir/tools" >&2
    exit 1
fi
modules=$(for jar in "$repo"/src/srltransfer/jars/*.jar; do
    "$jdk_bin/jdeps" --ignore-missing-deps --print-module-deps --multi-release 17 "$jar"
done | tr ',' '\n' | sort -u | paste -sd, -)
echo "Modules: $modules"
rm -rf "$dir/java"
"$jdk_bin/jlink" --add-modules "$modules" --strip-debug --no-man-pages --no-header-files \
    --compress=2 --output "$dir/java"
tar -czf "$dir/srltransfer-java.tar.gz" -C "$dir/java" .

echo "Packing the environment and the code"
"$dir/tools/bin/conda-pack" --prefix "$dir/env" --output "$dir/srltransfer-env.tar.gz" --force --quiet
if [[ -n $(git -C "$repo" status --porcelain --untracked-files=no) ]]; then
    echo "setup_env.sh: warning: uncommitted changes in $repo are not packed" >&2
fi
git -C "$repo" archive --format=tar.gz --output="$dir/srltransfer-code.tar.gz" HEAD
git -C "$repo" rev-parse HEAD > "$dir/code-commit.txt"

cp "$repo/cluster/run_job.sh" "$repo/cluster/job.sub" "$dir/"
[[ -f $dir/jobs.txt ]] || cp "$repo/cluster/jobs.txt" "$dir/jobs.txt"
mkdir -p "$dir/logs"

if $check_archives; then
    echo "Checking the archives with run_job.sh"
    check=$(mktemp -d "$dir/check.XXXXXX")
    trap 'rm -rf "$check"' EXIT
    cp "$dir/srltransfer-env.tar.gz" "$dir/srltransfer-java.tar.gz" "$dir/srltransfer-code.tar.gz" "$check/"
    (cd "$check" && env -u PYTHONPATH bash "$dir/run_job.sh" cluster/check_node.py)
fi

du -h "$dir/srltransfer-env.tar.gz" "$dir/srltransfer-java.tar.gz" "$dir/srltransfer-code.tar.gz"
echo "Done. Next: edit $dir/jobs.txt and job.sub, then: cd $dir && condor_submit job.sub"
