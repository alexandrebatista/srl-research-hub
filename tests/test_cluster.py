import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_JOB = ROOT / "cluster" / "run_job.sh"

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")


def _executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def scratch(tmp_path):
    """A job's scratch directory holding the three archives that setup_env.sh makes.

    The archives are stand-ins: the environment's python runs this interpreter and its
    conda-unpack leaves a mark; the Java runtime's java prints its own path.
    """
    env = tmp_path / "build" / "env"
    (env / "bin").mkdir(parents=True)
    _executable(env / "bin" / "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    # conda-pack's conda-unpack is a Python script that starts with "#!/usr/bin/env python",
    # which finds no python, or the wrong one, on a node's PATH: here it only runs under python.
    (env / "bin" / "conda-unpack").write_text(
        "import os, sys\nopen(os.path.join(os.path.dirname(sys.argv[0]), '..', 'unpacked'), 'w').close()\n"
    )
    java = tmp_path / "build" / "java"
    (java / "bin").mkdir(parents=True)
    _executable(java / "bin" / "java", '#!/bin/sh\necho "$0"\n')
    code = tmp_path / "build" / "code"
    shutil.copytree(ROOT / "src", code / "src")
    (code / "cluster").mkdir()
    (code / "cluster" / "hello.py").write_text("import sys\nopen('hello.txt', 'w').write(' '.join(sys.argv[1:]))\n")

    job = tmp_path / "scratch"
    job.mkdir()
    for name, directory in (("srltransfer-env.tar.gz", env), ("srltransfer-java.tar.gz", java),
                            ("srltransfer-code.tar.gz", code)):
        with tarfile.open(job / name, "w:gz") as archive:
            for item in directory.iterdir():
                archive.add(item, arcname=item.name)
    return job


def _run(scratch: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "JAVA_TOOL_OPTIONS")}
    environment.update(env)
    return subprocess.run(["bash", str(RUN_JOB), *args], cwd=scratch, env=environment,
                          capture_output=True, text=True)


def test_runs_python_with_the_hub_importable(scratch):
    done = _run(scratch, "-c", "import srltransfer; open('where.txt', 'w').write(srltransfer.__file__)")

    assert done.returncode == 0, done.stderr
    assert "srltransfer-code" in (scratch / "where.txt").read_text()


def test_relocates_the_environment_before_running(scratch):
    done = _run(scratch, "-c", "import os; open('mark.txt', 'w').write("
                               "str(os.path.exists(os.path.join(os.environ['SRLTRANSFER_ENV'], 'unpacked'))))")

    assert done.returncode == 0, done.stderr
    assert (scratch / "mark.txt").read_text() == "True"


def test_puts_the_packed_java_first_on_the_path(scratch):
    done = _run(scratch, "-c", "import os, shutil; open('java.txt', 'w').write("
                               "shutil.which('java') + ' ' + os.environ['JAVA_HOME'])")

    assert done.returncode == 0, done.stderr
    java, home = (scratch / "java.txt").read_text().split()
    assert java == os.path.join(home, "bin", "java")
    assert home.endswith("srltransfer-java")


def test_runs_a_script_of_the_hub_by_its_path_in_the_hub(scratch):
    done = _run(scratch, "cluster/hello.py", "imdb", "uwcse")

    assert done.returncode == 0, done.stderr
    assert (scratch / "hello.txt").read_text() == "imdb uwcse"


def test_removes_what_it_unpacked_and_keeps_what_the_job_wrote(scratch):
    done = _run(scratch, "-c", "open('result.json', 'w').write('{}')")

    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in scratch.iterdir()) == [
        "result.json", "srltransfer-code.tar.gz", "srltransfer-env.tar.gz", "srltransfer-java.tar.gz",
    ]


def test_keeps_temporary_files_in_the_scratch_directory_and_removes_them(scratch):
    # The library's engines make temporary directories when given no work_dir.
    done = _run(scratch, "-c", "import tempfile; d = tempfile.mkdtemp(); open(d + '/model', 'w').close();"
                               "open('tmp.txt', 'w').write(d)", TMPDIR="/tmp")

    assert done.returncode == 0, done.stderr
    temporary = Path((scratch / "tmp.txt").read_text())
    assert temporary.resolve().is_relative_to(scratch.resolve())
    assert not temporary.exists()
    assert not any(p.is_dir() for p in scratch.iterdir())


def test_passes_on_the_job_exit_status_and_still_cleans_up(scratch):
    done = _run(scratch, "-c", "raise SystemExit(3)")

    assert done.returncode == 3
    assert not any(p.is_dir() for p in scratch.iterdir())


def test_gives_java_three_quarters_of_the_job_memory(scratch):
    done = _run(scratch, "-c", "import os; open('opts.txt', 'w').write(os.environ['JAVA_TOOL_OPTIONS'])",
                SRLTRANSFER_MEMORY_MB="2048")

    assert done.returncode == 0, done.stderr
    assert (scratch / "opts.txt").read_text() == "-Xmx1536m"


def test_tells_the_job_which_commit_its_code_is(scratch):
    # git archive writes the commit in the archive's header, as setup_env.sh makes it.
    with tarfile.open(scratch / "srltransfer-code.tar.gz") as archive:
        archive.extractall(scratch.parent / "code")
    with tarfile.open(scratch / "srltransfer-code.tar.gz", "w:gz", format=tarfile.PAX_FORMAT,
                      pax_headers={"comment": "abc123"}) as archive:
        for item in (scratch.parent / "code").iterdir():
            archive.add(item, arcname=item.name)

    done = _run(scratch, "-c", "import os; open('commit.txt', 'w').write(os.environ['SRLTRANSFER_COMMIT'])")

    assert done.returncode == 0, done.stderr
    assert (scratch / "commit.txt").read_text() == "abc123"


def test_leaves_java_options_alone_without_a_memory_size(scratch):
    done = _run(scratch, "-c", "import os; open('opts.txt', 'w').write(os.environ.get('JAVA_TOOL_OPTIONS', 'unset'))")

    assert done.returncode == 0, done.stderr
    assert (scratch / "opts.txt").read_text() == "unset"


def test_rejects_a_memory_size_that_is_not_a_number(scratch):
    done = _run(scratch, "-c", "pass", SRLTRANSFER_MEMORY_MB="2GB")

    assert done.returncode != 0
    assert "SRLTRANSFER_MEMORY_MB" in done.stderr


@pytest.mark.parametrize("archive", ["srltransfer-env.tar.gz", "srltransfer-java.tar.gz", "srltransfer-code.tar.gz"])
def test_says_which_archive_is_missing(scratch, archive):
    (scratch / archive).unlink()

    done = _run(scratch, "-c", "pass")

    assert done.returncode != 0
    assert archive in done.stderr


@needs_java
def test_check_node_trains_and_writes_its_report(tmp_path):
    # As under run_job.sh, where the heap cap makes java say "Picked up JAVA_TOOL_OPTIONS".
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), JAVA_TOOL_OPTIONS="-Xmx512m")
    done = subprocess.run([sys.executable, str(ROOT / "cluster" / "check_node.py")], cwd=tmp_path,
                          env=environment, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    [report] = tmp_path.glob("check-*.json")
    result = json.loads(report.read_text())
    assert 0 <= result["auc_pr"] <= 1
    assert result["python"].startswith("3.")
    assert result["java"].startswith(("openjdk version", "java version"))
    assert sorted(p.name for p in tmp_path.iterdir()) == [report.name]


@pytest.mark.parametrize("arguments", [["--nocheck"], ["--no-check", "one", "two"]])
def test_setup_rejects_what_it_does_not_understand(tmp_path, arguments):
    # Taken as the directory, a mistyped option would start a download into it.
    done = subprocess.run(["bash", str(ROOT / "cluster" / "setup_env.sh"), *arguments], cwd=tmp_path,
                          env=dict(os.environ, HOME=str(tmp_path), PATH="/usr/bin:/bin"),
                          capture_output=True, text=True, timeout=20)

    assert done.returncode == 2
    assert "usage" in done.stderr
    assert not list(tmp_path.iterdir())
