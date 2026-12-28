"""Whole jobs on the real machines in your settings (jobx setup). They are small, but they do run there.

Only with JOBX_TEST_REAL=1. Everything is tested on each machine, and the queue on all of them together.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from jobx import machines

REAL = os.environ.get("JOBX_TEST_REAL") == "1"
MACHINES = [m.name for m in machines.configured()] if REAL else []
pytestmark = pytest.mark.skipif(not REAL, reason="needs JOBX_TEST_REAL=1 and machines in the settings")


class Place:
    def __init__(self, base: Path) -> None:
        self.work, self.home = base / "my work", base / "home"
        self.work.mkdir()
        self.home.mkdir()
        shutil.copy(machines.CONFIG, self.home / "config.toml")

    def run(self, *args: str, timeout: int = 120, text: str | None = None) -> tuple[int, str, str]:
        got = subprocess.run([sys.executable, "-I", "-B", "-m", "jobx", *args], cwd=self.work, env={**os.environ, "JOBX_HOME": str(self.home)},
                             input=text, stdin=subprocess.DEVNULL if text is None else None, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        return got.returncode, got.stdout, got.stderr

    def script(self, name: str, text: str) -> str:
        (self.work / name).write_text(text)
        return name


@pytest.fixture
def place(tmp_path: Path) -> Place:
    return Place(tmp_path)


@pytest.mark.parametrize("on", MACHINES)
def test_output_results_and_arguments(place: Place, on: str) -> None:
    place.script("make.py", "import sys, helper\nprint(helper.say, *sys.argv[1:])\nopen('out.txt', 'w').write('made')\n")
    place.script("helper.py", "say = 'hello'\n")
    code, out, err = place.run("--on", on, "--mem", "500M", "make.py", "a b", "$HOME")
    assert code == 0, err
    assert out.splitlines()[0] == "hello a b $HOME"  # in a container, Slurm may add complaints of its own
    assert (place.work / "out.txt").read_text() == "made"


@pytest.mark.parametrize("on", MACHINES)
def test_exit_code(place: Place, on: str) -> None:
    code, _, err = place.run("--on", on, "--mem", "500M", place.script("f.py", "raise SystemExit(7)\n"))
    assert code == 7, err


@pytest.mark.parametrize("on", MACHINES)
def test_too_much_memory_is_stopped(place: Place, on: str) -> None:
    script = place.script("big.py", "x = []\nfor i in range(60):\n    x.append(bytearray(b'x' * 20_000_000))\nprint('got all of it')\n")
    code, out, err = place.run("--on", on, "--mem", "300M", script)
    assert code != 0 and "got all of it" not in out, err
    assert re.search("memory|oom", err, re.I), err


@pytest.mark.parametrize("on", MACHINES)
def test_slurm_refuses_what_it_can_not_give(place: Place, on: str) -> None:
    code, _, err = place.run("--on", on, "--mem", "900G", place.script("s.py", "print(1)\n"))
    assert code != 0 and err.strip(), err


@pytest.mark.parametrize("on", MACHINES)
def test_queue_then_cancel(place: Place, on: str) -> None:
    script = place.script("slow.py", "import time\nprint('begun', flush=True)\ntime.sleep(300)\n")
    code, out, err = place.run("--queue", "--on", on, "--mem", "500M", script)
    assert (code, out.strip()) == (0, "1"), err
    end = time.time() + 60
    while "begun" not in (log := place.run("log", "1")[1]):
        assert time.time() < end and "failed" not in place.run("list")[1], log
        time.sleep(1)
    assert "running" in place.run("list")[1]
    assert place.run("cancel", "1")[0] == 0
    code, out, _ = place.run("wait", "1", timeout=60)
    assert code != 0 and "cancelled" in out


def test_several_queued_jobs(place: Place) -> None:
    script = place.script("n.py", "import sys\nopen(f'{sys.argv[1]}.txt', 'w').write('x')\nprint('number', sys.argv[1])\nsys.exit(sys.argv[1] == '3')\n")
    with ThreadPoolExecutor() as pool:  # at the same moment, so that the numbers must not collide
        codes = list(pool.map(lambda n: place.run("--queue", "--mem", "500M", script, str(n))[0], range(1, 5)))
    assert codes == [0, 0, 0, 0]
    code, out, _ = place.run("wait", "1", "2", "3", "4", timeout=180)
    assert code == 1 and all(f"number {n}" in out for n in range(1, 5)), out
    assert len(list(place.work.glob("?.txt"))) >= 3


def test_slurm_and_lsf_names(place: Place) -> None:
    script = place.script("job.sh" if sys.platform != "win32" else "job.py", "#!/bin/bash\n#SBATCH --mem=500M\necho from the script\n" if sys.platform != "win32" else "#SBATCH --mem=500M\nprint('from the script')\n")
    code, out, err = place.run("sbatch", "--wait", script)
    assert code == 0 and "Submitted batch job 1" in out and "from the script" in out, err
    assert "COMPLETED" in place.run("sacct")[1]
    for verb in ("sinfo", "bhosts", "machines"):
        code, out, err = place.run(verb)
        assert code == 0 and all(m in out for m in MACHINES), err


def test_where_runs_nothing(place: Place) -> None:
    code, out, err = place.run("--where", "--mem", "500M", place.script("s.py", "open('ran', 'w')\n"))
    assert code == 0 and "->" in err and not (place.work / "ran").exists()


def test_a_queued_job_gets_no_secrets(place: Place, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_API_KEY", "secret")
    monkeypatch.setenv("JOBX_JOB", "1")  # as if queued from inside a job: the new job must still get limits of its own
    script = place.script("env.py", "import os\nprint('key', os.environ.get('MY_API_KEY'))\nopen('jobx-made.txt', 'w').write('x')\nopen('output.log', 'w').write('mine')\n")
    assert place.run("--queue", "--mem", "500M", script)[0] == 0
    code, out, _ = place.run("wait", "1")
    assert code == 0 and "key None" in out and re.search(r"job \d+ (runs with|submitted)", out), out
    assert (place.work / "output.log").read_text() == "mine"


def test_a_script_can_not_overwrite_files_with_its_output(place: Place) -> None:
    script = place.script("d.py", "#SBATCH --mem=500M --output=notes.txt\nprint('printed')\n")
    place.script("notes.txt", "mine")
    assert place.run("--queue", script)[0] == 0
    code, out, _ = place.run("wait", "1")
    assert code == 0 and "exists already" in out and (place.work / "notes.txt").read_text() == "mine"
    assert place.run("sbatch", "--wait", "-o", "asked-%j.txt", script)[0] == 0
    assert "printed" in (place.work / "asked-2.txt").read_text()


@pytest.mark.parametrize("on", [m.name for m in machines.configured() if m.gpus] if REAL else [])
def test_a_card_in_use_is_seen(place: Place, on: str) -> None:
    script = place.script("g.py", "import time\ntime.sleep(25)\n")
    assert place.run("--queue", "--now", "--gpu", "--mem", "300M", "--on", on, script)[0] == 0
    held = 0
    for _ in range(20):
        m = next(m for m in machines.configured() if m.name == on)
        machines.look([m])
        if held := m.held_cards:
            break
        time.sleep(1)
    place.run("cancel", "1")
    assert held, place.run("log", "1")
