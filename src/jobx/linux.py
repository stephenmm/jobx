"""Runs a job on this Linux machine. Slurm starts it here, in this folder, and enforces the limits."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

from jobx.common import INSIDE, Trouble, amount
from jobx.machines import Machine


def start(m: Machine, command: list[str] | str, *, name: str, mem: int, cpus: int, limit: str, gpu: bool) -> int:
    """A text is run as a shell line."""
    if isinstance(command, str):
        command = ["bash", "-c", command]
    if not shutil.which(command[0]):
        raise Trouble(f"can't find the program {command[0]}")
    if INSIDE in os.environ or "SLURM_JOB_ID" in os.environ:  # already inside a job: its limits hold, and a second turn might never come
        return subprocess.run(command).returncode
    about = f"[{m.name}] job $SLURM_JOB_ID runs with {amount(mem)} and {cpus} threads" + (" and a graphics card" if gpu else "")
    sys.stdout.flush()
    srun = ["srun", "--ntasks=1", f"--job-name={name}", f"--mem={mem}M", f"--cpus-per-task={cpus}", f"--time={limit}", *(["--gres=gpu:1"] if gpu else []),
            "sh", "-c", f'echo "{about}" >&2; export {INSIDE}=$SLURM_JOB_ID; exec "$@"', "jobx", *command]
    try:
        os.execvp("srun", srun)
    except OSError as e:
        raise Trouble(f"can't start srun: {e.strerror}") from None
