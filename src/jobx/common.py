"""Small things that every part of jobx uses."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import IO

HOME = Path(os.environ.get("JOBX_HOME") or Path.home() / ".jobx")
HIDDEN = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
INSIDE = "JOBX_JOB"  # set for programs that already run inside a job
RESULTS = "jobx-results"
MAX_SEND = 500 * 2**20


class Trouble(Exception):
    """Something to tell the user in one line."""


def note(text: str, who: str = "jobx") -> None:
    print(f"[{who}] {text}", file=sys.stderr, flush=True)


def make_home() -> None:
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)


def megabytes(text: str) -> int:
    got = re.fullmatch(r"(\d+(?:\.\d+)?)([MGT])I?B?", text.strip().upper())
    if not got or float(got[1]) <= 0:
        raise Trouble(f"I don't understand the memory size {text}; use for example 500M or 8G")
    return max(1, round(float(got[1]) * {"M": 1, "G": 1024, "T": 2**20}[got[2]]))


def amount(mb: int) -> str:
    return f"{mb / 1024:g} GB" if mb % 512 == 0 else f"{mb} MB"


def size(n: float) -> str:
    return f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{n / 1024:.0f} KB"


def job_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.-")[:40] or "job"


def create(path: Path) -> IO[bytes]:
    """Open a new file, and never one that a link leads to: Windows follows a link to a place where nothing is yet."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    return path.open("xb")
