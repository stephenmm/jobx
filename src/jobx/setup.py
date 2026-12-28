"""jobx setup: find Slurm on this machine, or add another machine."""

from __future__ import annotations

import argparse
import re
import shutil
import socket
import subprocess
import sys

from jobx import remote
from jobx.common import HIDDEN, Trouble, amount, note
from jobx.machines import CONFIG, Machine, check, configured, save

INSTALL = "https://github.com/stephenmm/jobx#2-install-slurm"


def distributions() -> list[str]:
    """The WSL distributions on this Windows machine that have Slurm."""
    try:
        got = subprocess.run(["wsl.exe", "-l", "-q"], stdin=subprocess.DEVNULL, capture_output=True, creationflags=HIDDEN)
    except OSError:
        return []
    names = [n.strip() for n in got.stdout.decode("utf-16le", errors="replace").splitlines()] if not got.returncode else []
    return [n for n in names if re.fullmatch(r"[\w.-]+", n) and not n.startswith("docker-desktop")
            and not subprocess.run(["wsl.exe", "-d", n, "--cd", "/", "-e", "sh", "-c", "command -v sinfo"], stdin=subprocess.DEVNULL, capture_output=True, creationflags=HIDDEN).returncode]


def host(ssh: str) -> str:
    """The host among the words for ssh, such as "-p 2222 me@server"."""
    words = iter(ssh.split())
    for w in words:
        if not w.startswith("-"):
            return w
        if len(w) == 2 and w[1] in "BbcDEeFIiJLlmOoPpQRSWw":
            next(words, "")  # its value
    raise Trouble(f"there is no host in --ssh {ssh}")


def plain(text: str) -> str:
    """A machine name made from a host name."""
    host = text.split("@")[-1].lower()
    got = re.sub(r"[^a-z0-9_-]+", "-", host if re.fullmatch(r"[\d.:]+", host) else host.split(".")[0]).strip("-_")
    return (got if re.match("[a-z]", got) else f"m-{got}")[:20]


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="jobx setup", description=f"Find Slurm on this machine and add it, or add another machine with --ssh. Settings are in {CONFIG}.")
    p.add_argument("--ssh", default="", metavar="HOST", help="add the machine you reach with: ssh HOST (without a password)")
    p.add_argument("--wsl", default="", metavar="DISTRO", help="the machine runs Windows, and Slurm runs in this WSL distribution there")
    p.add_argument("--name", default="", help="what to call it (default: its host name)")
    p.add_argument("--remove", default="", metavar="NAME", help="forget a machine")
    a = p.parse_args(argv)
    every = configured()
    if a.remove:
        if a.remove not in [m.name for m in every]:
            raise Trouble(f"there is no machine {a.remove}")
        save([m for m in every if m.name != a.remove])
        note(f"{a.remove} is removed")
        return 0
    if not a.ssh:
        if sys.platform == "win32" and not a.wsl:
            note("looking for Slurm in your WSL distributions")
            found = distributions()
            if len(found) > 1:
                raise Trouble(f"several WSL distributions have Slurm ({', '.join(found)}); choose one with --wsl")
            a.wsl = found[0] if found else ""
        if not a.wsl if sys.platform == "win32" else not shutil.which("sinfo"):
            raise Trouble(f"there is no Slurm on this machine{' (in WSL)' if sys.platform == 'win32' else ''}. To install it, see {INSTALL}   "
                          "To use only other machines, add them: jobx setup --ssh HOST")
    name = a.name or plain(host(a.ssh) if a.ssh else socket.gethostname())
    m = check(Machine(name, 1, 1, ssh=a.ssh, wsl=a.wsl))
    if any(x.name == m.name and (x.ssh, x.wsl) != (m.ssh, m.wsl) for x in every):
        raise Trouble(f"there already is another machine called {m.name}; choose a name with --name, or first: jobx setup --remove {m.name}")
    try:
        got = remote.ask_once(m, do="sizes")
    except remote.Lost as e:
        raise Trouble(f"{e}. Check that this works without asking anything: ssh {a.ssh} python3 --version   "
                      "If that machine runs Windows with Slurm in WSL, add --wsl DISTRO" if a.ssh else str(e)) from None
    m.memory, m.threads, m.gpus = (int(str(got[k])) for k in ("memory", "threads", "gpus"))
    others = [x for x in every if x.name != m.name and (x.ssh or m.ssh)]
    save([m, *others] if m.local else [*others, m])
    note(f"{m.name} is ready: it offers {amount(m.memory)}, {m.threads} threads and {m.gpus or 'no'} graphics card{'s' * (m.gpus != 1)}. Settings: {CONFIG}")
    if m.ssh and not got["uv"]:
        note(f"{m.name} has no uv, so scripts that need Python packages will fail there. To install it: https://docs.astral.sh/uv/")
    if re.search(r"down|drain|fail", str(got["up"])):
        note(f"but Slurm says it is {got['up']}; see: scontrol show node")
    note(f'try{", in a small folder, because a job there gets a copy of it" if m.ssh else ""}: jobx --on {m.name} "echo hello"')
    return 0
