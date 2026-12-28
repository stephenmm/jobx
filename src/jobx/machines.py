"""The machines jobx may use (~/.jobx/config.toml), how busy they are, and which one to take."""

from __future__ import annotations

import base64
import json
import re
import shlex
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from jobx.common import HIDDEN, HOME, Trouble, amount, make_home, megabytes

CONFIG = HOME / "config.toml"
NAME = r"[a-z][a-z0-9_-]{0,19}"
HEAD = """# The machines jobx may use. "jobx setup" writes this file; you can also edit it.
#   memory, threads, gpus   what one or more jobs may use together; not more than Slurm offers there
#   ssh                     how to reach the machine, as you would type it after "ssh"; leave it out for this machine
#   wsl                     the WSL distribution that Slurm runs in, if the machine runs Windows
"""


@dataclass
class Machine:
    name: str
    memory: int  # MB for jobs
    threads: int  # threads for jobs
    gpus: int = 0
    ssh: str = ""
    wsl: str = ""
    # What a look at the machine finds out
    no: list[str] = field(default_factory=list)  # why it can't run this job at all
    wait: list[str] = field(default_factory=list)  # why it can't start this job now
    off: str = ""  # why it can't be used now
    all_threads: int = 1
    per_core: int = 1
    held_memory: int = 0
    held_threads: int = 0
    held_cards: int = 0
    card: tuple[float, float] = (0, 0)  # how busy the freest graphics card is, and how full its memory
    cpu_busy: float = 0  # threads in use
    free: int = 0  # MB really free
    total: int = 1
    waiting: int = 0
    load: float = 0

    @property
    def local(self) -> bool:
        return not self.ssh

    @property
    def windows(self) -> bool:
        """Whether jobs run as Windows programs there. On other machines they always run on Linux."""
        return self.local and sys.platform == "win32"

    def slurm(self, *command: str) -> list[str]:
        """A Slurm command for this very machine; on Windows, Slurm is in WSL."""
        return ["wsl.exe", "-d", self.wsl, "--cd", "/", "-e", *command] if self.windows else list(command)

    def take(self, mem: int, cpus: int, gpu: bool) -> None:
        """Count a job that was given to this machine but that Slurm may not show yet."""
        self.held_memory += mem
        self.held_threads += self.whole(cpus)
        self.held_cards += gpu
        self.free -= mem

    def whole(self, cpus: int) -> int:
        """Slurm hands out whole cores."""
        return -(-cpus // self.per_core) * self.per_core


# ---- the settings file --------------------------------------------------------------------

def check(m: Machine) -> Machine:
    if not re.fullmatch(NAME, m.name):
        raise Trouble(f"{m.name!r} can't be a machine's name: use up to 20 small letters, digits, - and _, starting with a letter")
    if m.memory < 1 or m.threads < 1 or m.gpus < 0:
        raise Trouble(f"{m.name}: memory and threads must be more than nothing")
    if m.wsl and not re.fullmatch(r"[\w.-]+", m.wsl):
        raise Trouble(f"{m.name}: {m.wsl!r} is not the name of a WSL distribution")
    if m.windows and not m.wsl:
        raise Trouble(f"{m.name}: say which WSL distribution Slurm runs in, for example wsl = \"Ubuntu\"")
    return m


def parse(text: str) -> list[Machine]:
    try:
        tables = tomllib.loads(text).get("machines", {})
        found = []
        for name, t in tables.items():
            if extra := set(t) - {"memory", "threads", "gpus", "ssh", "wsl"}:
                raise Trouble(f"{CONFIG}: {name} has an unknown setting: {', '.join(sorted(extra))}")
            found.append(check(Machine(name, megabytes(str(t["memory"])), int(t["threads"]), int(t.get("gpus", 0)), str(t.get("ssh", "")), str(t.get("wsl", "")))))
    except tomllib.TOMLDecodeError as e:
        raise Trouble(f"{CONFIG} is not valid TOML: {e}") from None
    except KeyError as e:
        raise Trouble(f"{CONFIG}: {name} needs {e.args[0]}") from None
    except (AttributeError, TypeError, ValueError) as e:
        raise Trouble(f"{CONFIG} is not what I expected: {e}") from None
    if sum(m.local for m in found) > 1:
        raise Trouble(f"{CONFIG}: only one machine can be this one; the others need ssh")
    return found


def configured() -> list[Machine]:
    """The machines in the settings file, perhaps none."""
    return parse(CONFIG.read_text(encoding="utf-8")) if CONFIG.is_file() else []


def machines() -> list[Machine]:
    found = configured()
    if not found:
        raise Trouble("jobx doesn't know any machines yet; run: jobx setup")
    return found


def machine(name: str) -> Machine:
    every = machines()
    for m in every:
        if m.name == name.lower():
            return m
    raise Trouble(f"there is no machine {name}; there is {', '.join(m.name for m in every)}")


def save(every: list[Machine]) -> None:
    text = HEAD
    for m in every:
        check(m)
        text += f"\n[machines.{m.name}]\nmemory = \"{m.memory}M\"\nthreads = {m.threads}\ngpus = {m.gpus}\n"
        # json's strings are valid TOML strings
        text += "".join(f"{key} = {json.dumps(value)}\n" for key, value in (("ssh", m.ssh), ("wsl", m.wsl)) if value)
    make_home()
    CONFIG.write_text(text, encoding="utf-8")


# ---- how busy the machines are ------------------------------------------------------------

def cards(text: str) -> int:
    """How many graphics cards are in a list such as gres/gpu:1, gres:gpu:a100:2 or cpu=4,gres/gpu:a100=2."""
    return sum(int(n or 1) for n in re.findall(r"\bgpu(?::[A-Za-z_][^:=,\s]*)?(?:[:=](\d+))?(?=[,\s(]|$)", text))


def take_queue(m: Machine, queue: str) -> None:
    """Add up Slurm's running and waiting jobs. A line is STATE|cpu=4,mem=8G,node=1|gres/gpu:1|N/A|

    That is what the job got, what it asked for per node, and what it asked for in all. Only a Slurm that is told
    to keep accounts of cards puts them in the first."""
    for line in queue.splitlines():
        state, _, rest = line.partition("|")
        if state.strip() in ("RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"):
            gave, *asked = rest.split("|")
            has = dict(x.split("=", 1) for x in gave.strip().split(",") if "=" in x)
            if got := re.fullmatch(r"([\d.]+)([KMGT]?)", has.get("mem", "")):
                m.held_memory += round(float(got[1]) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 2**20}[got[2]])
            m.held_threads += int(has.get("cpu", 0))
            m.held_cards += max(int(has.get("gres/gpu", 0)), *(cards(x) for x in (gave, *asked)))
        elif state.strip() == "PENDING":
            m.waiting += 1


def take_gpu(m: Machine, text: str) -> None:
    cards = []
    for line in text.splitlines():
        try:
            busy, used, total = (float(x) for x in line.split(","))
            cards.append((busy / 100, used / total))
        except (ValueError, ZeroDivisionError):
            pass
    m.card = min(cards, default=(0, 0))


def windows_figures(m: Machine) -> subprocess.Popen[bytes]:
    """Asks another machine's Windows how busy it really is; its WSL doesn't know."""
    script = ("$ProgressPreference='SilentlyContinue';$o=Get-CimInstance Win32_OperatingSystem;"
              "$p=[int](Get-CimInstance Win32_Processor|Measure-Object LoadPercentage -Average).Average;"
              "\"$($o.FreePhysicalMemory) $($o.TotalVisibleMemorySize) $p $([Environment]::ProcessorCount)\"")
    code = base64.b64encode(script.encode("utf-16le")).decode()
    return subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", *shlex.split(m.ssh), f"powershell -NoProfile -OutputFormat Text -EncodedCommand {code}"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=HIDDEN)


def look_at(m: Machine) -> None:
    from jobx import remote
    asked = windows_figures(m) if m.wsl and not m.local else None
    try:
        got = remote.ask_once(m, do="load")
        m.free, m.total, m.all_threads, m.per_core = (int(str(got[k])) for k in ("free", "total", "threads", "per_core"))
        m.cpu_busy = m.all_threads * float(str(got["busy"]))
        if sys.platform == "win32" and m.local:
            from jobx import windows
            m.free, m.total, busy, m.all_threads = windows.figures()
            m.cpu_busy = m.all_threads * busy
        elif asked:
            free, total, percent, threads = (int(x) for x in asked.communicate(timeout=20)[0].decode(errors="replace").split())
            m.free, m.total, m.all_threads, m.cpu_busy = free // 1024, total // 1024, threads, threads * percent / 100
    except (Trouble, subprocess.TimeoutExpired, ValueError, KeyError) as e:
        if asked:
            asked.kill()
        m.off = str(e) if isinstance(e, Trouble) else "it does not say how busy it is"
        return
    if state := re.search(r"down|drain|fail|unk", str(got["up"])):
        m.off = f"Slurm there says the machine is {state.string.strip()}"
    take_queue(m, str(got["queue"]))
    take_gpu(m, str(got["gpu"]))


def look(some: list[Machine]) -> None:
    with ThreadPoolExecutor() as pool:
        list(pool.map(look_at, some))


# ---- the choice ---------------------------------------------------------------------------

def on_paper(m: Machine, mem: int, cpus: int, gpu: bool) -> list[str]:
    """Why Slurm can't start such a job now. Slurm itself lets the job wait for this."""
    if m.off:
        return [m.off]
    why = []
    if m.held_memory + mem > m.memory:
        why.append(f"other jobs hold {m.held_memory / 1024:.0f} of its {amount(m.memory)}")
    if m.held_threads + m.whole(cpus) > m.threads:
        why.append(f"other jobs hold {m.held_threads} of its {m.threads} threads")
    if gpu and m.held_cards >= m.gpus:
        why.append("other jobs have its graphics cards" if m.gpus > 1 else "another job has its graphics card")
    return why


def reserve(m: Machine) -> int:
    """MB to keep free for everything else."""
    return min(1024, m.total // 16)


def never(m: Machine, mem: int) -> str:
    """Why this much memory can't be free there, ever; or nothing."""
    return f"it has {m.total / 1024:.1f} GB in all, and needs some of that itself; ask for less, or use --now" if mem + reserve(m) > m.total else ""


def in_reality(m: Machine, mem: int, gpu: bool) -> list[str]:
    """What stands in the way that Slurm knows nothing about, such as a browser that fills the memory."""
    if m.off:
        return []
    why = []
    if gpu and (m.card[0] > 0.5 or m.card[1] > 0.6):
        why.append(f"its graphics card is in use ({m.card[0]:.0%} busy, {m.card[1]:.0%} of its memory taken)")
    if m.free < mem + reserve(m):
        why.append(f"only {m.free / 1024:.1f} GB of memory is really free")
    return why


def choose(some: list[Machine], mem: int, cpus: int, gpu: bool) -> tuple[Machine | None, str]:
    able = [m for m in some if not m.no]
    for m in able:
        m.wait = on_paper(m, mem, cpus, gpu) + in_reality(m, mem, gpu)
        m.load = max((max(m.cpu_busy, m.held_threads) + cpus) / m.all_threads, 1 - (m.free - mem) / m.total, *(m.card if gpu else ()))
    if len(able) < 2:
        return (able[0], "the only machine that can run it") if able else (None, "")
    ready = sorted((m for m in able if not m.wait), key=lambda m: m.load)
    if len(ready) == 1:
        return ready[0], "it can start now"
    if ready:
        best = ready[0]
        # When it is close, keep the machine that somebody is sitting at responsive.
        if best.local and ready[1].load <= best.load + 0.1:
            return ready[1], "about as free as this machine, which stays responsive"
        return best, "the least loaded"
    return min(able, key=lambda m: (bool(m.off), m.waiting, m.load)), "all are full; this one has the least waiting"
