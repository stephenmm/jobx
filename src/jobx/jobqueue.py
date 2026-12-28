"""The queue behind jobx --queue. Jobs wait here until one of the machines has room.

One background process, the dispatcher, hands out the waiting jobs and ends when nothing is waiting.
Every jobx queue command starts it again if it is missing, for example after this machine was restarted.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO

from jobx.common import HIDDEN, HOME, Trouble, amount, create, make_home, note
from jobx.machines import choose, configured, in_reality, look, never, on_paper

if sys.platform == "win32":
    import ctypes
    import msvcrt
else:
    import fcntl

VERBS = ("list", "log", "wait", "cancel", "_dispatch", "_work")
KEEP = 200  # finished jobs to remember
FROM_SHELL = ("PATH", "VIRTUAL_ENV", "PYTHONPATH")  # what a queued job gets from the shell it was queued in
# What programs need to work at all. Nothing else is passed on: it may hold secrets of another session, or say that we are inside a job.
BASIC = {"HOME", "USER", "LOGNAME", "SHELL", "LANG", "TZ", "TMPDIR", "SSH_AUTH_SOCK", "JOBX_HOME", "SLURM_CONF",
         "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "USERNAME", "USERDOMAIN", "HOMEDRIVE", "HOMEPATH", "COMPUTERNAME", "OS",
         "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "ALLUSERSPROFILE", "PUBLIC", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES",
         "COMMONPROGRAMFILES(X86)", "COMMONPROGRAMW6432", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "PSMODULEPATH"}
PAUSE = 5.0  # seconds between looks


@dataclass
class Job:
    id: int
    name: str
    folder: str
    argv: list[str]
    mem: int
    cpus: int
    gpu: bool
    able: list[str]
    state: str = "waiting"  # waiting, running, done, failed, cancelled, lost
    machine: str = ""
    pid: int = 0
    code: int | None = None
    why: str = ""
    queued: float = 0
    started: float = 0
    ended: float = 0
    env: dict[str, str] = field(default_factory=dict)
    output: str = ""
    overwrite: bool = False  # the user, not the script, named that output file
    now: bool = False  # don't wait for memory that other programs hold

    @property
    def log(self) -> Path:
        return HOME / f"{self.id}.log"

    def save(self) -> None:
        path = HOME / f"{self.id}.json"
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps(asdict(self)), encoding="utf-8")
        for _ in range(50):
            try:
                os.replace(part, path)
                return
            except PermissionError:  # somebody is reading it
                time.sleep(0.02)
        os.replace(part, path)

    def text(self) -> str:
        try:
            return self.log.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def slurm(self) -> str:
        """The job's number in Slurm, once it has one."""
        got = re.search(rf"^(?:\[{re.escape(self.machine)}\]|srun:) job (\d+) ", self.text(), re.M) if self.machine else None
        return got[1] if got else ""

    @property
    def cancelled(self) -> bool:
        return (HOME / f"{self.id}.cancel").exists()


def load(number: int) -> Job | None:
    for _ in range(50):
        try:
            return Job(**json.loads((HOME / f"{number}.json").read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        except (PermissionError, ValueError):
            time.sleep(0.02)
    return None


def jobs() -> list[Job]:
    numbers = sorted(int(p.stem) for p in HOME.glob("*.json") if p.stem.isdigit())
    return [j for j in map(load, numbers) if j]


def lock(f: IO[bytes]) -> bool:
    """Take the dispatcher's lock, if nobody has it. It is freed when f is closed."""
    try:
        if sys.platform == "win32":
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def unlock(f: IO[bytes]) -> None:
    if sys.platform == "win32":
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(f, fcntl.LOCK_UN)


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        k32.CloseHandle(ctypes.c_void_p(handle))
        return code.value == 259
    try:
        os.waitpid(pid, os.WNOHANG)  # a worker that ended stays in the list until its parent, the dispatcher, asks
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def clean(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k.upper() in BASIC or k.upper() == "PATH" or k.startswith(("LC_", "XDG_"))}


def ourselves(*args: str) -> list[str]:
    """jobx itself. -I: Python must not pick up modules from the job's folder."""
    return [sys.executable, "-I", "-B", "-m", "jobx", *args]


def launch(*args: str, folder: str | None = None, env: dict[str, str] | None = None) -> int:
    """Start a hidden copy of ourselves that outlives the terminal or AI session it was asked from."""
    command, where, dispatcher = ourselves(*args), folder or str(HOME), env is None
    env = env or clean(dict(os.environ))
    if sys.platform != "win32":
        return subprocess.Popen(command, cwd=where, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    for extra in (subprocess.CREATE_BREAKAWAY_FROM_JOB, 0):
        try:
            return subprocess.Popen(command, cwd=where, env=env, creationflags=flags | extra, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid
        except PermissionError:  # the session does not let programs leave it: ask Windows itself to start the dispatcher
            if dispatcher and extra:
                line, at = subprocess.list2cmdline(command).replace("'", "''"), str(HOME).replace("'", "''")
                script = (f"$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{{ShowWindow=[uint16]0}};"
                          f"(Invoke-CimMethod Win32_Process Create -Arguments @{{CommandLine='{line}';CurrentDirectory='{at}';ProcessStartupInformation=$s}}).ProcessId")
                got = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", base64.b64encode(script.encode("utf-16le")).decode()],
                                     capture_output=True, text=True, creationflags=HIDDEN)
                if got.stdout.strip().isdigit():
                    return int(got.stdout)
    raise OSError("Windows would not start the background process")


def busy() -> bool:
    """Whether a dispatcher holds the lock."""
    with open(HOME / "dispatcher.lock", "a+b") as f:
        if not lock(f):
            return True
        unlock(f)
        return False


def wake() -> None:
    if any(j.state in ("waiting", "running") for j in jobs()) and not busy():
        launch("_dispatch")


def add(job: Job, say: str = "", numbers: list[int] | None = None) -> int:
    make_home()
    job.queued = time.time()
    job.env = {k: os.environ[k] for k in FROM_SHELL if k in os.environ}
    while True:
        job.id = max([int(p.name.split(".")[0]) for p in HOME.iterdir() if p.name.split(".")[0].isdigit()], default=0) + 1
        try:
            job.log.open("x").close()  # claims the number
            break
        except FileExistsError:
            continue
    job.save()
    wake()
    if numbers is not None:
        numbers.append(job.id)
    if say:
        print(say.format(job.id), flush=True)
        return 0
    print(job.id)
    note(f"{job.name} is job {job.id} in the queue (for {' or '.join(job.able)}). See: jobx list, jobx log {job.id}, jobx wait {job.id}")
    return 0


# ---- the background side ------------------------------------------------------------------

def work(number: int) -> int:
    """Runs one job on the machine the dispatcher chose, and writes down how it ended."""
    job = load(number)
    assert job
    with open(job.log, "ab") as log:
        child = subprocess.Popen(ourselves("--on", job.machine, *job.argv),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=HIDDEN,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8", "JOBX_WHY": job.why if job.why and len(job.able) > 1 else "it has room"})
        stopped, again = False, 0.0
        while child.poll() is None:
            if job.cancelled and not stopped and time.time() > again and (known := job.slurm()):
                trouble = stop(job.machine, known)
                stopped, again = not trouble, time.time() + 10
                if trouble:
                    log.write(f"[jobx] could not cancel it yet, will try again: {trouble}\n".encode())
                    log.flush()
            time.sleep(0.5)
    job.code, job.ended = child.returncode, time.time()
    # 255: the connection was lost, so the job may still run there
    job.state = "done" if not job.code else "cancelled" if stopped else "lost" if job.cancelled and job.code == 255 else "failed"
    if job.output:
        where = Path(job.folder, re.sub(r"%[jJ]", str(job.id), job.output).replace("%x", re.sub(r"[^\w.-]", "_", job.name)))
        try:
            where.parent.mkdir(parents=True, exist_ok=True)
            with where.open("wb") if job.overwrite else create(where) as copy:
                copy.write(job.log.read_bytes())
        except FileExistsError:
            with open(job.log, "a", encoding="utf-8") as f:
                f.write(f"[jobx] {where} exists already, so I left it alone; see this output with: jobx log {job.id}\n")
        except OSError as e:
            with open(job.log, "a", encoding="utf-8") as f:
                f.write(f"[jobx] could not write {where}: {e}\n")
    job.save()
    return 0


def stop(name: str, number: str) -> str:
    """Tell Slurm to stop a job. Returns what went wrong, or nothing."""
    from jobx import remote
    try:
        for m in configured():
            if m.name == name:
                remote.ask_once(m, do="cancel", job=int(number))
                return ""
    except Trouble as e:
        return str(e)
    return f"{name} is no longer in the settings"


def tidy(all_jobs: list[Job]) -> None:
    for j in [j for j in all_jobs if j.state not in ("waiting", "running")][:-KEEP]:
        for p in HOME.glob(f"{j.id}.*"):
            p.unlink(missing_ok=True)


def hand_out() -> bool:
    """Start every waiting job that fits, oldest first. Returns whether any job is left to look after."""
    every = jobs()
    for j in every:
        if j.state == "waiting" and j.cancelled:
            j.state, j.ended = "cancelled", time.time()
            j.save()
        elif j.state == "running" and not alive(j.pid):
            fresh = load(j.id)  # it may have ended a moment ago
            if fresh and fresh.state == "running":
                fresh.state, fresh.ended = "lost", time.time()
                fresh.save()
    tidy(every)
    waiting = [j for j in every if j.state == "waiting"]
    running = [j for j in every if j.state == "running"]
    if waiting:
        machines = [m for m in configured() if any(m.name in j.able for j in waiting)]
        starting = [j for j in running if not j.slurm()]  # before the look: Slurm may not count these yet
        look(machines)
        for m in machines:
            for j in starting:
                if j.machine == m.name:
                    m.take(j.mem, j.cpus, j.gpu)
        for j in waiting:
            able = [m for m in machines if m.name in j.able]
            if able and not j.now and all(not m.off and never(m, j.mem) for m in able):
                j.state, j.code, j.ended, j.why = "failed", 255, time.time(), never(able[0], j.mem)
                j.log.write_text(f"[jobx] {able[0].name} can't run this: {j.why}\n", encoding="utf-8")
                j.save()
                continue
            for m in able:
                m.wait = on_paper(m, j.mem, j.cpus, j.gpu) + ([] if j.now else in_reality(m, j.mem, j.gpu))
            if ready := [m for m in able if not m.wait]:
                for m in ready:
                    m.no = []
                pick, j.why = choose(ready, j.mem, j.cpus, j.gpu)
                chosen = pick or ready[0]
                j.state, j.machine, j.started = "running", chosen.name, time.time()
                j.pid = os.getpid()  # until the worker's own number is known
                j.save()
                try:
                    j.pid = launch("_work", str(j.id), folder=j.folder, env={**clean(dict(os.environ)), **j.env})
                except OSError as e:  # such as when its folder is gone
                    j.state, j.code, j.ended, j.pid = "failed", 255, time.time(), 0
                    j.log.write_text(f"[jobx] could not start it in {j.folder}: {e}\n", encoding="utf-8")
                    j.save()
                    continue
                now = load(j.id)
                if now and now.state == "running":
                    j.save()
                chosen.take(j.mem, j.cpus, j.gpu)
            else:
                why = "; ".join(f"{m.name}: {', '.join(m.wait)}" for m in able) or f"no longer in the settings: {', '.join(j.able)}"
                if why != j.why:
                    j.why = why
                    j.save()
    return bool(waiting or running)


def dispatch() -> int:
    with open(HOME / "dispatcher.lock", "a+b") as f:
        while True:
            if not lock(f):
                return 0  # another one is at work
            try:
                while hand_out():
                    time.sleep(PAUSE)
            except Exception as e:
                with open(HOME / "dispatcher.log", "a", encoding="utf-8") as log:
                    log.write(f"{time.ctime()} {type(e).__name__}: {e}\n")
                time.sleep(PAUSE)
            finally:
                unlock(f)
            time.sleep(0.5)
            if not any(j.state in ("waiting", "running") for j in jobs()):  # one may have come in just now
                return 0


# ---- commands -----------------------------------------------------------------------------

def span(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}h{s % 3600 // 60:02}m" if s >= 3600 else f"{s // 60}m{s % 60:02}s"


def show_list() -> int:
    every, now = jobs(), time.time()
    live = [j for j in every if j.state in ("waiting", "running")]
    for j in [*[j for j in every if j not in live][-10:], *live]:
        took = span((j.ended or now) - (j.started or j.queued))
        needs = f"{amount(j.mem)}, {j.cpus} threads" + (", graphics card" if j.gpu else "")
        end = f"  exit code {j.code}" if j.state == "failed" else f"  {j.why}" if j.state == "waiting" else ""
        print(f"{j.id:>5}  {j.state:<9}  {j.machine or '-':<12}  {took:>7}  {j.name} ({needs}){end}")
    if not every:
        print("the queue is empty")
    return 0


def wait(numbers: list[int]) -> int:
    worst, checked = 0, 0.0
    for n in numbers:
        while (j := load(n)) and j.state in ("waiting", "running"):
            if time.time() - checked > 15:
                wake()
                checked = time.time()
            time.sleep(1)
        assert j
        print(f"=== job {n}, {j.name}: {j.state}" + (f" on {j.machine}" if j.machine else ""))
        sys.stdout.flush()
        sys.stdout.buffer.write(j.text().encode("utf-8"))
        sys.stdout.flush()
        worst = max(worst, 0 if j.state == "done" else abs(j.code or 1))
    return min(worst, 255)


def cancel(numbers: list[int]) -> int:
    code = 0
    for n in numbers:
        job = load(n)
        if not job or job.state not in ("waiting", "running"):
            note(f"job {n} has already ended ({job.state})" if job else f"there is no job {n}")
            code = 2
            continue
        (HOME / f"{n}.cancel").touch()
        note(f"job {n} is being stopped" if job.state == "running" else f"job {n} is out of the queue")
    return code


def main(verb: str, argv: list[str]) -> int:
    make_home()
    p = argparse.ArgumentParser(prog=f"jobx {verb}")
    if verb not in ("list", "_dispatch"):
        p.add_argument("job", type=int, nargs="+" if verb == "wait" else None)
    a = p.parse_args(argv)
    if verb == "_dispatch":
        return dispatch()
    if verb == "_work":
        return work(a.job)
    wake()
    if verb == "list":
        return show_list()
    for n in a.job if verb == "wait" else [a.job]:
        if not load(n):
            note(f"there is no job {n}")
            return 2
    if verb == "wait":
        try:
            return wait(a.job)
        except KeyboardInterrupt:
            note("stopped waiting; the jobs carry on")
            return 130
    if verb == "cancel":
        return cancel([a.job])
    job = load(a.job)
    assert job
    if verb == "log":
        sys.stdout.buffer.write(job.text().encode("utf-8"))
    return 0
