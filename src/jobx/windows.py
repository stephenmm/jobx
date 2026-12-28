"""Runs a job on this Windows machine. Slurm, which runs in WSL, keeps the queue; Windows enforces the limits.

  memory     over --mem, the whole job is stopped (exit code 137)
  processor  the job never gets more than --cpus threads' worth of time
  graphics   jobs with --gpu take turns; graphics memory is not limited
The limits hold for the program and everything it starts, and whatever it leaves running is stopped when it ends.
"""

from __future__ import annotations

import sys

assert sys.platform == "win32"

import ctypes
import os
import re
import shutil
import subprocess
import threading
import time
from ctypes import wintypes as w
from typing import IO

from jobx.common import INSIDE, Trouble, amount, note
from jobx.machines import Machine

OVER_MEMORY, STOPPED = 137, 143
CREATE_SUSPENDED = 0x4


class Basic(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", w.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]


class Extended(ctypes.Structure):
    _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class Rate(ctypes.Structure):
    _fields_ = [("ControlFlags", w.DWORD), ("CpuRate", w.DWORD)]


class Port(ctypes.Structure):
    _fields_ = [("CompletionKey", ctypes.c_void_p), ("CompletionPort", w.HANDLE)]


k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")
k32.CreateJobObjectW.restype = w.HANDLE
k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
k32.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
k32.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
k32.CreateIoCompletionPort.restype = w.HANDLE
k32.CreateIoCompletionPort.argtypes = [w.HANDLE, w.HANDLE, ctypes.c_size_t, w.DWORD]
k32.GetQueuedCompletionStatus.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_void_p), w.DWORD]
k32.OpenProcess.restype = w.HANDLE
k32.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
k32.CloseHandle.argtypes = [w.HANDLE]
ntdll.NtResumeProcess.argtypes = [w.HANDLE]


def check(ok: int) -> None:
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


class Box:
    """A Windows job object: hard limits for a program and everything it starts."""

    def __init__(self, memory: int, cpus: int) -> None:
        self.handle = k32.CreateJobObjectW(None, None)
        check(self.handle)
        self.over_memory = threading.Event()
        limits = Extended()
        # stop everything when this launcher ends | total memory | below-normal priority, so that the desktop stays responsive
        limits.Basic.LimitFlags = 0x2000 | 0x200 | 0x20
        limits.Basic.PriorityClass = 0x4000
        limits.JobMemoryLimit = memory
        check(k32.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        rate = Rate(0x1 | 0x4, max(1, min(10000, cpus * 10000 // (os.cpu_count() or 1))))
        check(k32.SetInformationJobObject(self.handle, 15, ctypes.byref(rate), ctypes.sizeof(rate)))
        self.port = k32.CreateIoCompletionPort(w.HANDLE(-1), None, 0, 1)
        check(self.port)
        port = Port(None, self.port)
        check(k32.SetInformationJobObject(self.handle, 7, ctypes.byref(port), ctypes.sizeof(port)))
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        what, key, data = w.DWORD(), ctypes.c_size_t(), ctypes.c_void_p()
        while k32.GetQueuedCompletionStatus(self.port, ctypes.byref(what), ctypes.byref(key), ctypes.byref(data), 0xFFFFFFFF):
            if what.value in (9, 10):  # a process or the job reached the memory limit
                self.over_memory.set()

    def start(self, command: list[str] | str, env: dict[str, str]) -> subprocess.Popen[bytes]:
        # Suspended until it is in the box, so that nothing it starts can escape.
        child = subprocess.Popen(command, env=env, creationflags=CREATE_SUSPENDED)
        process = k32.OpenProcess(0x1F0FFF, False, child.pid)
        try:
            check(process)
            check(k32.AssignProcessToJobObject(self.handle, process))
            if ntdll.NtResumeProcess(process):
                raise OSError("Windows could not start the program")
        except OSError:
            child.kill()
            raise
        finally:
            k32.CloseHandle(process)
        return child

    def stop(self, code: int) -> None:
        k32.TerminateJobObject(self.handle, code)

    def peak(self) -> int:
        got = Extended()
        check(k32.QueryInformationJobObject(self.handle, 9, ctypes.byref(got), ctypes.sizeof(got), None))
        return int(got.PeakJobMemoryUsed)


class Turn:
    """A place in Slurm's queue. Slurm holds it with a tiny Linux process that ends when we close its input, or when we die."""

    def __init__(self, m: Machine, name: str, megabytes: int, cpus: int, limit: str, gpu: bool) -> None:
        self.m = m
        self.job = ""
        self.gone = threading.Event()
        self.why: list[str] = []
        self.proc = subprocess.Popen(
            [*m.slurm("srun"), "--ntasks=1", "--job-name", name, f"--mem={megabytes}M", f"--cpus-per-task={cpus}", f"--time={limit}",
             *(["--gres=gpu:1"] if gpu else []), "sh", "-c", "echo GO $SLURM_JOB_ID; exec cat >/dev/null"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
        assert self.proc.stdout and self.proc.stderr
        self.ready = threading.Event()
        self.readers = [threading.Thread(target=self._out, args=(self.proc.stdout,), daemon=True),
                        threading.Thread(target=self._err, args=(self.proc.stderr,), daemon=True)]
        for r in self.readers:
            r.start()

    def _out(self, pipe: IO[bytes]) -> None:
        for line in pipe:
            if got := re.search(rb"GO (\d+)", line):
                self.job = got[1].decode()
                self.ready.set()
        self.gone.set()
        self.ready.set()

    def _err(self, pipe: IO[bytes]) -> None:
        for line in pipe:
            text = line.replace(b"\0", b"").decode(errors="replace").strip()
            if queued := re.search(r"job (\d+) queued and waiting", text):
                self.job = queued[1]
                note(f"job {self.job} is waiting for its turn", self.m.name)
            elif text and not text.startswith("wsl:") and "has been allocated resources" not in text:
                self.why.append(re.sub(r"^(srun|slurmstepd): (error: )?", "", text))

    def wait(self) -> None:
        while not self.ready.wait(0.2):
            pass
        if self.gone.is_set():
            self.readers[1].join(5)
            raise Trouble("Slurm did not start the job: " + ("; ".join(self.why) or f"no answer from Slurm in {self.m.wsl}"))

    def reason(self) -> str:
        self.readers[1].join(3)
        text = " ".join(self.why)
        return "it ran out of time; try a longer --time" if "TIME LIMIT" in text else "it was cancelled, or Slurm stopped"

    def end(self) -> None:
        assert self.proc.stdin
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        if not self.job or not self.ready.is_set():
            self.proc.kill()
            if self.job:
                cancel(self.m, self.job)
            return
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            cancel(self.m, self.job)
            self.proc.kill()


def cancel(m: Machine, job: str) -> None:
    subprocess.run(m.slurm("scancel", job), stdin=subprocess.DEVNULL, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)


def resolve(command: list[str] | str) -> list[str] | str:
    """A text runs as a cmd.exe line; otherwise find the program the way a shell would."""
    if isinstance(command, str):
        return f'"{os.environ.get("COMSPEC", "cmd.exe")}" /d /s /c "{command}"'
    found = shutil.which(command[0])
    if not found:
        raise Trouble(f"can't find the program {command[0]}")
    return [found, *command[1:]]


def start(m: Machine, command: list[str] | str, *, name: str, mem: int, cpus: int, limit: str, gpu: bool) -> int:
    ready = resolve(command)
    if INSIDE in os.environ:  # already inside a job: its limits hold, and waiting for a second turn could wait forever
        return subprocess.run(ready).returncode
    turn = Turn(m, name, mem, cpus, limit, gpu)
    box: Box | None = None
    try:
        turn.wait()
        note(f"job {turn.job} runs with {amount(mem)} and {cpus} threads" + (" and a graphics card" if gpu else ""), m.name)
        box = Box(mem * 2**20, cpus)
        child = box.start(ready, {**os.environ, INSIDE: turn.job})
        while True:
            try:
                code = child.wait(0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            if turn.gone.is_set():
                box.stop(STOPPED)
                note(f"job {turn.job} was stopped: {turn.reason()}", m.name)
                return STOPPED
            if box.over_memory.is_set():
                time.sleep(1)  # let the program print its own error first
                break
        time.sleep(0.05)
        if box.over_memory.is_set():
            box.stop(OVER_MEMORY)
            note(f"job {turn.job} was stopped: it needed more than its {amount(mem)} of memory; try a larger --mem", m.name)
            return OVER_MEMORY
        note(f"job {turn.job} ended with exit code {code}; most memory used: {box.peak() / 2**30:.1f} GB", m.name)
        return code
    except OSError as e:
        raise Trouble(f"Windows refused: {e}") from None
    except KeyboardInterrupt:
        note("stopped", m.name)
        return 130
    finally:
        if box:
            box.stop(STOPPED)
        turn.end()


class Memory(ctypes.Structure):
    _fields_ = [("length", w.DWORD), ("load", w.DWORD), ("total", ctypes.c_uint64), ("free", ctypes.c_uint64), ("rest", ctypes.c_uint64 * 5)]


def figures() -> tuple[int, int, float, int]:
    """MB free, MB in all, how busy the processor is (0 to 1), and its threads."""
    def times() -> tuple[int, int]:
        idle, kernel, user = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value

    a = times()
    time.sleep(0.3)
    b = times()
    memory = Memory(ctypes.sizeof(Memory))
    k32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return memory.free // 2**20, memory.total // 2**20, 1 - (b[0] - a[0]) / max(1, b[1] - a[1]), os.cpu_count() or 1
