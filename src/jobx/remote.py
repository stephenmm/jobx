"""Runs a job on another machine: sends this folder over SSH, runs the command there through Slurm, brings back the results.

Nothing needs to be installed there except Slurm and Python 3; the few lines that run there are sent along with every call.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import io
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import IO, NoReturn

from jobx.common import HIDDEN, MAX_SEND, RESULTS, Trouble, note, size
from jobx.machines import Machine, machine

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", RESULTS}
SECRET = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*", "credentials.json", ".netrc", ".npmrc", ".pypirc")
VERBS = ("list", "follow", "fetch", "cancel", "rm")
MARK = b"\x01jobx\x01\n"

# Runs on the other machine, with whatever Python 3 that has (3.10 or later).
THERE = r'''
import base64, glob, json, os, re, shutil, subprocess, sys, tarfile, time
inp, out = sys.stdin.buffer, sys.stdout.buffer
MARK = b"\x01jobx\x01\n"
ROOT = os.path.normpath(os.path.expanduser("~/jobx-jobs"))
ask = json.loads(base64.b64decode(inp.readline()))
LIVE = ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING", "SIGNALING", "STAGE_OUT")

def say(**what):
    out.write(json.dumps(what).encode() + b"\n"); out.flush()

def fail(text):
    say(error=text); sys.exit(0)

def run(*args, **kw):
    try: return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True, **kw)
    except FileNotFoundError: fail(f"{args[0]} is not installed there")

def scan(work):
    found = {}
    for base, dirs, names in os.walk(work):
        dirs[:] = [d for d in dirs if d not in ask.get("skip", [])]
        for n in names:
            p = os.path.join(base, n)
            if os.path.isfile(p) and not os.path.islink(p):
                s = os.stat(p); found[os.path.relpath(p, work)] = [s.st_size, s.st_mtime_ns]
    return found

def folder(job):
    hits = glob.glob(f"{ROOT}/{int(job)}-*")
    if not hits: fail(f"there is no jobx job {job} there")
    return hits[0]

def state(job):
    """(state, exit code, reason): from Slurm while it remembers the job, afterwards from what was saved."""
    r = run("scontrol", "show", "job", str(job), "-o")
    m = re.search(r" JobState=(\w+) Reason=(\S+)", r.stdout)
    if not m:
        try: return open(folder(job) + "/state").read().split("|", 2)
        except OSError: pass
        if "Invalid job id" not in r.stderr: return ["UNKNOWN", "", (r.stderr or r.stdout).strip()[:200]]
        try: code = open(folder(job) + "/exit").read().strip()
        except OSError: return ["GONE", "", "Slurm no longer knows this job"]
        return ["COMPLETED" if code == "0" else "FAILED", code, ""]
    if m[1] in LIVE: return [m[1], "", "" if m[2] == "None" else m[2]]
    e = re.search(r" ExitCode=(\d+):(\d+)", r.stdout)
    keep = [m[1], str(int(e[1]) or (128 + int(e[2]) if int(e[2]) else 0)) if e else "", ""]
    with open(folder(job) + "/state", "w") as f: f.write("|".join(keep))
    return keep

def submit():
    os.makedirs(ROOT, mode=0o700, exist_ok=True)
    tmp = f"{ROOT}/new-{time.time_ns()}"; work = os.path.normpath(tmp + "/work"); os.makedirs(work)
    try:
        with tarfile.open(fileobj=inp, mode="r|gz") as t:
            for item in t:
                to = os.path.normpath(os.path.join(work, item.name))
                if not item.isfile() or not to.startswith(work + os.sep): raise OSError(f"{item.name} does not belong in the folder")
                os.makedirs(os.path.dirname(to), exist_ok=True)
                with open(to, "xb") as f: shutil.copyfileobj(t.extractfile(item), f)
                os.chmod(to, 0o755 if item.mode & 0o100 else 0o644); os.utime(to, (item.mtime, item.mtime))
        if ask["count"] != sum(len(f) for _, _, f in os.walk(work)): raise OSError("some files are missing")
    except (OSError, EOFError, tarfile.TarError) as e:
        shutil.rmtree(tmp); fail(f"the files did not arrive complete: {e}")
    with open(tmp + "/sent.json", "w") as f: json.dump(scan(work), f)
    # Held first: the folder gets the job's number before the job can start.
    args = ["sbatch", "--parsable", "--hold", "--job-name", ask["name"], "--mem", f"{ask['mem']}M", "--cpus-per-task", str(ask["cpus"]),
            "--time", ask["time"], "--chdir", ROOT, "--output", f"{ROOT}/%j-{ask['name']}/output.log", "--no-requeue"]
    if ask["gpu"]: args.append("--gres=gpu:1")
    script = tmp + "/job.sh"
    # In a file of its own: Slurm must not read #SBATCH lines in it again, and its exit can't skip ours.
    with open(tmp + "/command.sh", "w") as f: f.write(ask["command"] + "\n")
    with open(script, "w") as f:
        f.write('#!/bin/bash -l\nhere="' + ROOT + "/$SLURM_JOB_ID-" + ask["name"] + '"\n'
                'cd "$here/work" || exit 1\nexport PYTHONUNBUFFERED=1 JOBX_JOB=$SLURM_JOB_ID\n'
                'bash "$here/command.sh"\ncode=$?\necho $code > "$here/exit"\nexit $code\n')
    # A held job is accepted even if it could never run, so ask first.
    r = run(*args, "--test-only", script)
    if not r.returncode: r = run(*args, script)
    if r.returncode:
        shutil.rmtree(tmp); fail(r.stderr.strip() or "sbatch failed")
    job = r.stdout.strip().split(";")[0]
    os.rename(tmp, f"{ROOT}/{job}-{ask['name']}")
    r = run("scontrol", "release", job)
    if r.returncode:
        run("scancel", job); fail(f"job {job} could not be started: {r.stderr.strip()}")
    say(job=int(job), name=ask["name"])

def follow():
    job, at, last, told = ask["job"], ask["at"], None, time.time()
    log = folder(job) + "/output.log"
    while True:
        s = state(job)   # before the log is read, so that nothing is missed at the end
        if s[0] != last or time.time() - told > 15:
            say(state=s[0], reason=s[2]); last, told = s[0], time.time()
        if os.path.exists(log):
            with open(log, "rb") as f:
                f.seek(at)
                while data := f.read(65536):
                    at += len(data); say(text=base64.b64encode(data).decode(), at=at)
        if s[0] not in LIVE and s[0] != "UNKNOWN": return say(done=s[0], code=s[1])
        time.sleep(1)

def fetch():
    top = folder(ask["job"]); work = top + "/work"
    with open(top + "/sent.json") as f: sent = json.load(f)
    new = sorted(k for k, v in scan(work).items() if sent.get(k) != v)
    say(name=os.path.basename(top).split("-", 1)[1], count=len(new), bytes=sum(os.path.getsize(f"{work}/{n}") for n in new), state=state(ask["job"])[0])
    with tarfile.open(fileobj=out, mode="w|gz", **({"compresslevel": 3} if sys.version_info >= (3, 12) else {})) as t:
        for n in new: t.add(f"{work}/{n}", "work/" + n, recursive=False)
        if os.path.exists(top + "/output.log"): t.add(top + "/output.log", "printed")

def listing():
    rows = []
    for d in glob.glob(ROOT + "/[0-9]*-*"):
        job, name = os.path.basename(d).split("-", 1); s = state(int(job)); rows.append([int(job), name, s[0], s[2], os.path.getmtime(d + "/job.sh")])
    say(jobs=sorted(rows)[-20:])

def busy():
    with open("/proc/stat") as f: t = [int(x) for x in f.readline().split()[1:9]]
    return t[3] + t[4], sum(t)

def node():
    r = run("scontrol", "show", "node", "-o"); nodes = [l for l in r.stdout.splitlines() if l.startswith("NodeName=")]
    if not nodes: fail("Slurm does not answer: " + (r.stderr or r.stdout).strip()[:300])
    if len(nodes) > 1: fail(f"this Slurm has {len(nodes)} machines; jobx only works with a Slurm of its own on each machine")
    return dict(re.findall(r"(\w+)=(\S*)", nodes[0]))

def load():
    a = busy(); n = node()
    gpu = run("sh", "-c", "PATH=$PATH:/usr/lib/wsl/lib nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null")
    queue = run("squeue", "-h", "-O", "State:|,tres-alloc:|,tres-per-node:|,tres-per-job:|"); time.sleep(0.3); b = busy()
    with open("/proc/meminfo") as f: mem = dict(re.findall(r"(\w+):\s+(\d+)", f.read()))
    say(queue=queue.stdout, gpu=gpu.stdout.strip(), up=n.get("State", "").lower(), per_core=int(n.get("ThreadsPerCore", 1)),
        free=int(mem["MemAvailable"]) // 1024, total=int(mem["MemTotal"]) // 1024, threads=os.cpu_count(), busy=1 - (b[0] - a[0]) / max(1, b[1] - a[1]))

def sizes():
    n = node(); r = subprocess.run(["bash", "-lc", "command -v uv"], stdin=subprocess.DEVNULL, capture_output=True)
    threads = int(n.get("CPUEfctv") or int(n["CPUTot"]) - int(n.get("CoreSpecCount") or 0) * int(n.get("ThreadsPerCore") or 1))
    gpus = sum(int(x) for x in re.findall(r"gpu(?::[^:,()]*[A-Za-z_][^:,()]*)?:(\d+)", n.get("Gres", "")))
    say(threads=threads, memory=int(n["RealMemory"]) - int(n.get("MemSpecLimit") or 0), gpus=gpus, uv=not r.returncode, up=n.get("State", "").lower())

def cancel():
    r = run("scancel", str(ask["job"]))
    fail(r.stderr.strip()) if r.returncode else say(ok=True)

def rm():
    if state(ask["job"])[0] in LIVE + ("UNKNOWN",): fail("that job has not finished; cancel it first")
    shutil.rmtree(folder(ask["job"])); say(ok=True)

out.write(MARK); out.flush()
try: {"submit": submit, "follow": follow, "fetch": fetch, "list": listing, "load": load, "sizes": sizes, "cancel": cancel, "rm": rm}[ask["do"]]()
except BrokenPipeError: pass
except Exception as e: say(error=f"{type(e).__name__}: {e}")
'''

BOOT = "exec(__import__('base64').b64decode(__import__('sys').stdin.buffer.readline()))"


class Lost(Trouble):
    """The connection to the other machine failed."""


class Call:
    """One conversation with a machine, over SSH; for this machine without SSH."""

    def __init__(self, m: Machine, **ask: object) -> None:
        self.m = m
        # -I: Python must not pick up modules from the folder it is started in.
        if m.local:
            command = m.slurm("python3", "-I", "-c", BOOT) if m.windows else [sys.executable, "-I", "-c", BOOT]
        else:
            # Double quotes mean the same to sh, cmd.exe and PowerShell here.
            line = f'python3 -I -c "{BOOT}"'
            command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                       *shlex.split(m.ssh), f"wsl.exe -d {m.wsl} -e {line}" if m.wsl else line]
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=HIDDEN if m.local else 0)
        except OSError as e:
            raise Trouble(f"can't start {command[0]}: {e.strerror}") from None
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self.to: IO[bytes] = self.proc.stdin
        self.back: IO[bytes] = self.proc.stdout
        self.err: IO[bytes] = self.proc.stderr
        try:
            self.to.write(base64.b64encode(THERE.encode()) + b"\n" + base64.b64encode(json.dumps(ask).encode()) + b"\n")
            self.to.flush()
        except OSError:
            self.lost()

    def lost(self) -> NoReturn:
        self.proc.kill()
        text = self.err.read().replace(b"\0", b"").decode(errors="replace").strip()
        raise Lost(f"no connection to {self.m.name}" + (f": {text.splitlines()[-1]}" if text else ""))

    def begin(self) -> None:
        """Skip anything a login prints before our own output."""
        try:
            self.to.close()
        except OSError:
            self.lost()
        while line := self.back.readline():
            if line.endswith(MARK):
                return
        self.lost()

    def line(self) -> dict[str, object]:
        text = self.back.readline()
        if not text.endswith(b"\n"):
            self.lost()
        got: dict[str, object] = json.loads(text)
        if "error" in got:
            raise Trouble(f"{self.m.name}: {got['error']}")
        return got

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()
        for pipe in (self.to, self.back, self.err):
            try:
                pipe.close()
            except OSError:
                pass


def ask_once(m: Machine, **ask: object) -> dict[str, object]:
    call = Call(m, **ask)
    try:
        call.begin()
        return call.line()
    finally:
        call.close()


# ---- what is sent -------------------------------------------------------------------------

def secret(path: Path) -> bool:
    return any(fnmatch.fnmatch(path.name.lower(), p) for p in SECRET) and path.name.lower() != ".env.example"


def listed(top: Path) -> Iterator[Path]:
    """The files in this folder; in a Git repository, without the ones that Git ignores."""
    if any((p / ".git").exists() for p in (top, *top.parents)):
        if not shutil.which("git"):
            raise Trouble("this folder is in a Git repository, but git is not installed, so I can't tell which files must stay here")
        git = subprocess.run(["git", "-C", str(top), "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, creationflags=HIDDEN)
        if git.returncode:
            raise Trouble(f"Git can't say which files must stay here: {git.stderr.decode(errors='replace').strip()[:300]}")
        yield from (Path(n) for n in sorted(set(os.fsdecode(git.stdout).split("\0")) - {""}))
        return
    for base, dirs, files in os.walk(top):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        yield from (Path(base, f).relative_to(top) for f in files)


def pick(top: Path) -> tuple[list[Path], list[Path]]:
    """The files to send, and the ones held back: they look like secrets, or are links to something outside this folder."""
    if top == Path.home().resolve() or top.parent == top:
        raise Trouble("this folder is too broad to send; go to the folder of the job")
    names = [n for n in listed(top) if not SKIP_DIRS & set(n.parts[:-1]) and (top / n).is_file()]
    real = {n: (top / n).resolve() for n in names}
    fine = {n for n in names if real[n] == top / n and not secret(n)}
    targets = {real[n] for n in fine}
    # A link may only bring along what would be sent anyway.
    send = [n for n in names if n in fine or real[n] in targets and not secret(n)]
    return send, [n for n in names if n not in set(send)]


def to_send(top: Path) -> list[Path]:
    """The files to send; says what is held back, and refuses what is too much."""
    names, held = pick(top)
    if held:
        note(f"not sending files that may hold secrets or lie outside this folder: {', '.join(n.as_posix() for n in held[:5])}" + (f" and {len(held) - 5} more" if len(held) > 5 else ""))
    total = sum((top / n).stat().st_size for n in names)
    if total > MAX_SEND:
        big = sorted(names, key=lambda n: -(top / n).stat().st_size)[:3]
        raise Trouble(f"this folder is too big to send ({size(total)}, at most {size(MAX_SEND)}). Biggest: "
                      + ", ".join(f"{n.as_posix()} ({size((top / n).stat().st_size)})" for n in big) + ". Files that Git ignores are not sent")
    note(f"sending {len(names)} files, {size(total)}")
    return names


def pack(top: Path, names: list[Path], to: IO[bytes]) -> None:
    with tarfile.open(fileobj=to, mode="w|gz", compresslevel=3) as tar:
        for n in names:
            stat = (top / n).stat()
            info = tarfile.TarInfo(n.as_posix())
            info.mtime = int(stat.st_mtime)
            info.mode = 0o755 if n.suffix in (".sh", "") or os.name != "nt" and stat.st_mode & 0o100 else 0o644
            if n.suffix == ".sh":
                data = (top / n).read_bytes().replace(b"\r\n", b"\n")  # Linux shells refuse Windows line ends
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.size = stat.st_size
                with (top / n).open("rb") as f:
                    tar.addfile(info, f)


# ---- what comes back ----------------------------------------------------------------------

def results_folder(top: Path, name: str) -> Path:
    """A new, empty folder for the results, and beside it a file for what the job printed."""
    base = top / RESULTS
    if base.resolve() != top.resolve() / RESULTS:
        raise Trouble(f"{base} is a link to another place; I won't put results there")
    base.mkdir(exist_ok=True)
    try:
        with (base / ".gitignore").open("x", encoding="utf-8") as f:
            f.write("*\n")
    except FileExistsError:
        pass
    for again in range(1, 1000):
        into = base / (name if again == 1 else f"{name}-{again}")
        try:
            into.with_name(into.name + ".log").open("x").close()
            into.mkdir()
            return into.resolve()
        except FileExistsError:
            continue
    raise Trouble(f"there are too many folders like {base / name}")


def place_for(into: Path, name: str) -> Path | None:
    """Where a result belongs, or nothing if its name is impossible or leads out of the folder."""
    parts = PurePosixPath(name).parts
    if not parts or os.name == "nt" and re.search(r'[<>:"|?*\\\0]', "".join(parts)):
        return None
    target = into.joinpath(*parts)
    return target if target.resolve().is_relative_to(into) else None


def fetch(m: Machine, job: int, top: Path) -> tuple[Path, list[Path]]:
    """Get the results. Returns their folder and the files in it that the job made or changed."""
    call = Call(m, do="fetch", job=job, skip=sorted(SKIP_DIRS))
    got: list[Path] = []
    bad: list[str] = []
    try:
        call.begin()
        head = call.line()
        into = results_folder(top, f"{m.name}-{job}-{head['name']}")
        try:
            with tarfile.open(fileobj=call.back, mode="r|gz") as tar:
                for item in tar:
                    printed = item.name == "printed"
                    target = into.with_name(into.name + ".log") if printed else place_for(into, item.name.removeprefix("work/"))
                    source = tar.extractfile(item) if item.isfile() else None
                    if source is None or target is None:
                        bad.append(item.name)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as f:
                        while data := source.read(2**20):
                            f.write(data)
                    if item.mode & 0o100 and os.name != "nt":
                        target.chmod(target.stat().st_mode | 0o100)
                    if not printed:
                        got.append(target)
        except (tarfile.TarError, EOFError) as e:
            raise Lost(f"the results of job {job} did not arrive complete ({e}). They are still on {m.name}; try: jobx at {m.name} fetch {job}") from None
        if len(got) + len(bad) < int(str(head["count"])):
            raise Lost(f"some results of job {job} are missing. They are still on {m.name}; try: jobx at {m.name} fetch {job}")
    finally:
        call.close()
    if bad:
        note(f"skipped {len(bad)} files whose names can't be used here; they are still on {m.name}: {', '.join(bad[:3])}", m.name)
    return into, got


Before = dict[str, tuple[int, int]]


def stamp(path: Path) -> tuple[int, int]:
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def put_back(into: Path, made: list[Path], top: Path, before: Before, who: str) -> None:
    """Move results into the folder itself, except where a file here is not the one that was sent."""
    moved, kept = 0, []
    for source in made:
        name = source.relative_to(into)
        target = top / name
        try:
            known = not os.path.lexists(target) or not target.is_symlink() and target.is_file() and before.get(name.as_posix()) == stamp(target)
            if not known or not target.parent.resolve().is_relative_to(top):  # a link in the way must not lead elsewhere
                kept.append(name.as_posix())
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and os.name != "nt":
                source.chmod(stat.S_IMODE(target.stat().st_mode))
            os.replace(source, target)
            moved += 1
        except OSError:
            kept.append(name.as_posix())
    for folder in [*sorted((p for p in into.rglob("*") if p.is_dir()), reverse=True), into]:
        if not any(folder.iterdir()):
            folder.rmdir()
    if moved:
        note(f"put {moved} file{'s' * (moved != 1)} in {top}", who)
    if kept:
        note(f"left {len(kept)} in {into}, because the files here changed or were never sent: {', '.join(kept[:5])}", who)


# ---- a job --------------------------------------------------------------------------------

def follow(m: Machine, job: int) -> int:
    """Show the job's output until it ends; returns its exit code."""
    at, tries, shown = 0, 0, ""
    while True:
        call: Call | None = None
        try:
            call = Call(m, do="follow", job=job, at=at)
            call.begin()
            while True:
                got = call.line()
                tries = 0
                if "text" in got:
                    sys.stdout.buffer.write(base64.b64decode(str(got["text"])))
                    sys.stdout.buffer.flush()
                    at = int(str(got["at"]))
                elif "state" in got:
                    now = str(got["state"]).lower() + (f" ({got['reason']})" if got["state"] == "PENDING" and got["reason"] else "")
                    if now != shown and got["state"] in ("PENDING", "RUNNING", "UNKNOWN"):
                        note(f"job {job} is {now}", m.name)
                        shown = now
                elif "done" in got:
                    state, code = str(got["done"]), str(got["code"])
                    why = {"OUT_OF_MEMORY": "it used more memory than it asked for; try a larger --mem", "TIMEOUT": "it ran out of time; try a longer --time"}
                    note(f"job {job} {state.lower()}" + (f" with exit code {code}" if state == "FAILED" else "") + (f": {why[state]}" if state in why else ""), m.name)
                    return 0 if state == "COMPLETED" else int(code) if code.isdigit() and int(code) else 1
        except Lost as e:
            tries += 1
            if tries > 20:
                raise Lost(f"{e}. The job carries on; later run: jobx at {m.name} follow {job}") from None
            note(f"{e}; trying again", m.name)
            time.sleep(min(30, 2 * tries))
        finally:
            if call:
                call.close()


def watch(m: Machine, job: int, top: Path, before: Before | None = None) -> int:
    try:
        code = follow(m, job)
        into, made = fetch(m, job, top)
        if before is not None and code == 0:
            put_back(into, made, top, before, m.name)
        else:
            note(f"{len(made)} new or changed files are in {into}, and what it printed is in {into.name}.log beside it", m.name)
        return code
    except KeyboardInterrupt:
        note(f"stopped watching; job {job} carries on. Watch again: jobx at {m.name} follow {job}   Stop it: jobx at {m.name} cancel {job}", m.name)
        return 130


def start(m: Machine, line: str, *, name: str, mem: int, cpus: int, limit: str, gpu: bool) -> int:
    """Send this folder, run the shell line there and bring back what it made."""
    top = Path.cwd().resolve()
    names = to_send(top)
    before = {n.as_posix(): stamp(top / n) for n in names}
    name = re.sub(r"\W+", "_", name, flags=re.A).strip("_") or "job"
    call = Call(m, do="submit", name=name, mem=mem, cpus=cpus, time=limit, gpu=gpu, count=len(names), command=line)
    try:
        try:
            pack(top, names, call.to)
        except OSError as e:
            if e.filename:
                raise Trouble(f"can't read {e.filename}: {e.strerror}") from None
            # otherwise the other side stopped listening; begin() reads why
        call.begin()
        job = int(str(call.line()["job"]))
    finally:
        call.close()
    note(f"job {job} submitted", m.name)
    return watch(m, job, top, before)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="jobx at", description="Look after jobs on another machine. Its finished jobs keep their files there until you remove them with rm.")
    p.add_argument("machine")
    p.add_argument("verb", choices=VERBS, help="list its jobs, follow one again, fetch its results so far, cancel it, or rm its files there")
    p.add_argument("job", type=int, nargs="?")
    a = p.parse_args(argv)
    m = machine(a.machine)
    if m.local:
        raise Trouble(f"{m.name} is this machine; use jobx list, or Slurm's own squeue and scancel")
    if a.verb != "list" and a.job is None:
        p.error("say which job")
    if a.verb == "follow":
        return watch(m, a.job, Path.cwd().resolve())
    if a.verb == "fetch":
        into, made = fetch(m, a.job, Path.cwd().resolve())
        note(f"{len(made)} new or changed files are in {into}, and what it printed is in {into.name}.log beside it", m.name)
    elif a.verb != "list":
        ask_once(m, do=a.verb, job=a.job)
        note(f"job {a.job} " + ("cancelled" if a.verb == "cancel" else "removed"), m.name)
    else:
        rows = ask_once(m, do="list")["jobs"]
        assert isinstance(rows, list)
        for job, name, state, reason, when in rows:
            print(f"{job:>6}  {time.strftime('%b %d %H:%M', time.localtime(when))}  {state.lower():<14} {name}" + (f"  ({reason})" if state == "PENDING" else ""))
        if not rows:
            print("no jobs yet")
    return 0
