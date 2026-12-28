"""jobx: run a heavy job on whichever of your machines has room, with enforced limits.

  jobx [options] SCRIPT [ARGS ...]    for example: jobx --mem 8G --cpus 4 bake.py --quality high
  jobx --where SCRIPT                 only show the choice and the reasons
  jobx --queue [options] SCRIPT ...   put it in the queue and return at once
  jobx list                           the queue, and recent jobs
  jobx log N                          what job N has printed so far
  jobx wait N [N ...]                 wait for jobs to end, then show what they printed
  jobx cancel N                       stop job N, or take it out of the queue

  jobx setup                          find Slurm on this machine and add it
  jobx setup --ssh HOST               add another machine
  jobx machines                       your machines and how busy they are
  jobx at MACHINE list                jobs on another machine (also: follow N, fetch N, cancel N, rm N)
  jobx guard install                  make AI coding tools use jobx for heavy commands

SCRIPT can also be a program (jobx ffmpeg -i ...) or one quoted shell line.

The usual LSF and Slurm names work too, with their own options (for example: jobx bsub -h):
  LSF    jobx bsub, bjobs, bkill, bpeek, bhist, bhosts, bqueues
  Slurm  jobx sbatch, srun, squeue, scancel, sacct, sinfo

A script can state its own needs in a comment near the top; options on the command line win:
  # job: --mem 8G --cpus 4 --gpu --time 3:00:00
#SBATCH and #BSUB lines are understood as well.

How it chooses
  1. Which machines can run it: enough memory and threads, and the right system.
  2. Which can start it now, going by Slurm's queue and by what is really free.
  3. The least loaded of those; when it is close, another machine than this one, to keep this one responsive.
     If none can start it now: the one with the least work waiting.
  4. If other programs hold the memory or the graphics card it needs, jobx waits until they let go (--now: don't wait for that).
Another machine gets a copy of this folder (not what Git ignores, and no .env or key files), and new and changed files come back.
Queued jobs are not tied to a machine until one has room; older jobs go first, and smaller ones may slip in beside them.
A queued job uses the files as they are when it starts, not as they were when it was queued.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path

from jobx import __version__, jobqueue, names, needs, remote
from jobx.common import INSIDE, MAX_SEND, Trouble, amount, job_name, megabytes, note, size
from jobx.machines import Machine, choose, look, machine, machines, never


def simple(line: str) -> list[str] | None:
    """The words of a line that needs no shell."""
    if re.search(r"[|&;<>()$`*?~#\n\"'\\]", line):
        return None
    return line.split() or None


def status(m: Machine) -> str:
    if m.no:
        return "can't: " + "; ".join(m.no)
    return (f"{m.cpu_busy / m.all_threads:.0%} processor, {m.free / 1024:.0f} GB free, {m.waiting} waiting" if not m.off else "") + ("; not ready: " + "; ".join(m.wait) if m.wait else "")


def show_machines() -> int:
    every = machines()
    look(every)
    for m in every:
        offers = f"offers {m.memory / 1024:.0f} GB, {m.threads} threads" + (f", {m.gpus} graphics card" + "s" * (m.gpus > 1) if m.gpus else "")
        now = m.off or f"jobs hold {m.held_memory / 1024:.0f} GB and {m.held_threads} threads; really {m.cpu_busy / m.all_threads:.0%} busy with {m.free / 1024:.0f} GB free"
        print(f"{m.name:<12} {'this machine' if m.local else 'ssh ' + m.ssh}: {offers}\n{'':<12} {now}")
    return 0


def main(argv: list[str]) -> int:
    verb = argv[0] if argv else "--help"
    if verb == "setup":
        from jobx import setup
        return setup.main(argv[1:])
    if verb == "guard":
        from jobx import guard_setup
        return guard_setup.main(argv[1:])
    if verb == "at":
        return remote.main(argv[1:])
    if verb == "machines":
        return show_machines()
    if verb in jobqueue.VERBS:
        return jobqueue.main(verb, argv[1:])
    if verb in names.VERBS:
        return names.main(verb, argv[1:])
    return run(argv or ["--help"])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jobx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"jobx {__version__}")
    p.add_argument("--mem", help="memory, enforced (default 4G)")
    p.add_argument("--cpus", type=int, help="threads (default 2)")
    p.add_argument("--gpu", action="store_true", help="needs a graphics card")
    p.add_argument("--time", help="time limit, h:mm:ss (default 2 hours)")
    p.add_argument("--name", help="job name")
    p.add_argument("--output", help="when a queued job ends, also write what it printed to this file; %%j is the job's number")
    p.add_argument("--on", metavar="MACHINE", help="don't choose, use this machine")
    p.add_argument("--queue", action="store_true", help="put it in the queue and return at once")
    p.add_argument("--now", action="store_true", help="don't wait for memory or a graphics card that programs outside jobx hold")
    p.add_argument("--where", action="store_true", help="show the choice, and what would be sent, without running anything")
    p.add_argument("--line", action="store_true", help="the command is one shell line (bash on Linux, cmd.exe on Windows)")
    p.add_argument("script", help="a script, a program, or one quoted shell line")
    p.add_argument("args", nargs=argparse.REMAINDER)
    return p


def understand(p: argparse.ArgumentParser, command: list[str], as_line: bool) -> tuple[Path | None, str, list[str]]:
    """The script if it is one, the shell line if it is one, and the words."""
    if as_line or len(command) == 1 and re.search(r"\s", command[0]) and not Path(command[0]).is_file():
        text = " ".join(command)
        words = simple(text)
        if not words or not shutil.which(words[0]) and not Path(words[0]).is_file():  # such as "echo hello" in Windows, where echo is part of the shell
            return None, text, command
        command = words
    if command[0] in ("python", "python3", "py") and command[1:2] == ["-u"]:
        command = [command[0], *command[2:]]  # every job gets PYTHONUNBUFFERED
    if command[0] in ("python", "python3", "py", "bash", "sh") and len(command) > 1:  # not /opt/python3 or python3.11: somebody chose that one
        if Path(command[1]).is_file():
            command = command[1:]
        elif re.search(r"\.(py|sh)$", command[1]):
            p.error(f"there is no script {command[1]}")
    if Path(command[0]).is_file():
        return Path(command[0]), "", command
    if re.search(r"[\\/]", command[0]) and not shutil.which(command[0]) or Path(command[0]).suffix.lower() in (".py", ".sh", ".ps1", ".bat", ".cmd"):
        p.error(f"there is no script {command[0]}")
    return None, "", command


def run(argv: list[str], say: str = "", numbers: list[int] | None = None) -> int:
    p = parser()
    a = p.parse_args(argv)
    given = os.environ.pop("JOBX_WHY", "")  # set by the queue, which has chosen already; not for a jobx inside the job
    script, line, command = understand(p, [a.script, *a.args], a.line)
    top = Path.cwd().resolve()

    # What the script itself asks for
    head = line if line else needs.read(script) if script and needs.kind_of(script) in (".py", ".sh", ".ps1", ".bat", ".cmd") else ""
    stated = names.directives(head)
    if own := re.search(r"(?im)^\s*(?:#|::|rem)\s*job:\s*(--.+)$", "\n".join(head.splitlines()[:40])):
        stated += shlex.split(own[1])
    overwrite = bool(a.output)
    if stated:
        said = p.parse_args([*stated, "x"])
        if said.output and not a.output and not given and not (top / said.output).resolve().is_relative_to(top):
            p.error(f"the script wants its output in {said.output}, outside this folder; if you agree, put --output on the command line")
        for key in ("mem", "cpus", "time", "on", "name", "output"):
            setattr(a, key, getattr(a, key) or getattr(said, key))
        a.gpu = a.gpu or said.gpu
    mem, cpus, limit = megabytes(a.mem or "4G"), a.cpus or 2, a.time or "2:00:00"
    if cpus < 1:
        p.error("--cpus: at least 1")
    name = job_name(a.name or (script.name if script else Path(command[0]).name if not line else "line"))

    every, inside = machines(), INSIDE in os.environ
    here = next((m for m in every if m.local), None)
    if here and inside and not a.queue and not a.on:
        a.on = here.name  # already part of a job here
    chosen = machine(a.on).name if a.on else ""
    no = needs.objections(every, script, line, command, top, mem, cpus, a.gpu, chosen)
    if all(no.values()) and not a.where:
        raise Trouble("no machine can run this. " + "; ".join(f"{m} can't: {', '.join(why)}" for m, why in no.items()) + ("" if a.on or len(every) == 1 else ". To overrule a guess, use --on"))
    options = ["--mem", f"{mem}M", "--cpus", str(cpus), "--time", limit, "--name", name, *(["--gpu"] if a.gpu else []), *(["--now"] if a.now else []), *(["--line"] if line else [])]
    if a.queue and not a.where:
        return jobqueue.add(jobqueue.Job(0, name, str(top), [*options, "--", *([line] if line else command)], mem, cpus, a.gpu,
                                         [n for n, why in no.items() if not why], output=a.output or "", overwrite=overwrite, now=a.now), say, numbers)
    what = f"{name} ({amount(mem)}, {cpus} threads{', graphics card' if a.gpu else ''})"
    told = False
    while True:
        for m in every:
            m.no = list(no[m.name])
        if chosen and not a.where and (inside or a.now or given):  # nothing left to find out
            pick, why = machine(chosen), given or "you chose it"
            break
        look([m for m in every if not m.no])
        for m in every:
            if m.off:
                m.no.append(m.off)
            elif not m.no and not a.now and never(m, mem):
                m.no.append(never(m, mem))
        best, why = choose(every, mem, cpus, a.gpu)
        shown = [f"{m.name:<10} {status(m)}" for m in every if a.where or (m.no or m.wait) and m.name == (chosen or m.name)]
        if not told:
            print("\n".join(f"[jobx] {x}" for x in shown), end="\n" if shown else "", file=sys.stderr, flush=True)
        if not best:
            raise Trouble("no machine can run this now")
        pick, why = best, "you chose it" if chosen else why
        if a.where or a.now or not pick.wait:
            break
        if not told:
            told = True
            note(f"{what} waits for {pick.name}: {'; '.join(pick.wait)}. Close something there, ask for less, or use --now to leave it to Slurm, which doesn't know about other programs")
        time.sleep(jobqueue.PAUSE)
        every = machines()
    note(f"{what} -> {pick.name}: {why}")
    if a.where:
        if not pick.local:
            files, held = remote.pick(top)
            total = sum((top / n).stat().st_size for n in files)
            note(f"it would send {len(files)} files, {size(total)}" + (f", which is over the limit of {size(MAX_SEND)}" if total > MAX_SEND else "") + ":")
            print("\n".join(n.as_posix() for n in files))
            if held:
                note(f"it would not send (secrets, or outside this folder): {', '.join(n.as_posix() for n in held)}")
        return 0
    sys.stdout.flush()
    if not pick.local:
        code = remote.start(pick, needs.remote_command(script, line, command, top), name=name, mem=mem, cpus=cpus, limit=limit, gpu=a.gpu)
        if code and not a.on and here:
            note(f"if it failed because {pick.name} lacks something, try: jobx --on {here.name} ...")
        return code
    os.environ.setdefault("PYTHONUNBUFFERED", "1")  # so that output shows up at once, also in "jobx log"
    ready = needs.local_command(script, line, command, top)
    if sys.platform == "win32":
        from jobx import windows
        return windows.start(pick, ready, name=name, mem=mem, cpus=cpus, limit=limit, gpu=a.gpu)
    from jobx import linux
    return linux.start(pick, ready, name=name, mem=mem, cpus=cpus, limit=limit, gpu=a.gpu)


def entry() -> None:
    try:
        sys.exit(main(sys.argv[1:]))
    except Trouble as e:
        note(str(e))
        sys.exit(2 if isinstance(e, names.Refused) else 255)
    except KeyboardInterrupt:
        sys.exit(130)
