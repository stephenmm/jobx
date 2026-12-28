"""The LSF and Slurm names for what jobx does: bsub, bjobs, sbatch, squeue and so on.

Options that would change what a job does, but that jobx can't honor, are refused.
Options that only matter on a big shared cluster (queue, project, mail) are accepted and ignored.
"""

from __future__ import annotations

import argparse
import getpass
import re
import shlex
import sys
import time
from pathlib import Path

from jobx import jobqueue
from jobx import machines as pc
from jobx.common import Trouble, make_home, note
from jobx.jobqueue import Job

VERBS = ("bsub", "bjobs", "bkill", "bpeek", "bhist", "bhosts", "bqueues", "sbatch", "srun", "squeue", "scancel", "sacct", "sinfo")
QUEUE = "shared"
LSF_STATE = {"waiting": "PEND", "running": "RUN", "done": "DONE", "failed": "EXIT", "cancelled": "EXIT", "lost": "UNKWN"}
SLURM_STATE = {"waiting": "PENDING", "running": "RUNNING", "done": "COMPLETED", "failed": "FAILED", "cancelled": "CANCELLED", "lost": "NODE_FAIL"}
SHORT = {"waiting": "PD", "running": "R"}


class Refused(Trouble):
    """An option or a job that jobx can't take."""


class Refuse(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: object, option_string: str | None = None) -> None:
        raise Refused(f"{option_string} is not supported" + (". Submit the jobs in a loop" if option_string in ("-a", "--array") else ""))


class Parser(argparse.ArgumentParser):
    def __init__(self, name: str, about: str) -> None:
        super().__init__(prog=f"jobx {name}", description=about, allow_abbrev=False)

    def ignore(self, *names: str, value: bool = True) -> None:
        for n in names:
            if value:
                self.add_argument(n, dest="ignored", action="append", help=argparse.SUPPRESS)
            else:
                self.add_argument(n, dest="ignored", action="append_const", const=n, help=argparse.SUPPRESS)

    def refuse(self, *names: str) -> None:
        for n in names:
            self.add_argument(n, dest="refused", nargs="?", action=Refuse, help=argparse.SUPPRESS)


def size(text: str) -> str:
    """Memory with a unit; a bare number means MB."""
    got = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?)I?B?", text.strip().upper())
    if not got:
        raise Refused(f"I don't understand the memory size {text}")
    return f"{max(1, round(float(got[1]) * {'K': 1 / 1024, '': 1, 'M': 1, 'G': 1024, 'T': 2**20}[got[2]]))}M"


def cards(text: str) -> bool:
    got = re.search(r"(\d+)(?!.*\d)", re.sub(r"[a-z]+\d+\w*", "", text)) if text != "-" else None
    count = int(got[1]) if got else 1
    if count > 1:
        raise Refused("a job can have one graphics card")
    return count == 1


# ---- bsub ---------------------------------------------------------------------------------

def bsub_parser() -> Parser:
    p = Parser("bsub", "Submit a job, the LSF way. The command may also come from standard input.")
    p.add_argument("-n", type=int, metavar="THREADS")
    p.add_argument("-M", metavar="MEMORY", help="memory limit, such as 8G; a bare number is MB")
    p.add_argument("-R", action="append", default=[], metavar="RES", help='only "rusage[mem=...]" is used')
    p.add_argument("-W", metavar="[H:]MM", help="time limit")
    p.add_argument("-gpu", metavar="SPEC", help='such as "num=1", or -')
    p.add_argument("-J", metavar="NAME")
    p.add_argument("-o", "-oo", dest="o", metavar="FILE", help="write the output here when the job ends; %%J is the job number")
    p.add_argument("-m", metavar="MACHINE", help="one of your machines")
    p.add_argument("-I", "-Is", "-Ip", dest="I", action="store_true", help="run now and show the output")
    p.add_argument("-K", action="store_true", help="wait until the job has ended")
    p.ignore("-q", "-P", "-G", "-u", "-app", "-e", "-eo", "-g", "-L", "-sp")
    p.ignore("-N", "-B", "-x", "-r", "-rn", value=False)
    p.refuse("-w", "-b", "-t", "-E", "-Ep", "-i", "-cwd", "-H", "-f")
    p.add_argument("command", nargs=argparse.REMAINDER)
    return p


def bsub_options(a: argparse.Namespace) -> list[str]:
    out: list[str] = []
    if a.J and re.search(r"\[.*\]$", a.J):
        raise Refused("job arrays are not supported; submit the jobs in a loop")
    needs = [a.M] if a.M else []
    for r in a.R:
        needs += re.findall(r"rusage\[[^\]]*?mem\s*=\s*([\d.]+\s*[KMGTkmgt]?)", r)
    if needs:
        out += ["--mem", max((size(n) for n in needs), key=lambda s: int(s[:-1]))]
    if a.n:
        out += ["--cpus", str(a.n)]
    if a.W:
        got = re.fullmatch(r"(?:(\d+):)?(\d+)(?:/.*)?", a.W)
        if not got:
            raise Refused(f"I don't understand the time limit {a.W}; use minutes or H:MM")
        minutes = int(got[1] or 0) * 60 + int(got[2])
        out += ["--time", f"{minutes // 60}:{minutes % 60:02}:00"]
    if a.gpu and cards(a.gpu):
        out.append("--gpu")
    return out + (["--name", a.J] if a.J else []) + (["--output", a.o] if a.o else []) + (["--on", a.m] if a.m else [])


# ---- sbatch and srun ----------------------------------------------------------------------

def sbatch_parser(name: str) -> Parser:
    p = Parser(name, "Submit a job, the Slurm way." if name == "sbatch" else "Run a job now and show its output, the Slurm way.")
    p.add_argument("--mem", metavar="MEMORY", help="such as 8G; a bare number is MB")
    p.add_argument("--mem-per-cpu", metavar="MEMORY")
    p.add_argument("-c", "--cpus-per-task", type=int, metavar="THREADS")
    p.add_argument("-n", "--ntasks", type=int, metavar="TASKS", help="counts toward the threads; the command still runs once")
    p.add_argument("-N", "--nodes", default="1", help="only 1")
    p.add_argument("-t", "--time", metavar="TIME", help="M, M:S, H:M:S or D-H[:M[:S]]")
    p.add_argument("-G", "--gpus", "--gres", "--gpus-per-node", dest="gpu", metavar="SPEC", help="such as 1 or gpu:1")
    p.add_argument("-J", "--job-name", metavar="NAME")
    p.add_argument("-o", "--output", metavar="FILE", help="write the output here when the job ends; %%j is the job number" if name == "sbatch" else argparse.SUPPRESS)
    p.add_argument("-w", "--nodelist", metavar="MACHINE", help="one of your machines")
    p.ignore("-p", "--partition", "-A", "--account", "-q", "--qos", "--mail-type", "--mail-user", "-e", "--error", "--comment", "-C", "--constraint", "--ntasks-per-node")
    p.ignore("--exclusive", "--requeue", "--no-requeue", "-s", "--oversubscribe", "-u", "--unbuffered", "-l", "--label", "--pty", "-v", "--verbose", "-Q", "--quiet", value=False)
    p.refuse("-a", "--array", "-d", "--dependency", "-b", "--begin", "-D", "--chdir", "-H", "--hold", "-i", "--input", "--export", "--open-mode")
    if name == "sbatch":
        p.add_argument("--wrap", metavar="LINE", help="a shell line instead of a script")
        p.add_argument("--parsable", action="store_true", help="print only the job number")
        p.add_argument("-W", "--wait", action="store_true", help="wait until the job has ended")
    p.add_argument("command", nargs=argparse.REMAINDER)
    return p


def sbatch_options(a: argparse.Namespace) -> list[str]:
    if a.nodes not in ("1", "1-1"):
        raise Refused("a job runs on one machine; --nodes must be 1")
    out: list[str] = []
    cpus = (a.cpus_per_task or 1) * (a.ntasks or 1) if a.cpus_per_task or a.ntasks else 0
    if a.mem:
        out += ["--mem", size(a.mem)]
    elif a.mem_per_cpu:
        out += ["--mem", f"{int(size(a.mem_per_cpu)[:-1]) * (cpus or 2)}M"]
    if cpus:
        out += ["--cpus", str(cpus)]
    if a.gpu and cards(a.gpu):
        out.append("--gpu")
    pairs = (("--time", a.time), ("--name", a.job_name), ("--output", a.output), ("--on", a.nodelist))
    return out + [x for k, v in pairs if v for x in (k, v)]


def directives(text: str) -> list[str]:
    """What #SBATCH and #BSUB lines in a script ask for, as jobx options."""
    out: list[str] = []
    for tag, parser, options in (("SBATCH", sbatch_parser("sbatch"), sbatch_options), ("BSUB", bsub_parser(), bsub_options)):
        words = [w for found in re.findall(rf"(?m)^#{tag}[ \t]+(.+?)[ \t\r]*$", text) for w in shlex.split(found, comments=True)]
        if words:
            a = parser.parse_args(words)
            if a.command:
                raise Refused(f"I don't understand this #{tag} line: {' '.join(a.command)}")
            out += options(a)
    return out


def submit(verb: str, argv: list[str]) -> int:
    from jobx import cli
    a = (bsub_parser() if verb == "bsub" else sbatch_parser(verb)).parse_args(argv)
    command: list[str] = a.command[1:] if a.command[:1] == ["--"] else a.command
    line = False
    if verb == "sbatch" and a.wrap:
        if command:
            raise Refused("give a script or --wrap, not both")
        command, line = [a.wrap], True
    elif not command:
        if verb == "srun" or sys.stdin.isatty():
            raise Refused("say what to run")
        command, line = [sys.stdin.buffer.read().decode("utf-8-sig").replace("\r\n", "\n")], True
        if not command[0].strip():
            raise Refused("standard input was empty")
    elif verb == "sbatch" and not Path(command[0]).is_file():
        raise Refused(f"there is no script {command[0]}; for a command, use --wrap")
    options = (bsub_options if verb == "bsub" else sbatch_options)(a) + (["--line"] if line else [])
    if verb == "srun" or verb == "bsub" and a.I:
        return cli.run([*options, "--", *command])
    say = f"Job <{{}}> is submitted to queue <{QUEUE}>." if verb == "bsub" else "{}" if a.parsable else "Submitted batch job {}"
    last: list[int] = []
    code = cli.run(["--queue", *options, "--", *command], say, last)
    if last and (a.K if verb == "bsub" else a.wait):
        return jobqueue.wait(last)
    return code


# ---- looking and stopping -----------------------------------------------------------------

def table(rows: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(n) for c, n in zip(r, widths)).rstrip())


def numbers(texts: list[str]) -> list[int]:
    out = []
    for t in ",".join(texts).split(","):
        if not t.strip().isdigit():
            raise Refused(f"{t} is not a job number")
        out.append(int(t))
    return out


def chosen(ids: list[int], everything: bool) -> list[Job]:
    every = jobqueue.jobs()
    for n in ids:
        if n not in {j.id for j in every}:
            note(f"there is no job {n}")
    return [j for j in every if (j.id in ids if ids else everything or j.state in ("waiting", "running"))]


def took(j: Job) -> str:
    s = int((j.ended or time.time()) - j.started) if j.started else 0
    return f"{s // 3600}:{s % 3600 // 60:02}:{s % 60:02}"


def exit_code(j: Job) -> str:
    """As Slurm writes it: the code, and the signal that ended it."""
    return "0:15" if j.state == "cancelled" else f"{j.code or (255 if j.state == 'lost' else 0)}:0"


def show(verb: str, argv: list[str]) -> int:
    me, here = getpass.getuser(), next((m.name for m in pc.configured() if m.local), "-")
    p = Parser(verb, "List jobs in the shared queue.")
    if verb in ("bjobs", "bhist"):
        p.add_argument("-a", action="store_true", help="also jobs that have ended")
        p.add_argument("-l", action="store_true", help="all details")
        p.add_argument("-J", metavar="NAME")
        p.ignore("-u", "-q", "-m")
        p.ignore("-w", "-W", value=False)
        p.add_argument("jobs", nargs="*")
        a = p.parse_args(argv)
        found = [j for j in chosen(numbers(a.jobs) if a.jobs else [], a.a or verb == "bhist") if not a.J or j.name == a.J]
        if a.l:
            for j in found:
                stamp = {k: time.strftime("%b %d %H:%M:%S", time.localtime(v)) if v else "-" for k, v in (("Submitted", j.queued), ("Started", j.started), ("Ended", j.ended))}
                facts = {"Job": str(j.id), "Name": j.name, "Status": LSF_STATE[j.state], "Machine": j.machine or "-", "Needs": f"{j.mem} MB, {j.cpus} threads" + (", graphics card" if j.gpu else ""),
                         **stamp, "Exit code": "-" if j.code is None else str(j.code), "Folder": j.folder, "Command": " ".join(j.argv), "Note": j.why, "Output": str(j.log)}
                print("\n".join(f"{k + ':':<11}{v}" for k, v in facts.items()) + "\n")
        elif found:
            table([["JOBID", "USER", "STAT", "QUEUE", "FROM_HOST", "EXEC_HOST", "JOB_NAME", "SUBMIT_TIME"]]
                  + [[str(j.id), me, LSF_STATE[j.state], QUEUE, here, j.machine or "-", j.name, time.strftime("%b %d %H:%M", time.localtime(j.queued))] for j in found])
        else:
            print("No job found" if a.a or verb == "bhist" else "No unfinished job found")
        return 0
    p.add_argument("-j", "--jobs", action="append", default=[], metavar="JOBS")
    p.add_argument("-n", "--name")
    p.ignore("-u", "--user", "-p", "--partition")
    p.ignore("--me", "-l", "--long", "-X", "-a", value=False)
    a = p.parse_args(argv)
    found = [j for j in chosen(numbers(a.jobs) if a.jobs else [], verb == "sacct") if not a.name or j.name == a.name]
    if verb == "sacct":
        table([["JobID", "JobName", "Partition", "NodeList", "AllocCPUS", "State", "ExitCode", "Elapsed"]]
              + [[str(j.id), j.name, QUEUE, j.machine or "None", str(j.cpus), SLURM_STATE[j.state], exit_code(j), took(j)] for j in found])
    else:
        found = [j for j in found if j.state in SHORT]
        table([["JOBID", "PARTITION", "NAME", "USER", "ST", "TIME", "NODES", "NODELIST(REASON)"]]
              + [[str(j.id), QUEUE, j.name, me, SHORT[j.state], took(j), "1", j.machine or f"({j.why or 'just queued'})"] for j in found])
    return 0


def kill(verb: str, argv: list[str]) -> int:
    p = Parser(verb, "Stop jobs, or take them out of the queue.")
    p.add_argument("-J" if verb == "bkill" else "-n", dest="name", metavar="NAME")
    p.add_argument("-u", dest="user", metavar="USER", help="all jobs")
    p.ignore("-r", "-f", value=False)
    p.add_argument("jobs", nargs="*", help="job numbers" + ("; 0 means all" if verb == "bkill" else ""))
    a = p.parse_args(argv)
    if a.user and a.user not in ("all", getpass.getuser()):
        raise Refused(f"there are no jobs of {a.user}")
    ids = numbers(a.jobs) if a.jobs else []
    everything = verb == "bkill" and ids == [0]
    if not ids and not a.name and not a.user:
        raise Refused("say which jobs")
    if a.name or a.user or everything:
        # Each thing that is given narrows the choice, as in Slurm: "-u me 7" is job 7, not all of my jobs.
        ids = [j.id for j in chosen([], False) if (not a.name or j.name == a.name) and (not ids or everything or j.id in ids)]
        if not ids:
            print("No matching job found")
            return 0
    return jobqueue.cancel(ids)


def peek(argv: list[str]) -> int:
    p = Parser("bpeek", "Show what a job has printed so far.")
    p.add_argument("-f", action="store_true", help="keep following until the job ends")
    p.add_argument("job", nargs="?", help="default: the newest job")
    a = p.parse_args(argv)
    every = jobqueue.jobs()
    job = jobqueue.load(numbers([a.job])[0]) if a.job else every[-1] if every else None
    if not job:
        raise Refused("there is no such job")
    at = 0
    while True:
        now = jobqueue.load(job.id) or job  # before the output is read, so that nothing is missed
        data = job.log.read_bytes() if job.log.exists() else b""
        sys.stdout.buffer.write(data[at:])
        sys.stdout.buffer.flush()
        at = len(data)
        if not a.f or now.state not in ("waiting", "running"):
            return 0
        time.sleep(1)


def machines(verb: str, argv: list[str]) -> int:
    p = Parser(verb, "Show the machines." if verb != "bqueues" else "Show the queue.")
    p.ignore("-w", "-l", "-N", "-a", value=False)
    p.parse_args(argv)
    if verb == "bqueues":
        live = chosen([], False)
        run = sum(j.state == "running" for j in live)
        table([["QUEUE_NAME", "PRIO", "STATUS", "MAX", "NJOBS", "PEND", "RUN", "SUSP"], [QUEUE, "1", "Open:Active", "-", str(len(live)), str(len(live) - run), str(run), "0"]])
        return 0
    every = pc.machines()
    pc.look(every)
    if verb == "bhosts":
        rows = [["HOST_NAME", "STATUS", "MAX", "USED", "MEM_MAX", "MEM_USED", "GPU_USED"]]
        for m in every:
            full = m.held_threads >= m.threads or m.held_memory >= m.memory
            rows.append([m.name, "unavail" if m.off else "closed_Full" if full else "ok", str(m.threads), str(m.held_threads), f"{m.memory / 1024:.0f}G", f"{m.held_memory / 1024:.1f}G", f"{m.held_cards}/{m.gpus}"])
    else:
        rows = [["PARTITION", "AVAIL", "NODES", "STATE", "NODELIST", "CPUS(A/T)", "MEMORY(A/T)"]]
        for m in every:
            state = "down" if m.off else "idle" if not m.held_threads else "alloc" if m.held_threads >= m.threads else "mix"
            rows.append([QUEUE + "*", "up", "1", state, m.name, f"{m.held_threads}/{m.threads}", f"{m.held_memory / 1024:.1f}G/{m.memory / 1024:.0f}G"])
    table(rows)
    return 0


def main(verb: str, argv: list[str]) -> int:
    make_home()
    jobqueue.wake()
    try:
        if verb in ("bsub", "sbatch", "srun"):
            return submit(verb, argv)
        if verb in ("bkill", "scancel"):
            return kill(verb, argv)
        if verb in ("bhosts", "sinfo", "bqueues"):
            return machines(verb, argv)
        return peek(argv) if verb == "bpeek" else show(verb, argv)
    except Refused as e:
        note(str(e))
        return 2
    except KeyboardInterrupt:
        return 130
