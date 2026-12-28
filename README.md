# jobx

Run heavy jobs on whichever of your own machines has room, with limits that are enforced.

```console
$ jobx --mem 8G --cpus 4 bake.py --quality high
[jobx] bake.py (8G, 4 threads) -> server: the least loaded
[jobx] sending 12 files, 340 KB
[server] job 41 is running
...
[server] put 3 files in /home/me/scene
```

It was made for a desktop PC that kept freezing because several AI coding sessions each started a render, a training run or a
large test suite at the same moment. [Slurm](https://slurm.schedmd.com/), the job scheduler of supercomputers, solves that, but
it doesn't run Windows programs and it is a lot to learn for one or two PCs. jobx puts a small command in front of it:

- **It waits for room.** A job starts when no other job holds what it needs *and* the memory is really free, whatever else is open.
- **It enforces the limits.** A job that uses more memory than it asked for is stopped, instead of your whole machine.
- **It picks the machine.** If you have more than one, jobx sends the folder along and puts the results back.
- **It works for Windows programs too**, not only for what runs in WSL.
- **It makes AI coding tools behave.** An optional check refuses heavy commands that an AI starts without jobx.

There are no accounts, servers or databases, and jobx itself needs nothing but Python.

> **Status:** young. It has been tested on Windows 11 with Slurm in WSL (Ubuntu 26.04), and on clean Ubuntu 24.04 and Debian 12
> systems. It should work from a Mac to other machines, but nobody has tried.

## Is it for you?

| You have | It works like this |
|---|---|
| A Windows 11 PC | Slurm runs in WSL and keeps the queue. Programs you start on that PC run in Windows, which enforces the limits |
| A Linux machine | Slurm runs your jobs directly |
| Several of these | jobx picks one for each job and copies the files over SSH |
| A laptop and a server | Only the server needs Slurm |

It is **not** for a shared cluster. jobx expects each machine to have a small Slurm of its own, and one person or family using it.

## Install

### 1. Install jobx

With [uv](https://docs.astral.sh/uv/getting-started/installation/), which also gets the right Python (3.12 or later):

```
uv tool install git+https://github.com/stephenmm/jobx
```

Or: `pipx install git+https://github.com/stephenmm/jobx`.

**Don't use `pip install jobx`:** the jobx on PyPI is a different program by somebody else.

### 2. Install Slurm

Do this on each machine that will run jobs; on Windows, inside WSL. Skip it if the machine has a Slurm of its own already.
It needs Ubuntu 24.04 or later, or Debian 12 or later.

```
curl -fsSLO https://raw.githubusercontent.com/stephenmm/jobx/main/slurm/install.sh
less install.sh                                       # it runs as root, so have a look
sudo bash install.sh --memory 12G --threads 12        # what jobs may use; without options: about 3/4 of the machine
```

**On Windows**, get WSL first if you don't have it: `wsl --install -d Ubuntu-24.04`. If that Windows machine will take jobs *from
your other machines*, also keep its WSL running, because WSL shuts down when nobody uses it and takes the jobs with it. For
example, let Task Scheduler start this at login: `wsl.exe -d Ubuntu-24.04 --exec sleep infinity`.

**If others can reach the machine** (a rented server, an office or campus network), close ports 6817 and 6818 in its firewall.
Slurm only takes orders signed with that machine's own key, but its worker runs as root and listens on all networks.

### 3. Tell jobx about your machines

```
jobx setup                                            # this machine
jobx setup --ssh server                               # another one; "ssh server" must work without a password
jobx setup --ssh gamingpc --wsl Ubuntu-24.04          # another one that runs Windows, with Slurm in WSL
jobx machines                                         # check
jobx --on server "echo hello"                         # try one, in a small folder: a job elsewhere gets a copy of the folder
```

To send jobs *to* a Windows PC, turn on its [OpenSSH Server](https://learn.microsoft.com/windows-server/administration/openssh/openssh_install_firstuse)
and set up a key. Such jobs run in its WSL, so on Linux: only a jobx on that PC itself can start Windows programs there. Install
uv in that WSL if your scripts need Python packages.

The settings are in `~/.jobx/config.toml`, where you can also lower what jobs may use.

## Use

```
jobx --mem 8G --cpus 4 bake.py --quality high         run a script; show its output
jobx --gpu --time 6:00:00 train.py                    needs the graphics card, for up to 6 hours
jobx --mem 6G ffmpeg -i in.mov out.mp4                a program
jobx --mem 4G "make -j4 && ./run-tests"               a shell line
jobx --where bake.py                                  only show which machine it would take, why, and which files it would send
jobx --on server bake.py                              choose the machine yourself
jobx --now bake.py                                    don't wait for memory that your other programs hold

jobx --queue --mem 8G bake.py                         put it in the queue and return at once; prints a job number
jobx list                                             the queue
jobx log 7                                            what job 7 printed so far
jobx wait 7 8                                         wait for jobs; the exit code is not 0 if one failed
jobx cancel 7
```

Without options a job gets 4 GB, 2 threads and 2 hours. A script can say what it needs in a comment near the top:

```python
# job: --mem 8G --cpus 4 --gpu
```

If you know LSF or Slurm, use the names you know: `jobx bsub`, `bjobs`, `bkill`, `bpeek`, `bhist`, `bhosts`, `bqueues`, and
`jobx sbatch`, `srun`, `squeue`, `scancel`, `sacct`, `sinfo`. `#SBATCH` and `#BSUB` lines in scripts work as well. They know the
common options, not all of them. Job arrays and dependencies are refused; options that make no difference here, such as a
partition or an account, are ignored.

### When a job goes to another machine

- **jobx copies this folder there**, up to 500 MB, except what Git ignores, links that lead out of the folder, and files that look
  like secrets (`.env`, `*.pem`, `*.key` and so on). `jobx --where` lists what would be sent. Don't rely on the secrets rule alone:
  it only knows common names.
- **New and changed files come back** into the folder if the job succeeds. A file that you changed meanwhile is never overwritten;
  the job's version is then in `jobx-results/`. If the job fails, everything it made is there. So is what it printed.
- **Python packages** are installed with uv, if they are in `requirements.txt`, `pyproject.toml` or the script's own
  [inline list](https://docs.astral.sh/uv/guides/scripts/). That machine needs uv too.
- **The files stay there** in `~/jobx-jobs` until you remove them: `jobx at server list`, `jobx at server rm 41`.
- jobx reads the script to see whether it can run elsewhere: Windows-only modules, windows on the screen, paths outside the folder.
  It guesses, so it can be wrong; `--on` overrules it.

### Good to know

- **Queued jobs use the files as they are when they start**, so don't edit them while a job waits. They get `PATH`, `VIRTUAL_ENV`
  and `PYTHONPATH` from your shell, and basics such as `HOME`. Other variables, such as API keys, are not passed on.
- **On Windows, memory means committed memory**, which can be higher than what Task Manager shows. If a job is stopped too early,
  ask for more.
- **In WSL, `jobx` and `jobx.exe` are two installations.** `jobx.exe`, the one of Windows, also works from WSL and runs Windows
  programs. For Linux programs in WSL, install jobx there as well. Both use the same Slurm, so they take each other into account.
- **Graphics memory is not limited.** Jobs with `--gpu` take turns instead: one job per card.
- Only programs started with jobx (or Slurm) are limited. It can't stop anything else from filling your memory.

## Make AI coding tools use it

```
jobx guard install
```

This adds a hook to Claude Code. For other tools, name them: `jobx guard install codex gemini antigravity`. Before each shell
command, a small script checks for renders, training, video encoding, large builds and test suites, or many processes at once. If
such a command was not started with jobx, it is refused, and the AI is told what to run instead. Your settings files are backed up
first, and `jobx guard remove` takes the hook out again.

Try it: `jobx guard check "blender -b scene.blend -a"`.

- It is a reminder for a cooperative AI, **not a security boundary**.
- It has been tried for real in Claude Code. For the other three it follows their documented formats, but it is untested in live use.
- Also give the AI the rules in [docs/ai-instructions.md](docs/ai-instructions.md), so that it knows jobx before it is refused.

## Uninstall

```
jobx guard remove
uv tool uninstall jobx
```

Then delete `~/.jobx`, and `~/jobx-jobs` on the other machines (your results may be in there). To remove Slurm, see the top of
[slurm/install.sh](slurm/install.sh).

## Development

```
uv run mypy
uv run pytest -q                                      quick tests; no Slurm needed
JOBX_TEST_REAL=1 uv run pytest -q tests/test_real.py  small real jobs on every machine in your settings
```

| File | What it does |
|---|---|
| `cli.py`, `names.py` | the commands, and their LSF and Slurm names |
| `machines.py` | the settings, how busy each machine is, and the choice |
| `needs.py` | what a script needs and where it can't run |
| `jobqueue.py` | the queue and its background process |
| `windows.py`, `linux.py`, `remote.py` | run a job in Windows, in Linux, over SSH |
| `guard.py`, `guard_setup.py` | the check for AI tools |

## License

[MIT](LICENSE)
