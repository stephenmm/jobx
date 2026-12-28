"""Tests for the settings, the choice of a machine, and what a script needs. No Slurm needed."""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from jobx import cli, jobqueue, machines, needs, remote, setup
from jobx.common import Trouble, megabytes
from jobx.machines import Machine

WSL = "Ubuntu"


def here(**change: object) -> Machine:
    values: dict[str, object] = {"name": "desk", "memory": 12288, "threads": 20, "gpus": 1, "wsl": WSL, "all_threads": 24, "per_core": 2, "free": 20000, "total": 24000}
    return Machine(**{**values, **change})  # type: ignore[arg-type]  # a dict of mixed values


def there(**change: object) -> Machine:
    return here(**{"name": "server", "memory": 16384, "threads": 6, "ssh": "server", "wsl": "", "all_threads": 8, **change})


# ---- settings -----------------------------------------------------------------------------

def test_settings_survive_a_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machines, "CONFIG", tmp_path / "config.toml")
    monkeypatch.setattr(machines, "make_home", lambda: None)
    machines.save([here(), there(ssh='-p 2222 -F "a b" me@server')])
    got = machines.configured()
    assert [(m.name, m.memory, m.threads, m.gpus, m.ssh, m.wsl) for m in got] == [("desk", 12288, 20, 1, "", WSL), ("server", 16384, 6, 1, '-p 2222 -F "a b" me@server', "")]


@pytest.mark.parametrize("text", [
    "[machines.a]\nmemory = \"8G\"\nssh = \"x\"",  # no threads
    "[machines.a]\nmemory = \"lots\"\nthreads = 4\nssh = \"x\"",
    "[machines.a]\nmemory = \"8G\"\nthreads = 4\nssh = \"x\"\ncolour = 1",
    "[machines.\"two words\"]\nmemory = \"8G\"\nthreads = 4\nssh = \"x\"",
    "[machines.a]\nmemory = \"8G\"\nthreads = 4\nssh = \"x\"\nwsl = \"U; reboot\"",
    "[machines.a]\nmemory = \"8G\"\nthreads = 4\nwsl = \"U\"\n[machines.b]\nmemory = \"8G\"\nthreads = 4\nwsl = \"U\"",
    "machines = 3", "not toml",
])
def test_bad_settings_are_refused(text: str) -> None:
    with pytest.raises(Trouble):
        machines.parse(text)


@pytest.mark.parametrize("host, name", [("me@Big-Server.example.com", "big-server"), ("192.168.1.20", "m-192-168-1-20"), ("me@10.0.0.7", "m-10-0-0-7"), ("desktop", "desktop")])
def test_names_from_hosts(host: str, name: str) -> None:
    assert setup.plain(host) == name


def test_memory_sizes() -> None:
    assert [megabytes(x) for x in ("500M", "8G", "1.5gb", "1T")] == [500, 8192, 1536, 2**20]
    with pytest.raises(Trouble):
        megabytes("8")


# ---- what Slurm says ----------------------------------------------------------------------

def test_the_queue_is_added_up() -> None:
    m = here()
    machines.take_queue(m, "RUNNING|cpu=4,mem=8G,node=1,billing=4|gres/gpu:1|N/A|\nPENDING|N/A|gres/gpu:1|N/A|\nRUNNING|cpu=2,mem=512M,node=1|N/A|N/A|\nCOMPLETED|cpu=9,mem=9G|\n")
    assert (m.held_threads, m.held_memory, m.held_cards, m.waiting) == (6, 8704, 1, 1)


@pytest.mark.parametrize("fields, cards", [
    ("cpu=2,mem=1G|gres/gpu:1|N/A", 1), ("cpu=2,mem=1G|gres:gpu:1|N/A", 1), ("cpu=2,mem=1G|gres:gpu|N/A", 1), ("cpu=2,mem=1G|N/A|gres/gpu:2", 2),
    ("cpu=2,mem=1G,gres/gpu=2|gres/gpu:2|N/A", 2), ("cpu=2,mem=1G,gres/gpu:a100=2|gres/gpu:a100:2|N/A", 2),
    ("cpu=2,mem=1G|gres/shard:4|N/A", 0), ("cpu=2,mem=1G|N/A|N/A", 0),
])
def test_cards_in_use(fields: str, cards: int) -> None:
    m = here()
    machines.take_queue(m, f"RUNNING|{fields}|\n")
    assert m.held_cards == cards


def test_the_freest_card_counts() -> None:
    m = here(gpus=2)
    machines.take_gpu(m, "90, 8000, 10000\n5, 100, 10000\n")
    assert m.card == (0.05, 0.01)


# ---- the choice ---------------------------------------------------------------------------

def pick(*some: Machine, mem: int = 4096, cpus: int = 2, gpu: bool = False) -> str:
    got, _ = machines.choose(list(some), mem, cpus, gpu)
    return got.name if got else ""


def test_when_it_is_close_this_machine_stays_free() -> None:
    assert pick(here(), there()) == "server"
    assert pick(here(), there(cpu_busy=4)) == "desk"


def test_a_machine_that_can_start_now_wins() -> None:
    assert pick(here(), there(held_memory=14000)) == "desk"
    assert pick(here(free=2000), there()) == "server"
    assert pick(here(), there(held_cards=1), gpu=True) == "desk"
    assert pick(here(), there(off="no connection")) == "desk"


def test_when_all_are_full_the_shorter_line_wins() -> None:
    assert pick(here(held_memory=12288, waiting=3), there(held_memory=16384, waiting=1)) == "server"


def test_no_machine_left() -> None:
    assert pick(here(no=["x"]), there(no=["y"])) == ""


def test_whole_cores_are_counted() -> None:
    assert machines.on_paper(there(held_threads=4), 1024, 2, False) == []
    assert machines.on_paper(there(held_threads=4), 1024, 3, False)


def test_what_can_never_be_free() -> None:
    m = here(total=8192, free=7000)
    assert machines.never(m, 8192) and not machines.never(m, 7000)


def test_memory_of_other_programs_counts() -> None:
    m = here(free=5000)
    assert not machines.on_paper(m, 8192, 2, False) and machines.in_reality(m, 8192, False)
    assert not machines.in_reality(m, 2048, False)


# ---- what a script needs ------------------------------------------------------------------

@pytest.mark.parametrize("text, reason", [
    ("import json\nprint(1)\n", ""),
    ("import winreg\n", "Windows-only"),
    ("import tkinter\n", "window"),
    ("import numpy\n", "not listed"),
    ("open('C:\\\\data\\\\x')\n", "Windows paths"),
    ("open('/home/me/data/x')\n", "outside this folder"),
    ("#!/usr/bin/env python3\nprint('https://example.com/home/me/x')\n", ""),
])
def test_why_a_script_must_stay_here(tmp_path: Path, text: str, reason: str) -> None:
    script = tmp_path / "s.py"
    script.write_text(text)
    why = "; ".join(needs.remote_objections(script, [], tmp_path.resolve()))
    assert reason in why if reason else not why


def test_modules_are_found_through_own_files(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("from pkg import b\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/__init__.py").write_text("")
    (tmp_path / "pkg/b.py").write_text("import numpy\nfrom . import c\n")
    (tmp_path / "pkg/c.py").write_text("import scipy.stats\n")
    assert needs.modules(tmp_path / "a.py", tmp_path)[0] == {"numpy", "scipy"}


def test_too_much_for_a_machine(tmp_path: Path) -> None:
    (tmp_path / "s.py").write_text("print(1)\n")
    no = needs.objections([here(), there(gpus=0)], tmp_path / "s.py", "", ["s.py"], tmp_path.resolve(), 14000, 8, True)
    assert "12 GB" in no["desk"][0] and len(no["server"]) == 2


def test_secrets_and_ignored_files_stay_here(tmp_path: Path) -> None:
    for name in ("a.py", ".env", "server.key", "big.bin", ".env.example"):
        (tmp_path / name).write_text("x")
    (tmp_path / ".gitignore").write_text("*.bin\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    send, held = remote.pick(tmp_path)
    assert {p.name for p in send} == {"a.py", ".gitignore", ".env.example"} and {p.name for p in held} == {".env", "server.key"}


def test_results_can_not_leave_their_folder(tmp_path: Path) -> None:
    top = tmp_path.resolve()
    assert remote.place_for(top, "a/b.txt") == top / "a/b.txt"
    assert remote.place_for(top, "../b.txt") is None and remote.place_for(top, "/etc/passwd") is None


def test_results_do_not_overwrite_what_changed_here(tmp_path: Path) -> None:
    into, top = tmp_path.resolve() / "into", tmp_path.resolve() / "top"
    into.mkdir()
    top.mkdir()
    for name in ("same.txt", "changed.txt"):
        (top / name).write_text("old")
        (into / name).write_text("new result")
    (into / "fresh.txt").write_text("new result")
    before = {n: remote.stamp(top / n) for n in ("same.txt", "changed.txt")}
    (top / "changed.txt").write_text("edited meanwhile")
    (into / "not from the job.txt").write_text("mine")
    remote.put_back(into, [into / n for n in ("same.txt", "changed.txt", "fresh.txt")], top, before, "x")
    assert (into / "not from the job.txt").exists() and not (top / "not from the job.txt").exists()
    assert (top / "same.txt").read_text() == (top / "fresh.txt").read_text() == "new result"
    assert (top / "changed.txt").read_text() == "edited meanwhile" and (into / "changed.txt").exists()


def test_the_command_on_another_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text("import numpy\n")
    top = tmp_path.resolve()
    assert needs.remote_command(Path("s.py"), "", ["s.py", "a b"], top) == "python3 s.py 'a b'"
    (tmp_path / "requirements.txt").write_text("numpy\n")
    assert needs.remote_command(Path("s.py"), "", ["s.py"], top).startswith("uv run -q --no-project ")
    assert needs.remote_command(None, "a | b", [], top) == "a | b"
    assert needs.remote_command(None, "", ["python", "-V"], top) == "python3 -V"
    assert needs.remote_command(None, "", ["./my tool"], top) == "'./my tool'"


def test_a_quoted_line_and_a_script_are_told_apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text("")
    p = cli.parser()
    assert cli.understand(p, ["python", "s.py", "x"], False) == (Path("s.py"), "", ["s.py", "x"])
    assert cli.understand(p, ["s.py x"], False) == (Path("s.py"), "", ["s.py", "x"])
    assert cli.understand(p, ["echo a && echo b"], False)[1] == "echo a && echo b"
    assert cli.understand(p, ["no-such-builtin hello"], False)[1] == "no-such-builtin hello"
    assert cli.understand(p, ["/opt/special/python3", "s.py"], False)[2][0] == "/opt/special/python3" if Path("/opt/special/python3").exists() else True
    with pytest.raises(SystemExit):
        cli.understand(p, ["missing.py"], False)


@pytest.mark.parametrize("text", [remote.THERE, remote.BOOT])
def test_what_is_sent_to_other_machines_is_valid_there(text: str) -> None:
    ast.parse(text, feature_version=(3, 10))


def test_a_typing_mistake_sends_nothing_away(tmp_path: Path) -> None:
    no = needs.objections([here(), there()], None, "", ["lsit"], tmp_path, 1024, 2, False)
    assert no["desk"] and no["server"]
    assert not needs.objections([there()], None, "", ["git", "status"], tmp_path, 1024, 2, False)["server"]


def link(where: Path, to: Path) -> None:
    try:
        where.symlink_to(to, target_is_directory=to.is_dir())
    except OSError:
        pytest.skip("this Windows account can't make links")


def test_a_link_can_not_smuggle_a_file_out(tmp_path: Path) -> None:
    top = tmp_path.resolve() / "project"
    top.mkdir()
    (tmp_path / "private").write_text("key")
    (top / "a.txt").write_text("x")
    link(top / "input.dat", tmp_path / "private")
    link(top / "same.txt", top / "a.txt")
    send, held = remote.pick(top)
    assert {p.name for p in send} == {"a.txt", "same.txt"} and [p.name for p in held] == ["input.dat"]


def test_links_can_not_redirect_results(tmp_path: Path) -> None:
    top, other = tmp_path.resolve() / "project", tmp_path.resolve() / "other"
    top.mkdir()
    other.mkdir()
    into = remote.results_folder(top, "server-1-a")
    assert remote.results_folder(top, "server-1-a") != into  # never on top of earlier results
    (into / "out").mkdir()
    (into / "out/r.txt").write_text("result")
    link(top / "out", other)
    remote.put_back(into, [into / "out/r.txt"], top, {}, "x")
    assert not list(other.iterdir()) and (into / "out/r.txt").exists()
    third = tmp_path.resolve() / "third"
    (third / "jobx-results").mkdir(parents=True)
    link(third / "jobx-results/.gitignore", other / ".gitignore")
    remote.results_folder(third, "server-3-c")
    assert not list(other.iterdir())
    second = tmp_path.resolve() / "second"
    second.mkdir()
    link(second / "jobx-results", other)
    with pytest.raises(Trouble):
        remote.results_folder(second, "server-2-b")


def test_a_broken_repository_sends_nothing(tmp_path: Path) -> None:
    (tmp_path / ".git").write_text("gitdir: /nowhere")
    (tmp_path / "a.py").write_text("x")
    with pytest.raises(Trouble):
        remote.pick(tmp_path.resolve())


def test_a_chosen_machine_still_has_limits(tmp_path: Path) -> None:
    script = tmp_path / "s.py"
    script.write_text("import winreg\n")
    def no(mem: int) -> list[str]:
        return needs.objections([here(), there()], script, "", ["s.py"], tmp_path.resolve(), mem, 2, False, "server")["server"]
    assert not no(1024) and no(99999)


def test_queued_jobs_get_no_secrets_and_no_job_markers() -> None:
    env = {"PATH": "p", "HOME": "h", "LC_ALL": "C", "API_KEY": "secret", "JOBX_JOB": "7", "SLURM_JOB_ID": "7"}
    assert jobqueue.clean(env) == {"PATH": "p", "HOME": "h", "LC_ALL": "C"}


def test_a_link_can_not_smuggle_an_ignored_file_out(tmp_path: Path) -> None:
    top = tmp_path.resolve()
    (top / "private").mkdir()
    (top / "private/token.txt").write_text("secret")
    (top / ".gitignore").write_text("private/\n")
    link(top / "input.dat", top / "private/token.txt")
    subprocess.run(["git", "init", "-q", str(top)], check=True)
    send, held = remote.pick(top)
    assert [p.name for p in send] == [".gitignore"] and [p.name for p in held] == ["input.dat"]


@pytest.mark.parametrize("text, args, stays", [
    ("def build(): print('no data here')\n", [], False),
    ("open('data/x.csv')\n", [], True),
    ("import os\nos.listdir('data')\n", [], True),
    ("import sys\nopen(sys.argv[1])\n", ["data/x.csv"], True),
    ("print(1)\n", ["--mode", "database"], False),
])
def test_use_of_ignored_folders(tmp_path: Path, text: str, args: list[str], stays: bool) -> None:
    for name in ("data", "build"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.csv").write_text("1")
    (tmp_path / ".gitignore").write_text("data/\nbuild/\n")
    (tmp_path / "s.py").write_text(text)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert bool(needs.remote_objections(tmp_path / "s.py", args, tmp_path.resolve())) == stays


@pytest.mark.parametrize("line, stays", [("make -j4 && ./run-tests", False), ("powershell -c dir", True), ("type C:\\\\x.txt | more", True), ("notepad.exe x", True), ("cat /home/me/x | wc", True)])
def test_windows_lines_stay_here(line: str, stays: bool) -> None:
    assert bool(needs.line_objections(line)) == stays


@pytest.mark.parametrize("ssh, name", [("server", "server"), ("me@server.example.com -p 2222", "server"), ("-p 2222 -4 server", "server"), ("-p2222 server", "server")])
def test_the_host_among_ssh_options(ssh: str, name: str) -> None:
    assert setup.plain(setup.host(ssh)) == name


def test_a_job_whose_folder_is_gone_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobqueue, "HOME", tmp_path)
    monkeypatch.setattr(jobqueue, "configured", lambda: [here(total=32000, free=30000)])
    monkeypatch.setattr(jobqueue, "look", lambda every: None)
    jobqueue.Job(1, "x", str(tmp_path / "gone"), ["x"], 1024, 1, False, [here().name]).save()
    assert jobqueue.hand_out()
    job = jobqueue.load(1)
    assert job and job.state == "failed" and "could not start" in job.text() and not jobqueue.hand_out()


def test_only_files_inside_the_folder_are_unpacked(tmp_path: Path) -> None:
    def send(change: str) -> str:
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as tar:
            item = tarfile.TarInfo("../../evil" if change == "path" else "x")
            if change == "link":
                item.type, item.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(item, io.BytesIO())
        ask = {"do": "submit", "name": "x", "mem": 1, "cpus": 1, "time": "1", "gpu": False, "count": 1, "command": "true"}
        got = subprocess.run([sys.executable, "-I", "-c", remote.BOOT], env={**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PATH": ""}, capture_output=True,
                             input=base64.b64encode(remote.THERE.encode()) + b"\n" + base64.b64encode(json.dumps(ask).encode()) + b"\n" + data.getvalue())
        return got.stdout.decode()
    assert "does not belong" in send("path") and "does not belong" in send("link")
    assert "sbatch is not installed" in send("")  # so that one was unpacked
    assert not (tmp_path / "evil").exists() and not (tmp_path / "jobx-jobs/evil").exists()


def test_home_is_too_broad_to_send(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(Trouble, match="too broad"):
        remote.pick(tmp_path.resolve())
