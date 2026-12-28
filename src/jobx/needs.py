"""What a script needs, which machines can never run it, and the command that starts it."""

from __future__ import annotations

import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from jobx.common import HIDDEN, Trouble, amount
from jobx.machines import Machine
from jobx.remote import SKIP_DIRS

WINDOWS_ONLY = {"winreg", "msvcrt", "winsound", "_winapi", "pythoncom", "pywintypes", "comtypes", "wmi", "pywinauto"}
WINDOW = {"tkinter", "turtle", "pygame", "pyglet", "glfw", "arcade", "PyQt5", "PyQt6", "PySide2", "PySide6", "wx", "kivy", "moderngl_window", "pyautogui"}
WINDOWS_KINDS = (".ps1", ".bat", ".cmd", ".exe")
INLINE = re.compile(r"(?m)^# /// script\s*$")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def modules(script: Path, top: Path) -> tuple[set[str], str]:
    """Every outside module the script imports, directly or through its own files, and all that source text."""
    todo, seen, outside, text = [script], set[Path](), set[str](), []
    while todo:
        path = todo.pop().resolve()
        if path in seen or len(seen) > 400:
            continue
        seen.add(path)
        source = read(path)
        text.append(source)
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            base = [path.parent, script.resolve().parent, top]
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = [path.parents[min(node.level, len(path.parents)) - 1]]
                stem = node.module or ""
                names = [stem] if stem and not node.level else []
                names += [f"{stem}.{a.name}".strip(".") for a in node.names if a.name != "*"]
            for name in names:
                parts, found = name.split("."), False
                for b in base:
                    for n in range(len(parts), 0, -1):
                        for hit in (b.joinpath(*parts[:n]).with_suffix(".py"), b.joinpath(*parts[:n], "__init__.py")):
                            if hit.is_file():
                                todo.append(hit)
                                found = True
                    if found:
                        break
                if not found and not (isinstance(node, ast.ImportFrom) and node.level):
                    outside.add(parts[0])
    return outside, "\n".join(text)


def declared(script: Path, top: Path) -> str:
    """How the script's packages can be installed on another machine: inline, project, requirements or nothing."""
    if INLINE.search(read(script)):
        return "inline"
    if (top / "pyproject.toml").is_file():
        try:
            if "project" in tomllib.loads(read(top / "pyproject.toml")):
                return "project"
        except tomllib.TOMLDecodeError:
            pass
    return "requirements" if (top / "requirements.txt").is_file() else ""


def ignored(top: Path) -> list[str]:
    got = subprocess.run(["git", "-C", str(top), "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"], capture_output=True, creationflags=HIDDEN) if shutil.which("git") else None
    names = [n.rstrip("/") for n in got.stdout.decode(errors="replace").split("\0") if n] if got and not got.returncode else []
    return [n for n in names if not SKIP_DIRS & set(Path(n).parts) and not n.endswith(".pyc")]


def kind_of(script: Path) -> str:
    """The script's type: its extension, or else what its first line says."""
    kind = script.suffix.lower()
    if kind in (".py", ".sh", *WINDOWS_KINDS):
        return kind
    try:
        with script.open("rb") as f:
            first = f.readline(200)
    except OSError:
        return kind
    return ".py" if first.startswith(b"#!") and b"python" in first else ".sh" if re.match(rb"#!.*\b(ba|da|z)?sh\b", first) else kind


def mentions(name: str, text: str, args: list[str], python: bool) -> bool:
    """Whether a script seems to use this file or folder. In Python, only between quotes or slashes: build() is no folder."""
    n = re.escape(name)
    found = rf"[\"'/\\]{n}[\"'/\\]" if python and "." not in name else rf"(?<![\w.-]){n}(?![\w-])"
    return bool(re.search(found, text)) or any(name in re.split(r"[\\/=]", a) for a in args)


# ---- which machines can never run it ------------------------------------------------------

def outside_paths(text: str) -> list[str]:
    why = []
    if re.search(r"(?i)(?<![a-z])[a-z]:(\\|/(?!/))", text):
        why.append("it uses Windows paths such as C:\\")
    if found := re.search(r"(?<![\w.~:/$}-])/(?:home|Users|mnt|media)/\w[\w./-]*", "\n".join(x for x in text.splitlines() if not x.startswith("#!"))):
        why.append(f"it uses files outside this folder: {found[0]}")
    return why


def line_objections(line: str) -> list[str]:
    """The same for a shell line."""
    calls = ["it calls Windows directly"] if re.search(r"(?i)\b(powershell|pwsh|cmd(\.exe)? /c|\w+\.(exe|bat|cmd|ps1))\b", line) else []
    return calls + outside_paths(line)


def remote_objections(script: Path, args: list[str], top: Path) -> list[str]:
    """Why this script can't run on another machine (Linux, with only this folder), as far as its text tells."""
    why: list[str] = []
    kind = kind_of(script)
    if kind not in (".py", ".sh"):
        return ["it is a Windows program" if kind in WINDOWS_KINDS else "I can't tell whether it would run there"]
    if not script.resolve().is_relative_to(top):
        return ["the script is outside this folder, and only this folder is sent"]
    outside, text = modules(script, top) if kind == ".py" else (set[str](), read(script))
    if kind == ".py":
        if bad := sorted(outside & WINDOWS_ONLY | {m for m in outside if m.startswith("win32")}):
            why.append(f"it uses Windows-only modules: {', '.join(bad)}")
        if re.search(r"ctypes\.(windll|WinDLL|oledll)|os\.startfile|powershell|cmd\.exe", text):
            why.append("it calls Windows directly")
        if bad := sorted(outside & WINDOW):
            why.append(f"it may open a window: {', '.join(bad)}")
        packages = sorted(outside - set(sys.stdlib_module_names) - WINDOWS_ONLY - WINDOW)
        if packages and not declared(script, top):
            why.append(f"it needs packages that are not listed in a requirements.txt or pyproject.toml: {', '.join(packages[:5])}")
    why += outside_paths("\n".join([text, *args]))
    names = [n for n in ignored(top) if len(Path(n).name) > 2 and mentions(Path(n).name, text, args, kind == ".py")]
    if names:
        why.append(f"it uses files that Git ignores, which are not sent: {', '.join(names[:3])}")
    return why


def local_objections(script: Path | None, line: str, command: list[str], alone: bool) -> list[str]:
    """Why it can't run on this machine."""
    kind = kind_of(script) if script else ""
    if sys.platform == "win32":
        if not alone and (kind == ".sh" or line):
            return ["shell scripts and shell lines run on Linux"]
    elif kind in WINDOWS_KINDS or not line and (shutil.which(command[0]) or "").lower().endswith(".exe"):
        return ["it is a Windows program; from WSL, use jobx.exe, the jobx of Windows"]
    if not script and not line and not shutil.which(command[0]):
        return [f"it has no program called {command[0]}"]
    return []


def objections(every: list[Machine], script: Path | None, line: str, command: list[str], top: Path, mem: int, cpus: int, gpu: bool,
               chosen: str = "") -> dict[str, list[str]]:
    """Why each machine could never run this job. For a machine that the user chose, only what is certain counts."""
    no: dict[str, list[str]] = {}
    here = any(m.local for m in every)
    for m in every:
        why = [f"it offers at most {amount(m.memory)}"] * (mem > m.memory) + [f"it offers at most {m.threads} threads"] * (cpus > m.threads)
        why += ["it has no graphics card in the settings"] * (gpu and not m.gpus)
        if chosen:
            why = why if m.name == chosen else [f"you chose {chosen}"]
        elif m.local:
            why += local_objections(script, line, command, len(every) == 1)
        elif script:
            why += remote_objections(script, command[1:], top)
        elif line:
            why += line_objections(line)
        elif not shutil.which(command[0]):  # perhaps a typing mistake: don't send the folder away for that
            why.append(f"I know no program or jobx command called {command[0]}; if {m.name} has it, use --on {m.name}")
        elif here:
            why.append(f"{command[0]} is a program on this machine, and I don't know whether {m.name} has it")
        no[m.name] = why
    return no


# ---- the command that starts it -----------------------------------------------------------

def remote_command(script: Path | None, line: str, command: list[str], top: Path) -> str:
    """The line for bash on a Linux machine that has only this folder."""
    return line or shlex.join(remote_words(script, command, top))


def remote_words(script: Path | None, command: list[str], top: Path) -> list[str]:
    if not script:
        return ["python3" if command[0] in ("python", "py") else command[0], *command[1:]]
    if not script.resolve().is_relative_to(top):
        raise Trouble("the script is outside this folder, and only this folder is sent")
    name = script.resolve().relative_to(top).as_posix()
    args = [a.replace("\\", "/") if "\\" in a and (top / a).exists() else a for a in command[1:]]
    kind = kind_of(script)
    if kind == ".sh":
        return ["bash", name, *args]
    if kind in WINDOWS_KINDS:
        raise Trouble("the other machines run jobs on Linux, and this is a Windows program")
    if kind != ".py":
        return [f"./{name}", *args]
    outside = modules(script, top)[0] - set(sys.stdlib_module_names)
    start = {"inline": ["uv", "run", "-q", "--script"], "project": ["uv", "run", "-q", "python"],
             "requirements": ["uv", "run", "-q", "--no-project", "--with-requirements", "requirements.txt", "python"]}
    how = declared(script, top)
    return [*(start[how] if how == "inline" or how and outside else ["python3"]), name, *args]


def local_command(script: Path | None, line: str, command: list[str], top: Path) -> list[str] | str:
    """The program and its arguments, or a line for the shell."""
    if line:
        return line
    if not script:
        return command
    kind, name, args = kind_of(script), str(script), command[1:]
    if kind == ".py":
        if INLINE.search(read(script)):
            return ["uv", "run", "-q", "--script", name, *args]
        inside = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        own = next((p for p in (top / ".venv" / inside, top / "venv" / inside) if p.is_file()), None)
        return [str(own) if own else "python" if sys.platform == "win32" else "python3", name, *args]
    if kind == ".sh":
        return [str(Path(os.environ.get("ProgramFiles", "C:/Program Files"), "Git/bin/bash.exe")) if sys.platform == "win32" else "bash", name, *args]
    if kind == ".ps1":
        # RemoteSigned: scripts from this PC run, unsigned downloaded ones stay blocked
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File", name, *args]
    return [str(script.absolute()), *args]  # not resolved: a virtual environment's python is a link
