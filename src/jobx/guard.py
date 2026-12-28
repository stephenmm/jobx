"""Stops AI coding tools from starting heavy commands without jobx.

Claude Code, Codex, Gemini CLI and Antigravity run this file by itself before each shell command
(see "jobx guard install") and pass the command as JSON on stdin. A heavy command is refused, with
the reason and what to run instead. Printing nothing lets the command go on to the usual permission checks.
Antigravity needs an answer each time: "ask" is its normal prompt, and "allow" would approve
the command without one.

By hand:  jobx guard check "blender -b scene.blend -a"

This is a reminder for a cooperative AI, not a security boundary: it is easy to get around on purpose.
It reads the command and the scripts it starts, and knows a list of programs and modules; it can't know
everything that is heavy.

If this script itself fails, the command is allowed: a bug here must not stop all work.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

MANY = 5  # this many processes at once counts as heavy
BIG_SUITE = 40  # this many test files counts as a large test suite
LAUNCHERS = {"jobx", "srun", "sbatch", "bsub", "salloc"}
SHELLS = {"bash", "sh", "zsh", "dash"}
POWERSHELLS = {"powershell", "pwsh"}
LIGHT = {"--version", "-version", "-V", "--help", "-h", "-help", "/?"}
HEAVY_MODULES = {"bpy", "torch", "tensorflow", "jax", "cupy", "taichi", "mitsuba", "diffusers", "transformers"}
POOL = re.compile(r"\b(?:ProcessPoolExecutor|Pool)\(([^\n]{0,80})")
OWN_NEEDS = re.compile(r"^#[ \t]*(?:job:|SBATCH\b|BSUB\b)", re.M)
HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_]\w*)\1([^\n]*)\n(.*?)\n[ \t]*\2[ \t]*(?=\n|$|\))", re.S)
HERESTRING = re.compile(r"@(['\"])[ \t]*\r?\n(.*?)\r?\n\1@", re.S)
MARK = re.compile(r"\x00(\d+)\x00")


@dataclass
class Look:
    """What is known while reading one command."""

    cwd: Path
    variables: dict[str, str] = field(default_factory=dict)
    bodies: list[str] = field(default_factory=list)
    written: dict[str, str] = field(default_factory=dict)
    depth: int = 0


@dataclass
class Part:
    words: list[str]
    end: str  # the separator after it


def split(text: str) -> list[Part]:
    """Split a shell line (Bash or PowerShell) into simple commands, minding quotes."""
    parts: list[Part] = []
    inner: list[Part] = []
    words: list[str] = []
    word: list[str] = []
    started = False
    i, n = 0, len(text)

    def end_word() -> None:
        nonlocal started
        if started:
            words.append("".join(word))
        word.clear()
        started = False

    def end_part(sep: str) -> None:
        end_word()
        if words:
            parts.append(Part(words.copy(), sep))
        words.clear()

    while i < n:
        c = text[i]
        if c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            word.append(text[i + 1 : j])
            started = True
            i = j + 1
        elif c == '"':
            started = True
            i += 1
            while i < n and text[i] != '"':
                if text[i] in "\\`" and i + 1 < n and text[i + 1] in '"\\$`':
                    word.append(text[i + 1])
                    i += 2
                elif text.startswith("$(", i):
                    depth, j = 1, i + 2
                    while j < n and depth:
                        depth += {"(": 1, ")": -1}.get(text[j], 0)
                        j += 1
                    inner += split(text[i + 2 : j - 1])
                    word.append(text[i:j])
                    i = j
                else:
                    word.append(text[i])
                    i += 1
            i += 1
        elif c in "\\`" and i + 1 < n and text[i + 1] in "\r\n":
            i += 3 if text.startswith("\r\n", i + 1) else 2
        elif c == "\\" and i + 1 < n and text[i + 1] in " \"'\\$&|;()<>":
            word.append(text[i + 1])
            started = True
            i += 2
        elif c == "#" and not started:
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c == "&" and (text.startswith("&>", i) or (word and word[-1].endswith(">")) or (i and text[i - 1] == ">")):
            word.append(c)
            started = True
            i += 1
        elif c in ";|&\n(){}" and not (c in "{}" and (started or (i + 1 < n and text[i + 1] not in " \t\r\n"))):
            two = text[i : i + 2]
            sep = two if two in ("&&", "||") else c
            end_part(sep)
            i += len(sep)
        elif c in " \t\r":
            end_word()
            i += 1
        else:
            word.append(c)
            started = True
            i += 1
    end_part("")
    return inner + parts


def program(word: str) -> str:
    return re.sub(r"\.(exe|cmd|bat|com)$", "", re.split(r"[\\/]", word)[-1].lower())


def expand(word: str, look: Look) -> str:
    def value(m: re.Match[str]) -> str:
        return look.variables.get(m[1] or m[2], m[0])

    for _ in range(3):
        word = re.sub(r"\$(?:\{(\w+)\}|(\w+))", value, word)
    return re.sub(r'\$\(cygpath (?:-\w+ )*"?([^")]+)"?\)', r"\1", word)


def locate(name: str, look: Look) -> Path | None:
    if "$" in name or "\x00" in name or len(name) > 400:
        return None
    if os.name == "nt":
        m = re.match(r"^/(?:mnt/)?([a-zA-Z])(/.*)?$", name)
        name = f"{m[1]}:{m[2] or '/'}" if m else name
    elif m := re.match(r"^([a-zA-Z]):[\\/](.*)$", name, re.S):  # a Windows path, seen from WSL
        name = f"/mnt/{m[1].lower()}/" + m[2].replace("\\", "/")
    if name.startswith("~"):
        name = str(Path.home()) + name[1:]
    return look.cwd / name


def read(name: str, look: Look) -> str:
    """A script's text: from this same command if it writes the file, else from disk."""
    path = locate(name, look)
    if path is None:
        return ""
    if str(path) in look.written:
        return look.written[str(path)]
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            return f.read(400_000)
    except (OSError, ValueError):
        return ""


def count(words: list[str], *names: str) -> int | None:
    """The number given to an option such as -j8, -j 8 or --jobs=8; 999 if it is open-ended."""
    for i, w in enumerate(words):
        for name in names:
            if w == name or w.startswith(name + "=") or (len(name) == 2 and re.fullmatch(re.escape(name) + r"\d+", w)):
                rest = w[len(name) :].lstrip("=") or (words[i + 1] if i + 1 < len(words) else "")
                return int(rest) if rest.isdigit() else 999
    return None


def bare(text: str) -> str:
    """The code with its comments gone and its strings emptied, so that mentions in text don't count."""
    if not any(m in text for m in HEAVY_MODULES) and not POOL.search(text):
        return ""
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = ""
        return ast.unparse(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return text


def python_text(text: str, inline: bool) -> str | None:
    """Why this Python code is heavy, or None."""
    if not inline and OWN_NEEDS.search("\n".join(text.splitlines()[:30])):
        return "the script states its own job needs"
    code = bare(text)
    module = next((m for m in re.findall(r"^[ \t]*(?:import|from)[ \t]+(\w+)", code, re.M) if m in HEAVY_MODULES), None)
    if module and not (inline and len(text) < 250):
        return f"it uses {module}"
    if "multiprocessing" in code or "concurrent.futures" in code:
        for m in POOL.finditer(code):
            given = m[1].split(") as")[0]
            name = re.match(r"\s*(?:max_workers\s*=\s*|processes\s*=\s*)?([A-Za-z_]\w*)\s*[),]", m[1])
            if name:
                known = re.search(rf"^[ \t]*{name[1]}\s*=\s*([^\n]+)", code, re.M)
                given = known[1] if known else given
            numbers = [int(x) for x in re.findall(r"\b\d+\b", given)]
            if "cpu_count" in given or not numbers or max(numbers) >= MANY:
                return "it starts many processes at once"
    if "subprocess" in text and re.search(r"blender", text, re.I) and re.search(r"['\"](?:-b|--background|--python)['\"]", text):
        return "it runs Blender"
    return None


def big_suite(args: list[str], look: Look) -> bool:
    """A pytest run without a chosen file or test, over a folder with many test files."""
    if any(re.search(r"\.py(::|$)", a) for a in args) or "-k" in args or "--collect-only" in args or "--co" in args:
        return False
    folders = [p for a in args if not a.startswith("-") and (p := locate(a, look)) and p.is_dir()] or [look.cwd]
    found = seen = 0
    for folder in folders:
        for _, inside, files in os.walk(folder):
            inside[:] = [d for d in inside if not d.startswith((".", "node_modules", "venv", "__pycache__"))]
            found += sum(f.endswith(".py") and (f.startswith("test_") or f.endswith("_test.py")) for f in files)
            seen += 1
            if found >= BIG_SUITE:
                return True
            if seen > 400:
                return False
    return False


def pytest(args: list[str], look: Look) -> str | None:
    workers = count(args, "-n", "--numprocesses")
    if workers is not None and workers >= MANY:
        return "it runs tests in many processes at once"
    return "it is a large test suite" if big_suite(args, look) else None


def python(args: list[str], look: Look, before: str) -> str | None:
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] not in ("-m", "-c", "-"):
        i += 2 if args[i] in ("-X", "-W") or re.fullmatch(r"-V:.*", args[i]) else 1
    if i < len(args) and args[i] == "-m" and i + 1 < len(args):
        module, rest = args[i + 1], args[i + 2 :]
        if module == "pytest":
            return pytest(rest, look)
        if re.match(r"torch\.distributed|accelerate|deepspeed|vllm|llama_cpp", module):
            return f"it uses {module}"
        return None
    if i < len(args) and args[i] == "-c":
        return python_text(args[i + 1] if i + 1 < len(args) else "", True)
    marks = [look.bodies[int(m)] for a in args for m in MARK.findall(a)]
    if i >= len(args) or args[i] == "-" or MARK.search(args[i]):
        return python_text("\n".join(marks) or before, True)
    if LIGHT & set(args[i + 1 :]):
        return None
    why = python_text(read(args[i], look), False)
    if why:
        return why
    # A wrapper such as "capped.py 12 python bake.py": look at what it wraps.
    for j in range(i + 1, len(args)):
        if program(args[j]) in {"python", "python3", "py", "blender", "ffmpeg", "pytest"}:
            return judge(args[j:], look, "")
    return None


def unwrap(words: list[str]) -> list[str]:
    """Take off what only changes how a command is started: timeout, time, uv run, ..."""
    while words:
        name = program(words[0])
        if re.fullmatch(r"[A-Za-z_]\w*\+?=.*", words[0], re.S) or name in {
            "do", "then", "else", "elif", "if", "while", "until", "!", "time", "nohup", "command", "exec", "env", "sudo", "start", "stdbuf", "setsid", "winpty", ".", "&", "call",
        }:
            words = words[1:]
        elif name in {"timeout", "nice", "ionice", "taskset"}:
            words = words[1:]
            while words and (words[0].startswith("-") or re.fullmatch(r"[\d.]+[smhd]?", words[0])):
                words = words[2:] if words[0] in {"-n", "-k", "-s", "-c"} else words[1:]
        elif name == "uv" and "run" in words[:6]:
            words = words[words.index("run") + 1 :]
            while words and words[0].startswith("-"):
                if words[0] == "--":
                    words = words[1:]
                    break
                takes = words[0] in {"--with", "--python", "-p", "--project", "--directory", "--extra", "--group", "--with-requirements", "--index-url", "--env-file", "--with-editable"}
                words = words[2:] if takes else words[1:]
            if words and words[0].endswith(".py"):
                words = ["python", *words]
        elif name == "start-process":
            words = [w.strip(",") for w in words[1:] if not re.fullmatch(r"-(FilePath|ArgumentList|NoNewWindow|Wait|PassThru)", w, re.I)]
        else:
            break
    return words


def judge(words: list[str], look: Look, before: str) -> str | None:
    """Why one simple command is heavy, or None."""
    words = unwrap([expand(w, look) for w in words])
    if not words:
        return None
    name, args = program(words[0]), words[1:]
    given = set(args)
    if name in LAUNCHERS or (LIGHT & given and name not in SHELLS | {"wsl", "xargs"}):
        return None
    if re.fullmatch(r"python[\d.]*w?|py|pypy3?", name):
        return python(args, look, before)
    if name.endswith(".py"):
        return python(words, look, before)
    if name in {"pytest", "py.test"}:
        return pytest(args, look)
    if name in SHELLS | POWERSHELLS | {"cmd", "wsl", "source"} or name.endswith((".sh", ".ps1", ".bat")):
        return shell(name, words, look, before)
    if name == "xargs":
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 2 if args[i] in {"-P", "-n", "-I", "-L", "-d", "-s", "-a"} else 1
        why = judge(args[i:], look, "")
        many = (count(args[:i], "-P", "--max-procs") or 1) >= MANY
        return why or ("it starts many processes at once" if many and re.search(r"\b(python\d?|py|node|blender|ffmpeg)\b", " ".join(args[i:])) else None)
    if name == "blender" or re.fullmatch(r"blender[-\d.]+", name):
        return "it runs Blender"
    if name == "ffmpeg":
        text = " ".join(args)
        light = re.search(r"-(?:c|codec|c:v|vcodec) copy|-(?:frames:v|vframes) 1\b", text) or "-i" not in given or re.search(r"-f null|-vn\b|\.(?:flac|wav|mp3|m4a|ogg|opus|aac)$|-f (?:flac|wav|mp3|ogg|opus|adts)\b", text)
        return None if light else "it encodes video"
    if name in {"torchrun", "accelerate", "deepspeed", "vllm", "colmap", "llama-server", "llama-cli", "handbrakecli", "prusa-slicer", "prusa-slicer-console", "orca-slicer", "orcaslicer"}:
        return f"it runs {name}"
    if name == "ollama" and args[:1] in (["run"], ["serve"]):
        return "it runs an AI model on this machine"
    if name == "cargo" and given & {"build", "test", "run", "bench", "install", "nextest", "b", "t", "r"}:
        return "it is a Rust build, which uses every core"
    if name == "ninja" or (name == "cmake" and "--build" in given) or (name in {"make", "gmake", "mingw32-make"} and (count(args, "-j", "--jobs") or 1) >= MANY):
        return "it is a parallel build"
    if name in {"docker", "podman"} and "build" in args[:2]:
        return "it builds a container image"
    if name.startswith("godot") and any(a.startswith(("--export", "--import")) for a in args):
        return "it is a Godot export or import"
    return None


def shell(name: str, words: list[str], look: Look, before: str) -> str | None:
    """A command inside another shell, or a shell script."""
    args = words[1:]
    if name == "wsl":
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 1 if args[i] in {"-e", "--exec", "--", "--shell-type"} else 2
        return judge(args[i:], look, before)
    text = ""
    if name in SHELLS | POWERSHELLS | {"cmd"}:
        for i, a in enumerate(args):
            if (name in SHELLS and re.fullmatch(r"-[a-z]*c", a)) or (name in POWERSHELLS and re.fullmatch(r"-c(ommand)?", a, re.I)) or (name == "cmd" and a.lower() in {"/c", "//c", "/k"}):
                text = args[i + 1] if name in SHELLS else " ".join(args[i + 1 :])
                break
            if not a.startswith(("-", "/c")) or a.endswith((".sh", ".ps1")):
                if a.lower() in {"bypass", "remotesigned"}:
                    continue
                text = look.bodies[int(m[1])] if (m := MARK.search(a)) else read(a, look)
                break
        text = text or before
    else:
        text = read(args[0] if name == "source" and args else words[0], look)
    if OWN_NEEDS.search("\n".join(text.splitlines()[:30])):
        return "the script states its own job needs"
    return heavy(text, look) if text and look.depth < 3 else None


def heavy(text: str, look: Look) -> str | None:
    """Why a whole shell command is heavy, or None."""
    look = Look(look.cwd, dict(look.variables), look.bodies, look.written, look.depth + 1)

    def keep(body: str) -> str:
        look.bodies.append(body)
        return f" \x00{len(look.bodies) - 1}\x00 "

    text = HEREDOC.sub(lambda m: keep(m[4]) + m[3] + "\n", text)
    text = HERESTRING.sub(lambda m: keep(m[2]), text)
    before, behind = "", 0
    for part in split(text):
        words = part.words
        for w in words:
            if m := re.fullmatch(r"\$?([A-Za-z_]\w*)=(.*)", w, re.S):
                look.variables[m[1]] = expand(m[2], look)
            else:
                break
        if len(words) == 3 and words[0].startswith("$") and words[1] == "=":  # PowerShell
            look.variables[words[0][1:]] = expand(words[2], look)
        elif len(words) > 3 and words[0].startswith("$") and words[1] == "=":
            words = words[2:]
        if program(words[0]) in {"cd", "pushd", "set-location"} and len(words) > 1:
            path = locate(expand(words[-1], look), look)
            if path is not None:
                look.cwd = path
            continue
        body = "\n".join(look.bodies[int(m)] for w in words for m in MARK.findall(w))
        if body and program(words[0]) in {"cat", "tee"}:
            for i, w in enumerate(words):
                target = w.lstrip(">") if re.match(r">>?.", w) else words[i + 1] if w in {">", ">>"} and i + 1 < len(words) else w if words[0] == "tee" and i else ""
                if target and (where := locate(expand(target, look), look)):
                    look.written[str(where)] = body
            continue
        why = judge(words, look, before)
        if why:
            return why
        before = body if part.end == "|" else ""
        if part.end == "&" and re.fullmatch(r"python[\d.]*|py|node", program((unwrap(words) or [""])[0])):
            behind += 1
            if behind >= MANY:
                return "it starts many processes at once"
    return None


def advice(why: str) -> str:
    return (
        f"Blocked: this command looks heavy ({why}) and it was not started with jobx. "
        "The owner of this machine wants heavy jobs to go through jobx, which waits for room and enforces limits, so that they can't freeze it. "
        "Run the same command through it, for example: jobx --mem 8G --cpus 4 COMMAND (add --gpu for the graphics card, "
        "--queue to put it in the queue and return at once). In a longer line, put jobx only in front of the heavy command. "
        "For something in WSL started from Windows, put jobx inside if it is installed there: wsl -e bash -lc 'jobx --mem 8G COMMAND'. "
        "If the job is really small, still use jobx and ask for little, for example --mem 1G --cpus 1. "
        "Do not get around this check in another way. More: jobx --help."
    )


def command_of(data: dict[str, object]) -> tuple[str, str]:
    """The command and its folder, from what the AI tool sends."""
    call = data.get("toolCall")
    if isinstance(call, dict) and isinstance(call.get("args"), dict):  # Antigravity
        args = call["args"]
        folders = data.get("workspacePaths")
        first = folders[0] if isinstance(folders, list) and folders else os.getcwd()
        return str(args.get("CommandLine") or ""), str(args.get("Cwd") or first)
    given = data.get("tool_input")
    if not isinstance(given, dict):
        return "", ""
    command = given.get("command") or given.get("cmd") or ""
    if isinstance(command, list):
        words = [str(w) for w in command]
        command = words[-1] if len(words) > 2 and re.fullmatch(r"(?i)-l?c(ommand)?", words[-2]) else " ".join(words)
    base = str(data.get("cwd") or os.getcwd())
    folder = given.get("workdir") or given.get("dir_path") or given.get("directory") or given.get("cwd") or ""
    return str(command), str(Path(base) / str(folder))


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--check":
        why = heavy(" ".join(sys.argv[2:]), Look(Path.cwd()))
        print(f"heavy: {why}" if why else "allowed")
        return 0
    data: dict[str, object] = {}
    why = None
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
        command, folder = command_of(data)
        why = heavy(command, Look(Path(folder))) if command else None
    except Exception as e:  # see the top of this file
        print(f"jobx guard could not check this command: {type(e).__name__}: {e}", file=sys.stderr)
    if "toolCall" in data:
        print(json.dumps({"decision": "deny", "reason": advice(why)} if why else {"decision": "ask"}))
    elif why:
        event = data.get("hook_event_name")
        answer: dict[str, object] = (
            {"decision": "deny", "reason": advice(why)}
            if event == "BeforeTool"
            else {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": advice(why)}}
        )
        print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
