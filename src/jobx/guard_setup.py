"""jobx guard: put the check for heavy commands (guard.py) into the AI coding tools on this machine, or take it out."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from jobx import guard
from jobx.common import Trouble

Table = dict[str, object]
GUARD = Path(guard.__file__).resolve()
SIGN = {"claude": ".claude", "codex": ".codex", "gemini": ".gemini/settings.json", "antigravity": ".gemini/config"}  # there if the tool is
TOOLS = tuple(SIGN)
TRIED = ("claude",)  # the others follow their documentation, but nobody has watched them refuse a command


def command() -> str:
    words = [Path(sys.executable).as_posix(), "-I", "-S", "-B", GUARD.as_posix()]
    return " ".join(f'"{w}"' if " " in w else w for w in words)


def read(path: Path) -> Table:
    try:
        got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError as e:
        raise Trouble(f"{path} is not valid JSON, so I left it alone: {e}") from None
    if not isinstance(got, dict):
        raise Trouble(f"{path} is not what I expected, so I left it alone")
    return got


def write(path: Path, data: Table) -> str:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if path.exists():
        backup = path.with_name(f"{path.name}.before-jobx-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(path, backup)
    path = path.resolve()  # keep a link a link
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    part.touch(0o600)  # there may be secrets in it
    part.write_text(text, encoding="utf-8", newline="\n")
    if path.exists():
        shutil.copymode(path, part)
    os.replace(part, path)
    return "done"


def ours(group: object) -> bool:
    text = json.dumps(group)
    return "jobx" in text and "guard.py" in text


def change(path: Path, event: str, group: Table | None) -> str:
    """Put our group among this event's hooks, or take it out; everything else in the file stays."""
    data = read(path)
    before = json.dumps(data)
    hooks = data.setdefault("hooks", {})
    if not isinstance(hooks, dict) or not isinstance(hooks.get(event, []), list):
        raise Trouble(f"the hooks in {path} are not what I expected, so I left it alone")
    others = [g for g in hooks.get(event, []) if not ours(g)]
    hooks[event] = others + ([group] if group else [])
    if not hooks[event]:
        del hooks[event]
    if not hooks:
        del data["hooks"]
    return "nothing to change" if json.dumps(data) == before else write(path, data)


def apply(tool: str, home: Path, on: bool) -> tuple[Path, str] | None:
    """The file that was dealt with and what happened, or nothing if the tool is not there."""
    if not (home / SIGN[tool]).exists():
        return None
    hook: Table = {"type": "command", "command": command(), "timeout": 15}
    if tool == "claude":
        path = home / ".claude/settings.json"
        return path, change(path, "PreToolUse", {"matcher": "Bash|PowerShell|Monitor|mcp__terminal__run_in_terminal", "hooks": [hook]} if on else None)
    if tool == "codex":
        path = home / ".codex/hooks.json"
        return path, change(path, "PreToolUse", {"matcher": "Bash", "hooks": [{**hook, "statusMessage": "Checking for heavy commands"}]} if on else None)
    if tool == "gemini":
        path = home / ".gemini/settings.json"  # this one counts in milliseconds
        return path, change(path, "BeforeTool", {"matcher": "run_shell_command", "hooks": [{"name": "jobx-guard", **hook, "timeout": 15000}]} if on else None)
    path = home / ".gemini/config/hooks.json"
    data = read(path)
    before = json.dumps(data)
    data.pop("jobx-guard", None)
    if on:
        data["jobx-guard"] = {"PreToolUse": [{"matcher": "run_command", "hooks": [hook]}]}
    return path, "nothing to change" if json.dumps(data) == before else write(path, data)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="jobx guard", description="Make AI coding tools use jobx: heavy commands that they start without it are refused, with an explanation. "
                                "It is a reminder, not a security boundary. Settings files are backed up before they are changed.")
    sub = p.add_subparsers(dest="verb", required=True)
    for verb, about in (("install", "add the check to Claude Code, or to the tools you name"), ("remove", "take it out again, everywhere; do this before you uninstall jobx")):
        q = sub.add_parser(verb, help=about, description=about)
        q.add_argument("tools", nargs="*", metavar="TOOL", help=f"only these: {', '.join(TOOLS)}")
    q = sub.add_parser("check", help="show whether a command would be refused")
    q.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.verb == "check":
        why = guard.heavy(" ".join(a.command), guard.Look(Path.cwd()))
        print(f"heavy: {why}" if why else "allowed")
        return 0
    if wrong := set(a.tools) - set(TOOLS):
        p.error(f"I don't know {', '.join(sorted(wrong))}; choose from {', '.join(TOOLS)}")
    asked = a.tools or (TRIED if a.verb == "install" else TOOLS)
    found = [(t, got) for t in asked if (got := apply(t, Path.home(), a.verb == "install"))]
    for tool, (path, what) in found:
        print(f"{tool}: {what} ({path})")
    others = [t for t in TOOLS if t not in asked and (Path.home() / SIGN[t]).exists()]
    if a.verb == "install" and others:
        print(f"Also here: {', '.join(others)}. The check is untested in live use there; to add it: jobx guard install {' '.join(others)}")
    if not found:
        raise Trouble("not found here: " + ", ".join(asked))
    if a.verb == "install":
        if "codex" in [t for t, _ in found]:
            print("Codex runs a new hook only after you trust it: start codex and use /hooks.")
        print("Also tell the AI about jobx in its instructions (CLAUDE.md, AGENTS.md): see docs/ai-instructions.md in the jobx repository.")
    return 0
