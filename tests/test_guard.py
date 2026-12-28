"""Tests for the check for heavy commands (guard.py) and for putting it into the AI tools.

They run the guard the way the AI tools do: as a program, with the call as JSON on its input.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from jobx import guard, guard_setup
from jobx.common import Trouble

GUARD = Path(guard.__file__)


def ask(payload: object) -> str:
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    got = subprocess.run([sys.executable, "-I", "-S", "-B", str(GUARD)], input=raw, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert got.returncode == 0, got.stderr
    return got.stdout


def claude(command: str, folder: Path) -> str:
    return ask({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(folder)})


def refused(out: str) -> bool:
    if not out.strip():
        return False
    answer = json.loads(out)["hookSpecificOutput"]
    assert answer["permissionDecision"] == "deny"
    assert "jobx" in answer["permissionDecisionReason"]
    return True


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "render.py").write_text("import bpy\nbpy.ops.render.render()\n")
    (tmp_path / "light.py").write_text("print('import bpy')\n")
    (tmp_path / "run.sh").write_text("#!/bin/bash\nblender -b x.blend -a\n")
    return tmp_path


@pytest.mark.parametrize("command", [
    "blender -b x.blend -a",
    "cd sub; blender -b x.blend -a",
    "timeout 60 blender -b x.blend -f 1",
    "bash -c 'blender -b x.blend -a'",
    "python3 render.py",
    "bash run.sh",
    "cargo build --release",
    "ffmpeg -i in.mp4 -c:v libx264 out.mp4",
])
def test_heavy_is_refused(command: str, folder: Path) -> None:
    assert refused(claude(command, folder))


@pytest.mark.parametrize("command", [
    "ls -la",
    "git status",
    "echo blender -b x.blend",
    "python3 light.py",
    "jobx --mem 8G blender -b x.blend -a",
    "srun --mem=8G blender -b x.blend -a",
    "sbatch run.sh",
    "ffmpeg -i in.mp4 -c copy out.mp4",
    "ffmpeg -i in.mp4 -vn out.flac",
    "blender --version",
    "cargo check",
])
def test_light_is_allowed(command: str, folder: Path) -> None:
    assert not refused(claude(command, folder))


def test_script_is_found_by_the_other_systems_path(folder: Path) -> None:
    script = folder / "render.py"
    if sys.platform == "win32":
        other = "/" + script.as_posix().replace(":", "", 1)  # /C/Users/...
    elif str(script).startswith("/mnt/"):
        other = f"{script.parts[2]}:/" + "/".join(script.parts[3:])
    else:
        pytest.skip("this folder has no Windows path")
    assert refused(claude(f"python3 {other}", folder))


def test_antigravity_format(folder: Path) -> None:
    def call(line: str) -> str:
        out = ask({"toolCall": {"name": "run_command", "args": {"CommandLine": line, "Cwd": str(folder)}}})
        return str(json.loads(out)["decision"])
    assert call("blender -b x.blend -a") == "deny"
    assert call("ls") == "ask"


@pytest.mark.parametrize("raw", ["", "not json", "[]", "{}"])
def test_bad_input_never_blocks(raw: str) -> None:
    out = ask(raw)
    assert "deny" not in out


# ---- putting it into the tools ------------------------------------------------------------

@pytest.fixture
def home(tmp_path: Path) -> Path:
    for name in (".claude", ".codex", ".gemini/config"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / ".gemini/settings.json").write_text('{"theme": "dark"}')
    (tmp_path / ".claude/settings.json").write_text(json.dumps({"model": "x", "hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "mine"}]}]}}))
    return tmp_path


def test_install_twice_then_remove_leaves_the_rest(home: Path) -> None:
    before = json.loads((home / ".claude/settings.json").read_text())
    for tool in guard_setup.TOOLS:
        got = guard_setup.apply(tool, home, True)
        assert got and got[1] == "done", tool
        again = guard_setup.apply(tool, home, True)
        assert again and again[1] == "nothing to change", tool
    after = json.loads((home / ".claude/settings.json").read_text())
    assert after["model"] == "x" and len(after["hooks"]["PreToolUse"]) == 2
    assert json.loads((home / ".gemini/settings.json").read_text())["hooks"]["BeforeTool"][0]["matcher"] == "run_shell_command"
    for tool in guard_setup.TOOLS:
        guard_setup.apply(tool, home, False)
    assert json.loads((home / ".claude/settings.json").read_text()) == before
    assert json.loads((home / ".gemini/settings.json").read_text()) == {"theme": "dark"}
    assert list((home / ".claude").glob("settings.json.before-jobx-*"))


def test_the_installed_command_works(home: Path, folder: Path) -> None:
    payload = json.dumps({"hook_event_name": "PreToolUse", "tool_input": {"command": "blender -b x.blend -a"}, "cwd": str(folder)})
    got = subprocess.run(guard_setup.command(), shell=True, input=payload, capture_output=True, text=True, timeout=30)
    assert refused(got.stdout), got.stderr


def test_a_broken_settings_file_is_left_alone(home: Path) -> None:
    (home / ".claude/settings.json").write_text("{ // a comment\n}")
    with pytest.raises(Trouble):
        guard_setup.apply("claude", home, True)
    assert (home / ".claude/settings.json").read_text().startswith("{ // a comment")


def test_tools_that_are_not_there_are_skipped(tmp_path: Path) -> None:
    assert not any(guard_setup.apply(t, tmp_path, True) for t in guard_setup.TOOLS)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permissions")
def test_private_settings_stay_private(home: Path) -> None:
    path = home / ".claude/settings.json"
    path.chmod(0o600)
    guard_setup.apply("claude", home, True)
    assert path.stat().st_mode & 0o777 == 0o600
