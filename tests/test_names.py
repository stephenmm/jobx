"""Tests for the LSF and Slurm names. No Slurm needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from jobx import jobqueue, names
from jobx.jobqueue import Job


def bsub(*words: str) -> list[str]:
    return names.bsub_options(names.bsub_parser().parse_args([*words, "x"]))


def sbatch(*words: str) -> list[str]:
    return names.sbatch_options(names.sbatch_parser("sbatch").parse_args([*words, "x"]))


def test_bsub() -> None:
    assert bsub("-n", "4", "-M", "8G", "-W", "1:30", "-J", "bake", "-q", "normal") == ["--mem", "8192M", "--cpus", "4", "--time", "1:30:00", "--name", "bake"]
    assert bsub("-R", "rusage[mem=2000] span[hosts=1]", "-gpu", "num=1") == ["--mem", "2000M", "--gpu"]


def test_sbatch() -> None:
    assert sbatch("--mem=8G", "-c", "4", "-t", "30", "--gres=gpu:1", "-p", "main") == ["--mem", "8192M", "--cpus", "4", "--gpu", "--time", "30"]
    assert sbatch("--mem-per-cpu=1G", "-n", "4") == ["--mem", "4096M", "--cpus", "4"]


def test_what_would_change_the_job_is_refused() -> None:
    for words in (["-w", "done(1)"], ["-J", "a[1-10]"], ["-gpu", "num=2"]):
        with pytest.raises(names.Refused):
            bsub(*words)
    for words in (["--array=1-3"], ["--dependency=afterok:1"], ["-N", "2"]):
        with pytest.raises(names.Refused):
            sbatch(*words)


def test_directives_in_a_script() -> None:
    assert names.directives("#!/bin/bash\n#SBATCH --mem=2G  # two\n#SBATCH -c 2\nrun\n") == ["--mem", "2048M", "--cpus", "2"]
    assert names.directives("#BSUB -M 512\n") == ["--mem", "512M"]


def test_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(jobqueue, "HOME", tmp_path)
    for n, state in ((1, "done"), (2, "running"), (3, "waiting")):
        Job(n, f"job{n}", ".", [], 1024, 2, False, ["desk"], state=state, machine="desk" if n < 3 else "", started=1.0 if n < 3 else 0).save()
    names.show("squeue", [])
    out = capsys.readouterr().out
    assert "job1" not in out and "job2" in out and "PD" in out
    names.show("bjobs", ["-a"])
    assert "DONE" in capsys.readouterr().out


def test_the_slurm_number_is_found_in_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobqueue, "HOME", tmp_path)
    j = Job(1, "a", ".", [], 1024, 2, False, ["desk"], machine="desk")
    for text in ("[jobx] a -> desk\n[desk] job 41 runs with 1 GB\n", "srun: job 41 queued and waiting for resources\n"):
        j.log.write_text(text)
        assert j.slurm() == "41"
    j.log.write_text("[other] job 41 runs\n")
    assert j.slurm() == ""


@pytest.mark.parametrize("words, gone", [(["-u", "all", "2"], [2]), (["-n", "a", "3"], []), (["-n", "a"], [1, 2]), (["-u", "all"], [1, 2, 3]), (["-u", "all", "0"], [])])
def test_each_filter_narrows_what_is_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: list[str], gone: list[int]) -> None:
    monkeypatch.setattr(jobqueue, "HOME", tmp_path)
    for n, name in ((1, "a"), (2, "a"), (3, "b")):
        Job(n, name, ".", [], 1024, 2, False, ["desk"], state="running").save()
    names.kill("scancel", words)
    assert sorted(int(p.stem) for p in tmp_path.glob("*.cancel")) == gone


def test_append_is_refused() -> None:
    with pytest.raises(names.Refused):
        sbatch("--open-mode=append")
