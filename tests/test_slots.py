"""Tests for ps.slots: machine-wide slots held across processes."""

import os
import subprocess
import sys

import pytest

import ps
from ps.__main__ import main
from ps.capped import run_capped
from ps.slots import NoFreeSlot, slot

pytestmark = pytest.mark.skipif(os.name == "nt", reason="flock is POSIX")
ROOT = os.path.dirname(os.path.dirname(ps.__file__))
QUIET = dict(max_bytes=2**40, report=None, measure=lambda pid: 1)


def test_slots_are_counted_and_freed(tmp_path):
    with slot(2, lock_dir=tmp_path) as first, slot(2, lock_dir=tmp_path) as second:
        assert (first, second) == (0, 1)
        with pytest.raises(NoFreeSlot):
            with slot(2, lock_dir=tmp_path, wait=False):
                pass
    with slot(1, lock_dir=tmp_path, wait=False) as again:
        assert again == 0


def test_a_slot_is_shared_with_other_processes_and_freed_when_they_die(tmp_path):
    code = (
        "import sys, time; from ps.slots import slot\n"
        "with slot(1, lock_dir=sys.argv[1]): print('held', flush=True); time.sleep(60)"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)],
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": ROOT},
    )
    try:
        assert holder.stdout.readline().strip() == b"held"
        with pytest.raises(NoFreeSlot):
            run_capped(
                [sys.executable, "-c", "pass"],
                slots=1,
                slot_dir=tmp_path,
                wait=False,
                **QUIET,
            )
    finally:
        holder.kill()
        holder.wait()
    with slot(1, lock_dir=tmp_path, wait=False):
        pass


def test_waiting_says_so_once_then_runs(tmp_path):
    lines = []
    held = slot(1, lock_dir=tmp_path)
    held.__enter__()

    def report(line):
        lines.append(line)
        held.__exit__(None, None, None)

    with slot(1, lock_dir=tmp_path, every=0.01, report=report):
        pass
    assert len(lines) == 1 and "waiting" in lines[0]


def test_run_capped_holds_the_slot_while_the_job_runs_and_no_longer(tmp_path):
    seen = []

    def measure(pid):
        try:
            with slot(1, lock_dir=tmp_path, wait=False):
                seen.append("free")
        except NoFreeSlot:
            seen.append("taken")
        return 1

    cmd = [sys.executable, "-c", "pass"]
    run_capped(cmd, slots=1, slot_dir=tmp_path, **{**QUIET, "measure": measure})
    assert seen and set(seen) == {"taken"}
    with slot(1, lock_dir=tmp_path, wait=False):
        pass


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_a_slot_count_is_a_positive_integer(tmp_path, n):
    with pytest.raises(ValueError):
        with slot(n, lock_dir=tmp_path):
            pass


def test_the_command_line_fails_without_waiting(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PS_SLOT_DIR", str(tmp_path))
    args = ["capped", "--max-gb", "1000", "--slots", "1", "--no-wait", "--"]
    with slot(1):
        assert main([*args, sys.executable, "-c", "pass"]) == 75
    assert "slots" in capsys.readouterr().err
