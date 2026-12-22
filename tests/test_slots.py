"""Tests for ps.slots: machine-wide slots held across processes."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import ps
from ps import slots
from ps.__main__ import main
from ps.capped import run_capped
from ps.memory import footprint
from ps.slots import HELD_ENV, NoFreeSlot, default_slot_dir, slot

posix_only = pytest.mark.skipif(os.name == "nt", reason="uid and symlinks")
ROOT = os.path.dirname(os.path.dirname(ps.__file__))
QUIET = dict(max_bytes=2**40, report=None, measure=lambda pid: 1)


def test_slots_are_counted_and_freed(tmp_path):
    with slot(2, lock_dir=tmp_path) as first, slot(2, lock_dir=tmp_path) as second:
        assert (first, second) == (1, 0)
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
    lines, tries = [], []

    def sleep(seconds):  # a slot that is never freed fails the test, not hangs it
        tries.append(seconds)
        assert len(tries) < 5, "the slot was not freed"

    held = slot(1, lock_dir=tmp_path)
    held.__enter__()

    def report(line):
        lines.append(line)
        held.__exit__(None, None, None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(slots.time, "sleep", sleep)
        with slot(1, lock_dir=tmp_path, report=report):
            pass
    with slot(1, lock_dir=tmp_path, wait=False):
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


def test_a_capped_run_inside_a_capped_run_takes_no_second_slot(tmp_path):
    inner = (
        "import sys; from ps.capped import run_capped\n"
        "sys.exit(run_capped([sys.executable, '-c', 'pass'], max_bytes=2**40,"
        " slots=1, slot_dir=sys.argv[1], wait=False, report=None,"
        " measure=lambda pid: 1))"
    )
    done = run_capped(
        [sys.executable, "-c", inner, str(tmp_path)],
        slots=1,
        slot_dir=tmp_path,
        env={**os.environ, "PYTHONPATH": ROOT},
        **QUIET,
    )
    assert done == 0 and HELD_ENV not in os.environ


def test_the_default_folder_is_the_machine_s_not_tmpdir_s(monkeypatch):
    monkeypatch.delenv("PS_SLOT_DIR", raising=False)
    first = default_slot_dir()
    monkeypatch.setenv("TMPDIR", str(Path("elsewhere").resolve()))
    assert default_slot_dir() == first
    if os.name != "nt":
        assert first == Path(f"/tmp/ps-slots-{os.getuid()}")


@posix_only
def test_a_default_folder_that_is_not_private_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("PS_SLOT_DIR", raising=False)
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    for folder in (link, shared):
        monkeypatch.setattr(slots, "default_slot_dir", lambda: folder)
        with pytest.raises(PermissionError):
            with slot(1):
                pass
    monkeypatch.setattr(slots, "default_slot_dir", lambda: real)
    with slot(1):
        pass


@pytest.mark.skipif(
    footprint(os.getpid()) is None, reason="no footprint reader on this platform"
)
def test_the_command_line_fails_without_waiting(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PS_SLOT_DIR", str(tmp_path))
    args = ["capped", "--max-gb", "1000", "--slots", "1", "--no-wait", "--"]
    with slot(1):
        assert main([*args, sys.executable, "-c", "pass"]) == 75
    assert "slots" in capsys.readouterr().err


def test_a_clean_env_between_two_capped_runs_keeps_the_mark(tmp_path):
    run = (
        "import os, sys; from ps.capped import run_capped\n"
        "depth, folder = int(sys.argv[1]), sys.argv[2]\n"
        "if depth:\n"
        "    clean = {k: v for k, v in os.environ.items() if k != 'PS_SLOTS_HELD'}\n"
        "    sys.exit(run_capped([sys.executable, '-c', os.environ['RUN'], str(depth - 1), folder],"
        " max_bytes=2**40, slots=1, slot_dir=folder, wait=False, env=clean,"
        " report=None, measure=lambda pid: 1))"
    )
    done = run_capped(
        [sys.executable, "-c", run, "2", str(tmp_path)],
        slots=1,
        slot_dir=tmp_path,
        env={**os.environ, "PYTHONPATH": ROOT, "RUN": run},
        **QUIET,
    )
    assert done == 0


def test_a_mark_that_outlived_its_slot_counts_for_nothing(tmp_path, monkeypatch):
    with slots._hold(1, lock_dir=tmp_path) as (number, mark):
        env = slots._env_holding(tmp_path, None, mark)
    monkeypatch.setenv(HELD_ENV, env[HELD_ENV])
    with slot(1, lock_dir=tmp_path, wait=False) as number:
        assert number == 0  # a slot of its own, not the dead mark
        with pytest.raises(NoFreeSlot):  # and the next holder's is not the old one
            with slot(1, lock_dir=tmp_path, wait=False):
                pass
    monkeypatch.setenv(HELD_ENV, "not json")
    with slot(1, lock_dir=tmp_path, wait=False) as number:
        assert number == 0
