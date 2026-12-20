"""Tests for ps.capped: a command killed when its tree passes a memory cap."""

import os
import subprocess
import sys

import pytest

import ps
from ps.capped import run_capped, tree_footprint
from ps.memory import footprint
from ps.util import kill_process_tree

readable = pytest.mark.skipif(
    footprint(os.getpid()) is None, reason="no footprint reader on this platform"
)
posix_only = pytest.mark.skipif(os.name == "nt", reason="signals and nice are POSIX")

HOG = "import time; x = bytearray(300 * 2**20); x[::4096] = b'1' * len(x[::4096]); time.sleep(60)"


def test_a_command_under_the_cap_runs_to_its_end_and_returns_its_code():
    lines = []
    code = run_capped(
        [sys.executable, "-c", "raise SystemExit(3)"], max_bytes=2**40, report=lines.append
    )
    assert code == 3 and "done" in lines[0] and "killed" not in lines[0]


def test_the_cap_kills_the_command_and_names_it_in_the_report():
    kills, lines = [], []

    def kill(process):
        kills.append(process.pid)
        process.kill()

    code = run_capped(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        max_bytes=100,
        measure=lambda pid: 101,
        kill=kill,
        sleep=lambda s: None,
        report=lines.append,
    )
    assert len(kills) == 1 and code != 0 and "killed" in lines[0]


def test_it_sleeps_between_readings_while_under_the_cap():
    readings, naps = [], []
    code = run_capped(
        [sys.executable, "-c", "import time; time.sleep(0.5)"],
        max_bytes=10,
        measure=lambda pid: readings.append(pid) or 5,
        sleep=lambda s: (naps.append(s), __import__("time").sleep(0.1))[0],
        every=7,
        report=None,
    )
    assert code == 0 and readings and set(naps) == {7}


@readable
@posix_only
def test_a_real_memory_hog_is_killed_with_its_children():
    code = run_capped([sys.executable, "-c", HOG], max_bytes=150 * 2**20, every=0.2, report=None)
    assert code < 0


@readable
def test_tree_footprint_counts_the_children():
    import time

    from ps.util import descendants

    parent = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(30)"]
    )
    try:
        deadline = time.monotonic() + 20
        while not descendants(parent.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        kids = descendants(parent.pid)
        assert kids
        # each process counts once, and more than the parent alone (readings drift a little)
        assert tree_footprint(parent.pid) > 1.5 * min(footprint(p) or 0 for p in [parent.pid, *kids])
        assert tree_footprint(2**22 + 7) == 0  # no such process
    finally:
        kill_process_tree(parent)
        parent.wait()


@posix_only
def test_the_command_runs_niced():
    out = subprocess.run(
        [sys.executable, "-m", "ps", "capped", "--max-gb", "1", "--nice", "7", "--",
         sys.executable, "-c", "import os; print(os.nice(0))"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()},
    )
    assert out.stdout.strip() == str(min(19, 7 + os.nice(0))) and out.returncode == 0


def test_run_capped_is_reachable_from_the_package():
    assert ps.run_capped is run_capped
