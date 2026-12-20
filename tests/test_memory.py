"""Tests for ps.memory against real processes (macOS and Linux; elsewhere it answers None)."""

import os
import subprocess
import sys
import time

import pytest

from ps import memory

supported = pytest.mark.skipif(
    sys.platform != "darwin" and not sys.platform.startswith("linux"),
    reason="ps.memory reads macOS and Linux kernels only",
)

_HOLD = """
import sys, time
block = bytearray(int(sys.argv[1]) * 2**20)
for i in range(0, len(block), 4096):
    block[i] = 1  # touch every page so it is really allocated
print("ready", flush=True)
time.sleep(60)
"""


def _holder(mb, env=None):
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(mb)],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout.readline().strip() == "ready"
    return proc


@supported
def test_system_memory_is_plausible():
    m = memory.system_memory()
    assert m.total and m.total > 2**28
    assert m.available_percent is not None and 0 <= m.available_percent <= 100
    if sys.platform == "darwin":
        assert m.pressure in (1, 2, 4)
    if m.swap_total is not None:
        assert 0 <= m.swap_used <= m.swap_total


@supported
def test_footprint_counts_what_a_process_allocates():
    proc = _holder(300)
    try:
        assert memory.footprint(proc.pid) >= 250 * 2**20
        assert memory.footprint(os.getpid()) < memory.footprint(proc.pid)
    finally:
        proc.kill()
        proc.wait()


@supported
def test_peak_footprint_keeps_a_peak_the_process_has_let_go():
    code = (
        "import sys, time\n"
        "b = bytearray(300 * 2**20)\n"
        "for i in range(0, len(b), 4096): b[i] = 1\n"
        "del b\n"
        "print('freed', flush=True)\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
    )
    try:
        assert proc.stdout.readline().strip() == "freed"
        now, peak = memory.footprint(proc.pid), memory.peak_footprint(proc.pid)
        assert peak >= 250 * 2**20  # the 300 MiB it held
        assert peak > now  # and has given back
    finally:
        proc.kill()
        proc.wait()


@supported
def test_process_table():
    proc = _holder(1)
    try:
        assert proc.pid in memory.all_pids()
        assert os.getpid() in memory.all_pids()
        assert memory.parent_pid(proc.pid) == os.getpid()
        assert memory.process_name(proc.pid)
        assert memory.argv(proc.pid)[-1] == "1"
    finally:
        proc.kill()
        proc.wait()


@supported
def test_environ_values_returns_only_the_keys_asked_for():
    env = {**os.environ, "PS_MEMORY_MARK": "disposable", "PS_MEMORY_SECRET": "x"}
    proc = _holder(1, env=env)
    try:
        assert memory.environ_values(proc.pid, ["PS_MEMORY_MARK", "ABSENT"]) == {
            "PS_MEMORY_MARK": "disposable"
        }
    finally:
        proc.kill()
        proc.wait()


@supported
def test_a_gone_process_answers_none():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    time.sleep(0.05)
    for read in (
        memory.footprint,
        memory.peak_footprint,
        memory.parent_pid,
        memory.process_name,
        memory.argv,
    ):
        assert read(proc.pid) is None, read.__name__
    assert memory.environ_values(proc.pid, ["PATH"]) is None


def test_unsupported_platform_answers_none(monkeypatch):
    monkeypatch.setattr(memory, "_DARWIN", False)
    monkeypatch.setattr(memory, "_LINUX", False)
    assert memory.system_memory() == memory.SystemMemory()
    assert memory.all_pids() == []
    assert memory.footprint(os.getpid()) is None
    assert memory.peak_footprint(os.getpid()) is None
    assert memory.environ_values(os.getpid(), ["PATH"]) is None


def test_proportional_reads_pss_and_swappss_from_a_smaps_rollup():
    text = "Rss:   100 kB\nPss:    60 kB\nSwap:   10 kB\nSwapPss: 4 kB\n"
    assert memory._linux_proportional(text) == (60 + 4) * 1024
    assert memory._linux_proportional("Pss: 60 kB\nSwap: 10 kB\n") == 60 * 1024  # no SwapPss: Swap is not proportional
    assert memory._linux_proportional("Rss: 100 kB\n") is None  # an old kernel
    assert memory._linux_proportional(None) is None


def _fake_linux(monkeypatch, files):
    monkeypatch.setattr(memory, "_DARWIN", False)
    monkeypatch.setattr(memory, "_LINUX", True)
    monkeypatch.setattr(memory, "_read", lambda path: files.get(path.rsplit("/", 1)[1]))


STATUS = "VmRSS:   100 kB\nVmSwap:   10 kB\n"
ROLLUP = "Rss: 100 kB\nPss: 60 kB\nSwapPss: 4 kB\n"


def test_proportional_footprint_reads_the_rollup_on_linux(monkeypatch):
    _fake_linux(monkeypatch, {"status": STATUS, "smaps_rollup": ROLLUP})
    assert memory.footprint(7, proportional=True) == 64 * 1024
    assert memory.footprint(7) == 110 * 1024  # the plain figure is unchanged


def test_proportional_footprint_falls_back_without_a_rollup(monkeypatch):
    _fake_linux(monkeypatch, {"status": STATUS})
    assert memory.footprint(7, proportional=True) == 110 * 1024


def test_proportional_footprint_is_none_for_a_gone_process(monkeypatch):
    _fake_linux(monkeypatch, {"smaps_rollup": ROLLUP})
    assert memory.footprint(7, proportional=True) is None


def test_proportional_is_ignored_where_there_is_no_smaps(monkeypatch):
    monkeypatch.setattr(memory, "_LINUX", False)
    monkeypatch.setattr(memory, "_DARWIN", False)
    assert memory.footprint(os.getpid(), proportional=True) is None


