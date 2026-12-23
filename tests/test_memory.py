"""Tests for ps.memory against real processes (macOS and Linux; elsewhere it answers None)."""

import os
import subprocess
import sys
import sysconfig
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


def _own_arguments(command):
    """``command`` as far as it is ours: a macOS framework build of Python replaces the first."""
    return command[1:] if sysconfig.get_config_var("PYTHONFRAMEWORK") else command


def _made_up_env(**env):
    """What a child of ours needs to start, and nothing of ours: a failure can print it."""
    needed = {k: os.environ[k] for k in ("LD_LIBRARY_PATH",) if k in os.environ}
    return {**needed, **env}


@supported
def test_process_table():
    proc = _holder(1, env=_made_up_env(PS_MEMORY_MARK="disposable"))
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
    env = _made_up_env(PS_MEMORY_MARK="disposable", PS_MEMORY_SECRET="x")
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


def _procargs(path, args, env, *, argc=None):
    """A made-up KERN_PROCARGS2 buffer, laid out as the macOS kernel lays it out."""
    head = path + b"\0"
    head += b"\0" * (-len(head) % 8)
    count = len(args) if argc is None else argc
    strings = b"".join(s + b"\0" for s in [*args, *env])
    return count.to_bytes(4, sys.byteorder) + head + strings


@pytest.mark.parametrize("path", [b"/bin/" + b"x" * n for n in range(1, 10)])
@pytest.mark.parametrize(
    "args",
    [
        [b"tool", b"--tools", b""],
        [b"tool", b"", b"", b"last"],
        [b"", b"-c"],
        [b"", b""],
        [b"tool"],
        [],
    ],
)
def test_procargs_are_counted_with_their_empty_strings(path, args):
    raw = _procargs(path, args, [b"PS_MEMORY_MARK=a=b", b"", b"OTHER=1"])
    got_args, got_env = memory._parse_procargs2(raw)
    assert got_args == [a.decode() for a in args]
    assert got_env == ["PS_MEMORY_MARK=a=b", "OTHER=1"]


def test_a_cut_buffer_is_not_read():
    whole = _procargs(b"/bin/x", [b"tool", b"last"], [])
    assert memory._parse_procargs2(whole) == (["tool", "last"], [])
    assert memory._parse_procargs2(whole[:2]) is None
    assert memory._parse_procargs2(_procargs(b"/bin/x", [b"tool"], [], argc=5)) is None
    assert memory._parse_procargs2(b"\1\0\0\0" + b"x\0tool\0A=1\0") is None  # not padded


def test_a_title_over_all_the_arguments_is_counted_on():
    """A known limit, said in the docstrings: the buffer does not show the title's end."""
    raw = _procargs(b"/bin/x", [b"a title longer than its arguments"], [b"MADE=up"], argc=2)
    assert memory._parse_procargs2(raw) == (
        ["a title longer than its arguments", "MADE=up"],
        [],
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="the limit is macOS's")
@pytest.mark.parametrize("below,may_be_none", [(4000, False), (300, True)])
def test_arguments_near_the_kernels_limit_read_whole_or_not_at_all(below, may_be_none):
    # 300 below, they fit an exec, but not beside the path and the rest of the buffer
    room = os.sysconf("SC_ARG_MAX") - below
    code = "import time; print('ready', flush=True); time.sleep(60)"
    command = [sys.executable, "-c", code, "b" * room, "", "end"]
    try:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env={"MARK": "m"})
    except OSError:
        pytest.skip("this system does not start a process with so long a command line")
    try:
        assert proc.stdout.readline().strip() == "ready"
        argv, environ = memory.argv(proc.pid), memory.environ_values(proc.pid, ["MARK"])
        if not (may_be_none and argv is None):
            assert _own_arguments(argv) == _own_arguments(command)
            assert environ == {"MARK": "m"}
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize(
    "raw,expected",
    [(b"", []), (b"tool\0", ["tool"]), (b"tool\0--tools\0\0", ["tool", "--tools", ""]),
     (b"\0", [""]), (b"a title\0", ["a title"]), (b"cut", ["cut"])],
)
def test_a_linux_command_line_keeps_its_empty_arguments(raw, expected):
    assert memory._nul_strings(raw) == expected


@supported
@pytest.mark.parametrize("first", ["tool", ""])
@pytest.mark.parametrize("extra", [[""], ["", "last"], ["", ""]])
def test_argv_and_environ_of_a_process_with_empty_arguments(first, extra):
    # With no path as its first argument, Python has to be told where its library is.
    env = _made_up_env(PS_MEMORY_MARK="disposable", PYTHONHOME=sys.base_prefix)
    command = [first, "-c", _HOLD, "1", *extra]
    proc = subprocess.Popen(command, executable=sys.executable, stdout=subprocess.PIPE, text=True, env=env)
    try:
        assert proc.stdout.readline().strip() == "ready"
        assert _own_arguments(memory.argv(proc.pid)) == _own_arguments(command)
        assert memory.environ_values(proc.pid, ["PS_MEMORY_MARK"]) == {
            "PS_MEMORY_MARK": "disposable"
        }
    finally:
        proc.kill()
        proc.wait()
