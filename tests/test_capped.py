"""Tests for ps.capped and ``python -m ps capped``: a command killed when its tree passes a memory cap."""

import os
import signal
import subprocess
import sys
import time

import pytest

import ps
from ps.__main__ import main
from ps.capped import CappedExit, run_capped, tree_footprint
from ps.memory import footprint
from ps.util import descendants, kill_process_tree

readable = pytest.mark.skipif(
    footprint(os.getpid()) is None, reason="no footprint reader on this platform"
)
posix_only = pytest.mark.skipif(os.name == "nt", reason="signals and nice are POSIX")
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]
ROOT = os.path.dirname(os.path.dirname(ps.__file__))
HOG = "import time; x = bytearray(300 * 2**20); x[::4096] = b'1' * len(x[::4096]); time.sleep(60)"
# a parent that starts a hog child (in a session of its own), then idles
HOG_PARENT = (
    "import subprocess, sys, time; "
    f"subprocess.Popen([sys.executable, '-c', {HOG!r}], start_new_session=True); time.sleep(60)"
)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_a_command_under_the_cap_returns_its_code_and_what_was_seen():
    lines = []
    code = run_capped(
        [sys.executable, "-c", "raise SystemExit(3)"], max_bytes=2**40, report=lines.append,
        measure=lambda pid: 1,
    )
    assert code == 3 and isinstance(code, CappedExit) and not code.killed
    assert "done" in lines[0] and "killed" not in lines[0]


def test_the_cap_kills_the_command_and_says_so():
    kills, lines = [], []

    def kill(process):
        kills.append(process.pid)
        process.kill()

    code = run_capped(
        SLEEP, max_bytes=100, measure=lambda pid: 101, kill=kill, report=lines.append
    )
    assert len(kills) == 1 and code != 0 and code.killed and code.peak_bytes == 101
    assert "killed" in lines[0]


def test_it_reads_the_tree_at_every_interval_while_under_the_cap():
    readings = []
    code = run_capped(
        [sys.executable, "-c", "import time; time.sleep(0.6)"],
        max_bytes=10,
        measure=lambda pid: readings.append(pid) or 5,
        every=0.1,
        report=None,
    )
    assert code == 0 and len(readings) >= 3 and code.peak_bytes == 5


def test_a_fast_command_does_not_wait_a_whole_interval():
    started = time.monotonic()
    run_capped([sys.executable, "-c", "pass"], max_bytes=2**40, every=30, report=None, measure=lambda pid: 1)
    assert time.monotonic() - started < 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cmd": "echo hi"},
        {"cmd": []},
        {"max_bytes": 0},
        {"max_bytes": float("nan")},
        {"every": 0},
        {"every": -1},
        {"stdout": subprocess.PIPE},
    ],
)
def test_bad_arguments_start_nothing(kwargs):
    args = {"cmd": SLEEP, "max_bytes": 2**30, **kwargs}
    with pytest.raises(ValueError):
        run_capped(args.pop("cmd"), report=None, **args)


def test_a_platform_without_a_reader_refuses_instead_of_running_uncapped(monkeypatch):
    monkeypatch.setattr("ps.capped.footprint", lambda pid: None)
    with pytest.raises(NotImplementedError, match="footprint"):
        run_capped(SLEEP, max_bytes=2**30, report=None)


@readable
@posix_only
def test_a_real_memory_hog_and_its_child_are_killed():
    pids = []

    def measure(pid):
        pids.extend(descendants(pid))
        return tree_footprint(pid)

    code = run_capped(
        [sys.executable, "-c", HOG_PARENT], max_bytes=150 * 2**20, every=0.2,
        measure=measure, report=None,
    )
    assert code.killed and code < 0
    assert pids and all(_wait_dead(p) for p in pids)


@readable
@posix_only
def test_what_the_command_left_behind_is_killed_when_it_exits():
    script = (
        "import subprocess, sys; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(p.pid, flush=True)"
    )
    out = subprocess.run(
        [sys.executable, "-m", "ps", "capped", "--max-gb", "4", "--", sys.executable, "-c", script],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT},
    )
    orphan = int(out.stdout.split()[0])
    assert _wait_dead(orphan)


@readable
def test_tree_footprint_counts_the_children():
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
        # more than any one of them alone (shared pages are charged proportionally on
        # Linux, so the sum is not twice one process: the child shares the interpreter)
        alone = [footprint(p, proportional=True) or 0 for p in [parent.pid, *kids]]
        assert tree_footprint(parent.pid) > max(alone)
        assert tree_footprint(2**22 + 7) == 0  # no such process
    finally:
        kill_process_tree(parent)
        parent.wait()


@posix_only
def test_an_interrupted_watchdog_kills_the_job():
    seen = []

    def measure(pid):
        seen.append(pid)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_capped(SLEEP, max_bytes=2**30, measure=measure, report=None)
    assert seen and _wait_dead(seen[0])


@posix_only
def test_the_command_runs_niced_and_exit_codes_pass_through():
    run = lambda *argv: subprocess.run(  # noqa: E731
        [sys.executable, "-m", "ps", "capped", "--max-gb", "1", *argv],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT},
    )
    out = run("--nice", "7", "--", sys.executable, "-c", "import os; print(os.nice(0))")
    assert out.returncode == 0 and out.stdout.strip() == str(min(19, 7 + os.nice(0)))
    assert run("--", sys.executable, "-c", "raise SystemExit(3)").returncode == 3
    assert run("--", "no-such-command-ps").returncode == 127


def test_main_needs_a_command_and_sensible_numbers(capsys):
    with pytest.raises(SystemExit) as e:
        main(["capped", "--max-gb", "1"])
    assert e.value.code == 2 and "needs a command" in capsys.readouterr().err
    for bad in ("nan", "inf", "0", "-3"):
        with pytest.raises(SystemExit) as e:
            main(["capped", "--max-gb", bad, "--", "true"])
        assert e.value.code == 2


def _wait_dead(pid, timeout=10):
    deadline = time.monotonic() + timeout
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not _alive(pid)


def test_the_result_survives_pickle_and_copy():
    import copy
    import pickle

    done = CappedExit(-9, peak_bytes=7, killed=True)
    for back in (pickle.loads(pickle.dumps(done)), copy.deepcopy(done)):
        assert back == -9 and back.peak_bytes == 7 and back.killed


@posix_only
def test_sigterm_to_the_watchdog_kills_the_job_and_ends_it_as_sigterm_would():
    watchdog = subprocess.Popen(
        [sys.executable, "-m", "ps", "capped", "--max-gb", "4", "--", sys.executable, "-c",
         "import os, time; print(os.getpid(), flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": ROOT},
    )
    try:
        job = int(watchdog.stdout.readline())
        watchdog.send_signal(signal.SIGTERM)
        assert watchdog.wait(30) == -signal.SIGTERM  # no traceback, not exit 1
        assert _wait_dead(job)
    finally:
        watchdog.stdout.close()


@posix_only
def test_a_second_signal_does_not_interrupt_the_cleanup_kill():
    code = """
import os, signal, sys, threading
from ps.capped import run_capped
def slow_kill(process):
    os.kill(os.getpid(), signal.SIGTERM)  # a second signal, mid-cleanup
    from ps.util import kill_process_tree
    kill_process_tree(process)
print("go", flush=True)
threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
run_capped([sys.executable, "-c", "import os, time; print(os.getpid(), flush=True); time.sleep(60)"],
           max_bytes=2**40, kill=slow_kill, report=None, every=0.1, stdout=sys.stdout)
"""
    watchdog = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": ROOT},
    )
    try:
        assert watchdog.stdout.readline().strip() == "go"
        job = int(watchdog.stdout.readline())
        watchdog.wait(30)
        assert _wait_dead(job)
    finally:
        watchdog.stdout.close()


@posix_only
def test_a_signal_the_caller_ignored_stays_ignored():
    code = """
import signal, sys, os, threading
from ps.capped import run_capped
signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as under nohup
threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGHUP)).start()
code = run_capped([sys.executable, "-c", "import time; time.sleep(1.5)"], max_bytes=2**40, every=0.1, report=None)
print("rc", int(code), flush=True)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": ROOT},
    )
    assert out.stdout.strip() == "rc 0"


def test_run_capped_is_reachable_from_the_package():
    assert ps.run_capped is run_capped and "run_capped" in dir(ps)


def test_tree_footprint_asks_for_the_proportional_figure(monkeypatch):
    from ps import capped

    seen = []
    monkeypatch.setattr(capped, "descendants", lambda pid: [pid + 1])
    monkeypatch.setattr(capped, "footprint", lambda p, **kw: seen.append((p, kw)) or 5)
    assert capped.tree_footprint(10) == 10
    assert seen == [(10, {"proportional": True}), (11, {"proportional": True})]


def test_nice_accepts_any_integral_type_and_still_rejects_floats():
    import numbers

    class Two:  # what a numpy integer is, without numpy: registered, not a subclass of int
        def __int__(self):
            return 2

    numbers.Integral.register(Two)
    with pytest.raises(ValueError, match="nice is an integer"):
        run_capped([sys.executable, "-c", "pass"], max_bytes=2**40, nice=7.0, report=None)
    if os.name != "nt":
        code = run_capped([sys.executable, "-c", "pass"], max_bytes=2**40, nice=Two(), report=None, measure=lambda pid: 1)
        assert code == 0


@posix_only
def test_renicing_a_group_reaches_a_child_forked_before(tmp_path):
    from ps.capped import _renice_group

    ready, out = tmp_path / "ready", tmp_path / "out"
    child = (
        "import os, time, pathlib; pathlib.Path({r!r}).write_text('up')\n"
        "while not os.path.exists({o!r} + '.go'): time.sleep(0.02)\n"
        "pathlib.Path({o!r}).write_text(str(os.nice(0)))"
    ).format(r=str(ready), o=str(out))
    parent = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    job = subprocess.Popen([sys.executable, "-c", parent], start_new_session=True)
    try:
        deadline = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        _renice_group(job.pid, 5)  # the child already exists
        (tmp_path / "out.go").write_text("")
        job.wait(20)
        assert int(out.read_text()) == min(19, os.nice(0) + 5)
    finally:
        kill_process_tree(job)
        job.wait()


def test_a_missing_command_raises_cleanly():
    with pytest.raises(FileNotFoundError):
        run_capped(["no-such-binary-ps-37"], max_bytes=2**40, report=None, measure=lambda pid: 1)


def test_cwd_and_env_are_the_commands(tmp_path):
    code = (
        "import os; open('out.txt', 'w').write("
        "os.environ['PS_TEST_VAR'] + ' ' + str('PS_TEST_OUTER' in os.environ))"
    )
    env = {k: v for k, v in os.environ.items() if k != "PS_TEST_OUTER"}
    os.environ["PS_TEST_OUTER"] = "1"
    try:
        done = run_capped(
            [sys.executable, "-c", code],
            max_bytes=2**40,
            cwd=tmp_path,
            env={**env, "PS_TEST_VAR": "hi"},
            report=None,
            measure=lambda pid: 1,
        )
    finally:
        del os.environ["PS_TEST_OUTER"]
    assert done == 0 and (tmp_path / "out.txt").read_text() == "hi False"
