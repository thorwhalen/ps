"""Tests for ps.util.wait_and_reap: what a process started is killed however the process
ends (on its own, by a crash, on timeout), and a recycled pid is never mistaken for it."""

import ctypes
import os
import signal
import subprocess
import sys
import time
import warnings
from contextlib import suppress

import pytest

import ps.util
from ps.util import NEW_PROCESS_GROUP, start_time, wait_and_reap

pytestmark = pytest.mark.skipif(
    not (sys.platform == "darwin" or sys.platform.startswith("linux")),
    reason="the tree is read from macOS libproc or Linux /proc",
)

# Starts a sleeper (in a session of its own when argv[1] == "own", else in this
# process's group), writes its pid to argv[2], lingers argv[3] s, then exits with 3
# without cleaning up -- as a crash does.
PARENT = """
import os, subprocess, sys, time
w = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                     start_new_session=sys.argv[1] == "own")
with open(sys.argv[2] + ".tmp", "w") as f:
    f.write(str(w.pid))
os.replace(sys.argv[2] + ".tmp", sys.argv[2])
time.sleep(float(sys.argv[3]))
os._exit(3)
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    if sys.platform.startswith("linux"):  # a zombie counts as gone
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(out.stdout.strip()) and not out.stdout.strip().startswith("Z")


def _gone_soon(pid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def _start(tmp_path, where, linger):
    pidfile = tmp_path / "worker.pid"
    child = subprocess.Popen(
        [sys.executable, "-c", PARENT, where, str(pidfile), str(linger)],
        **NEW_PROCESS_GROUP,
    )
    return child, pidfile


def _worker(pidfile):
    return int(pidfile.read_text())


@pytest.fixture
def cleanup():
    pids = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def test_a_worker_in_its_own_session_dies_when_the_child_exits_on_its_own(
    tmp_path, cleanup
):
    child, pidfile = _start(tmp_path, "own", linger=1.0)
    assert wait_and_reap(child, timeout=30, interval=0.05) == 3
    worker = _worker(pidfile)
    cleanup.append(worker)
    assert _gone_soon(worker)


def test_an_orphan_in_the_childs_own_group_dies_too(tmp_path, cleanup):
    # linger 0: the child may exit before any reading; its group still reaches the orphan
    child, pidfile = _start(tmp_path, "group", linger=0)
    assert wait_and_reap(child, timeout=30, interval=5) == 3
    worker = _worker(pidfile)
    cleanup.append(worker)
    assert _gone_soon(worker)


def test_without_it_the_worker_outlives_the_child(tmp_path, cleanup):
    """The failure wait_and_reap is for (so the tests above test something)."""
    child, pidfile = _start(tmp_path, "own", linger=0.5)
    assert child.wait(timeout=30) == 3
    worker = _worker(pidfile)
    cleanup.append(worker)
    assert not _gone_soon(worker, timeout=1.0)


def _wait_for(path, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.05)


def test_on_timeout_the_tree_is_killed_and_the_timeout_raised(tmp_path, cleanup):
    child, pidfile = _start(tmp_path, "own", linger=120)
    _wait_for(pidfile)  # a slow runner may take seconds to get this far
    cleanup.append(_worker(pidfile))
    with pytest.raises(subprocess.TimeoutExpired):
        wait_and_reap(child, timeout=0.5, interval=0.05)
    assert child.returncode is not None
    assert _gone_soon(_worker(pidfile))


def test_an_interrupted_wait_still_kills_everything(tmp_path, cleanup, monkeypatch):
    """Ctrl-C does not reach a child in its own session: the wait must clean up."""
    child, pidfile = _start(tmp_path, "own", linger=120)
    _wait_for(pidfile)
    cleanup.append(_worker(pidfile))
    real_wait = child.wait
    calls = []

    def interrupted(timeout=None):
        if not calls:
            calls.append(timeout)
            time.sleep(0.5)  # the watch sees the worker
            raise KeyboardInterrupt
        return real_wait(timeout=timeout)

    monkeypatch.setattr(child, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        wait_and_reap(child, timeout=30, interval=0.05)
    assert _gone_soon(child.pid)
    assert _gone_soon(_worker(pidfile))


def test_a_child_that_exits_between_the_timeout_and_the_kill(
    tmp_path, cleanup, monkeypatch
):
    """Its worker is re-parented by the time the tree is read: only the watch finds it."""
    child, pidfile = _start(tmp_path, "own", linger=1.5)
    real = ps.util.kill_process_tree

    def late(process):  # the child finishes exiting before the kill reads its tree
        process.wait()
        real(process)

    monkeypatch.setattr(ps.util, "kill_process_tree", late)
    with pytest.raises(subprocess.TimeoutExpired):
        wait_and_reap(child, timeout=0.8, interval=0.05)
    worker = _worker(pidfile)
    cleanup.append(worker)
    assert _gone_soon(worker)


def test_a_pid_now_owned_by_another_process_is_spared(tmp_path, cleanup, monkeypatch):
    child, pidfile = _start(tmp_path, "own", linger=1.0)
    readings = {}
    real = ps.util._recorded_start_time

    def recycled(pid):  # real while the child runs; after, every pid is someone else's
        if child.returncode is None:
            readings[pid] = real(pid)
            return readings[pid]
        return ("someone", "else")

    monkeypatch.setattr(ps.util, "_recorded_start_time", recycled)
    assert wait_and_reap(child, timeout=30, interval=0.05) == 3
    worker = _worker(pidfile)
    cleanup.append(worker)
    assert worker in readings  # it was seen ...
    assert not _gone_soon(worker, timeout=1.0)  # ... and spared


def test_a_worker_left_in_the_callers_own_group_dies_but_the_caller_does_not(
    tmp_path, cleanup
):
    """No NEW_PROCESS_GROUP: the worker shares the caller's group, which is never killed whole."""
    pidfile = tmp_path / "worker.pid"
    child = subprocess.Popen([sys.executable, "-c", PARENT, "group", str(pidfile), "1.0"])
    assert wait_and_reap(child, timeout=30, interval=0.05) == 3
    cleanup.append(_worker(pidfile))
    assert _gone_soon(_worker(pidfile))
    assert _alive(os.getpid())


def test_a_bad_timeout_is_refused_before_waiting():
    child = subprocess.Popen([sys.executable, "-c", "pass"], **NEW_PROCESS_GROUP)
    with pytest.raises(TypeError):
        wait_and_reap(child, timeout="5")
    with pytest.raises(ValueError):
        wait_and_reap(child, interval=0)
    child.wait()


def test_start_time_tells_two_processes_apart():
    a = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    time.sleep(0.05)
    b = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        assert start_time(a.pid) is not None
        assert start_time(a.pid) == start_time(a.pid)
        assert start_time(a.pid) != start_time(b.pid)
    finally:
        a.kill(), b.kill(), a.wait(), b.wait()
    assert start_time(a.pid) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_start_time_answers_none_for_a_zombie_only():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert start_time(child.pid) is not None
        child.kill()
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # ended, not collected
        assert start_time(child.pid) is None
    finally:
        child.kill()
        child.wait()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_start_time_still_answers_when_only_the_first_thread_has_ended():
    code = (
        "import ctypes, threading, time; "
        "threading.Thread(target=time.sleep, args=(30,)).start(); "
        "ctypes.CDLL(None).pthread_exit(None)"
    )
    child = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with open(f"/proc/{child.pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    break
            time.sleep(0.02)
        else:
            pytest.skip("the first thread did not end here")
        assert start_time(child.pid) is not None
    finally:
        child.kill()
        child.wait()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_zombie_is_still_remembered_by_the_reaper():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        before = ps.util._recorded_start_time(child.pid)
        child.kill()
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        assert ps.util._recorded_start_time(child.pid) == before is not None
    finally:
        child.kill()
        child.wait()


_PR_SET_CHILD_SUBREAPER = 36  # linux/prctl.h


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_group_of_an_uncollected_worker_is_still_killed(tmp_path, monkeypatch):
    pidfile, memberfile = tmp_path / "worker", tmp_path / "member"
    worker = (
        "import subprocess, sys, time; "
        "m = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "open(sys.argv[1], 'w').write(str(m.pid)); time.sleep(0.6)"
    )
    parent = (
        "import os, subprocess, sys, time; "
        "w = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[3]], "
        "start_new_session=True); "
        "open(sys.argv[2], 'w').write(str(w.pid)); time.sleep(1.5); "
        "os._exit(0)"  # never collects: a normal exit would, as Popen is torn down
    )
    child = subprocess.Popen(
        [sys.executable, "-c", parent, worker, str(pidfile), str(memberfile)]
    )
    real = ps.util.descendants

    def only_the_worker(pid=None):  # the group member is never seen on its own
        return [p for p in real(pid) if pidfile.exists() and str(p) == pidfile.read_text()]

    monkeypatch.setattr(ps.util, "descendants", only_the_worker)
    # adopt orphans, so the worker stays a zombie instead of being collected by init
    prctl = ctypes.CDLL(None).prctl
    assert prctl(_PR_SET_CHILD_SUBREAPER, 1) == 0
    try:
        wait_and_reap(child, timeout=30, interval=0.05)
        assert _gone_soon(int(memberfile.read_text()))
    finally:
        prctl(_PR_SET_CHILD_SUBREAPER, 0)
        for pid in (pidfile, memberfile):  # collect what was adopted
            with suppress(OSError, ValueError):
                os.kill(int(pid.read_text()), signal.SIGKILL)
                os.waitpid(int(pid.read_text()), 0)


def test_a_child_is_killed_when_no_watcher_can_be_started(monkeypatch):
    import threading

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], **NEW_PROCESS_GROUP
    )
    monkeypatch.setattr(threading.Thread, "start", no_thread)
    try:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            wait_and_reap(child, timeout=30)
        assert child.returncode is not None
    finally:
        child.kill()
        child.wait()


def _sleeper(seconds):
    return subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({seconds})"], **NEW_PROCESS_GROUP
    )


@pytest.mark.parametrize("recovers", [False, True])
def test_a_tree_that_cannot_be_read_is_said(monkeypatch, recovers):
    """One missed reading is made up for by the next: only the last one counts."""
    real, calls = ps.util.descendants, []

    def unreadable(pid=None):
        calls.append(pid)
        if recovers and len(calls) > 1:
            return real(pid)
        raise PermissionError("no process table")

    monkeypatch.setattr(ps.util, "descendants", unreadable)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        assert wait_and_reap(_sleeper(0.5), timeout=30, interval=0.05) == 0
    assert len(calls) > 1
    said = [str(w.message) for w in said if "no process table" in str(w.message)]
    assert len(said) == (0 if recovers else 1)


def test_a_worker_whose_start_time_can_no_longer_be_read_is_named(
    tmp_path, cleanup, monkeypatch
):
    child, pidfile = _start(tmp_path, "own", linger=1.0)
    real = ps.util._recorded_start_time
    monkeypatch.setattr(
        ps.util,
        "_recorded_start_time",
        lambda pid: real(pid) if child.returncode is None else None,
    )
    with pytest.warns(UserWarning, match="when these processes started") as said:
        assert wait_and_reap(child, timeout=30, interval=0.05) == 3
    worker = _worker(pidfile)
    cleanup.append(worker)
    assert f"[{worker}]" in str(said[0].message)
    assert not _gone_soon(worker, timeout=1.0)  # named, and spared


def test_a_worker_that_ended_by_itself_is_not_warned_about():
    code = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(.4)'])"
    child = subprocess.Popen([sys.executable, "-c", code], **NEW_PROCESS_GROUP)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert wait_and_reap(child, timeout=30, interval=0.05) == 0


@pytest.mark.parametrize("linger", [120, 1.0], ids=["timeout", "ends by itself"])
def test_a_warning_made_an_error_stops_no_kill(tmp_path, cleanup, monkeypatch, linger):
    """The tree is read while the child runs, and cannot be when it is time to kill."""
    child, pidfile = _start(tmp_path, "own", linger=linger)
    _wait_for(pidfile)
    worker = _worker(pidfile)
    cleanup.append(worker)
    real, seen = ps.util.descendants, []

    def unreadable_later(pid=None):
        if seen:
            raise PermissionError("no process table")
        found = real(pid)
        seen.extend(p for p in found if p == worker)
        return found

    monkeypatch.setattr(ps.util, "descendants", unreadable_later)
    timed_out = linger > 100
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(subprocess.TimeoutExpired if timed_out else UserWarning):
            wait_and_reap(child, timeout=0.6 if timed_out else 30, interval=0.05)
    assert child.returncode is not None
    assert _gone_soon(worker)


def test_an_orphan_of_the_group_is_killed_though_a_survivors_warning_is_an_error(
    tmp_path, cleanup, monkeypatch
):
    child, pidfile = _start(tmp_path, "group", linger=0.5)
    _wait_for(pidfile)
    cleanup.append(_worker(pidfile))
    # the watcher never saw the orphan; what it did see cannot be killed quietly
    monkeypatch.setattr(ps.util, "descendants", lambda pid=None: [os.getpid()])

    def warns(survivors):
        raise UserWarning("made an error")

    monkeypatch.setattr(ps.util, "_kill_survivors", warns)
    with pytest.raises(UserWarning):
        wait_and_reap(child, timeout=30, interval=0.05)
    assert _gone_soon(_worker(pidfile))


def test_on_macos_only_the_reaper_asks_for_zombies(monkeypatch):
    """libproc answers for a zombie only when its third argument says so."""
    asked = []

    class Lib:
        def proc_pidinfo(self, pid, flavour, or_zombie, buf, size):
            asked.append(or_zombie)
            return size

    monkeypatch.setattr(ps.util, "_LIBPROC", [Lib()])
    monkeypatch.setattr(sys, "platform", "darwin")
    ps.util._recorded_start_time(1), start_time(1)
    assert asked == [1, 0]
