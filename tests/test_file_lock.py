"""The build lock, on every platform it claims (ps#35): runs on Windows too."""

import os
import subprocess
import sys
import threading

import pytest

from ps.isolated import _file_lock

_HOLD = """
import sys
from pathlib import Path
from ps.isolated import _file_lock
with _file_lock(Path(sys.argv[1]), timeout_s=5):
    print("held", flush=True)
    sys.stdin.read()
"""


def test_another_process_is_kept_out_until_the_holder_ends(tmp_path):
    path = tmp_path / "x.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(TimeoutError, match="another process"):
            with _file_lock(path, timeout_s=0.3):
                pass
        holder.kill()  # the OS drops the lock of a dead holder
        holder.wait()
        with _file_lock(path, timeout_s=10):
            pass
    finally:
        holder.kill()
        holder.wait()


def test_the_lock_is_taken_again_after_release(tmp_path):
    for _ in range(3):
        with _file_lock(tmp_path / "x.lock", timeout_s=1):
            pass


def test_asking_again_from_the_holding_thread_fails_at_once(tmp_path):
    path = tmp_path / "x.lock"
    with _file_lock(path, timeout_s=600):
        with pytest.raises(RuntimeError, match="not re-entrant"):
            with _file_lock(path, timeout_s=600):
                pass
    with _file_lock(path, timeout_s=1):
        pass


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_does_not_inherit_a_threads_hold(tmp_path):
    path = tmp_path / "x.lock"
    entered, release = threading.Event(), threading.Event()

    def hold():
        with _file_lock(tmp_path / "other.lock", timeout_s=5):
            entered.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert entered.wait(5)
        with _file_lock(path, timeout_s=1):
            pid = os.fork()
            if pid == 0:  # the child: the OS lock is shared, the thread lock is not
                status = 1
                try:
                    from ps import isolated

                    assert isolated._THREAD_LOCKS == {}
                    status = 0
                finally:
                    os._exit(status)
        assert os.waitpid(pid, 0)[1] == 0
    finally:
        release.set()
        thread.join()
