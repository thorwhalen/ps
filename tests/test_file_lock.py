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
def test_a_forked_child_can_take_the_lock_once_the_parent_lets_go(tmp_path):
    """The child inherits neither the thread's hold nor the open lock file."""
    path = tmp_path / "x.lock"
    entered, release = threading.Event(), threading.Event()

    def hold():
        with _file_lock(path, timeout_s=5):
            entered.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert entered.wait(5)
        read, write = os.pipe()
        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                os.read(read, 1)  # until the parent has released
                with _file_lock(path, timeout_s=2):
                    status = 0
            finally:
                os._exit(status)
        release.set()
        thread.join()
        os.write(write, b"x")
        assert os.waitpid(pid, 0)[1] == 0
        os.close(read)
        os.close(write)
    finally:
        release.set()
        thread.join()
