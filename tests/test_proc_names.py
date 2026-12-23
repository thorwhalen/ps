"""``/proc`` text with a process name cut inside a multi-byte letter (Linux keeps 15
bytes of it), and a kill whose tree cannot be read. Portable: the folder is made here."""

import os
import subprocess
import sys

import pytest

from ps import util
from ps.capped import run_capped
from ps.memory import _kb_fields, _read

CUT_NAME = "a very long é".encode()[:-1]  # ends with half a letter
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]
posix_only = pytest.mark.skipif(os.name == "nt", reason="reads the tree on POSIX only")


@pytest.fixture
def proc(tmp_path):
    """A ``/proc`` where 7 (its name cut mid-letter) is the parent of 8."""
    rest = b" ".join(b"%d" % n for n in range(2, 22))
    for pid, name, parent in ((7, CUT_NAME, 1), (8, b"sh) (x", 7)):
        folder = tmp_path / str(pid)
        folder.mkdir()
        (folder / "stat").write_bytes(b"%d (%s) S %d %s" % (pid, name, parent, rest))
        (folder / "status").write_bytes(b"Name:\t%s\nVmRSS:\t  5 kB\n" % name)
    (tmp_path / "meminfo").write_text("")
    return tmp_path


def test_one_cut_name_does_not_hide_the_process_table(proc):
    assert util._linux_children_map(proc=proc) == {1: [7], 7: [8]}


def test_the_stat_of_a_process_with_a_cut_name_is_read(proc):
    assert util._linux_stat(7, proc=proc)[:2] == ["S", "1"]
    assert util._linux_stat(9, proc=proc) == []


def test_the_memory_of_a_process_with_a_cut_name_is_read(proc):
    assert _kb_fields(_read(proc / "7" / "status"))["VmRSS"] == 5 * 1024


@posix_only
def test_a_failed_measure_kills_the_job_even_when_its_tree_cannot_be_read(monkeypatch):
    started = []

    def unreadable(pid=None):
        raise UnicodeDecodeError("utf-8", b"\xc3", 0, 1, "unexpected end of data")

    def measure(pid):
        started.append(pid)
        return unreadable(pid)

    monkeypatch.setattr(util, "descendants", unreadable)
    try:
        with pytest.raises(UnicodeDecodeError):
            run_capped(SLEEP, max_bytes=2**40, measure=measure, report=None)
        with pytest.raises(ProcessLookupError):  # killed, and reaped
            os.kill(started[0], 0)
    finally:
        subprocess.call(
            ["kill", "-9", str(started[0])], stderr=subprocess.DEVNULL
        )
