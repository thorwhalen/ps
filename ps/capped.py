"""Run a command under a memory cap and a low priority: a footprint watchdog.

Heavy model jobs (diarization, ASR, embeddings) on a shared machine should run niced
and be stopped when their memory passes a cap, so they are the first to go and never
push the machine into swap. macOS has no cgroups and does not enforce ``RLIMIT_AS``,
so the cap is a watchdog: every ``every`` seconds it sums the
:func:`ps.memory.footprint` of the command's whole process tree and kills the tree
(:func:`ps.util.kill_process_tree`, by pid: workers that lead sessions of their own
are reached too) when the sum passes ``max_bytes``.

>>> import sys
>>> run_capped([sys.executable, "-c", "pass"], max_bytes=2**40, report=None)
0

From a shell: ``python -m ps capped --max-gb 8 -- python job.py``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any, Callable, Optional, Sequence

from ps.memory import footprint
from ps.util import NEW_PROCESS_GROUP, descendants, kill_process_tree

__all__ = ["run_capped", "tree_footprint", "DFLT_NICE", "DFLT_EVERY_S"]

#: The lowest priority: the capped job yields to everything else on the machine.
DFLT_NICE = 19
#: Seconds between two readings of the tree's memory.
DFLT_EVERY_S = 2.0
_GIB = 2**30
#: Windows' BELOW_NORMAL_PRIORITY_CLASS (``nice`` has no meaning there).
_WINDOWS_LOW_PRIORITY = 0x00004000


def tree_footprint(pid: int) -> int:
    """Bytes of memory the process ``pid`` and all it started cost (those readable); 0 if gone."""
    return sum(footprint(p) or 0 for p in [pid, *descendants(pid)])


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


def run_capped(
    cmd: Sequence[str],
    *,
    max_bytes: int,
    nice: Optional[int] = DFLT_NICE,
    every: float = DFLT_EVERY_S,
    stdout: Any = None,
    stderr: Any = None,
    report: Optional[Callable[[str], Any]] = _log_to_stderr,
    measure: Callable[[int], int] = tree_footprint,
    kill: Callable = kill_process_tree,
    sleep: Callable[[float], Any] = time.sleep,
) -> int:
    """Run ``cmd`` niced; kill its whole process tree if it passes ``max_bytes``; return its returncode.

    ``cmd`` starts in a session of its own, so a Ctrl-C at the terminal does not
    reach it; an interrupt of this call (``KeyboardInterrupt``) kills the tree and
    is re-raised. A command killed for its memory returns a negative returncode
    (the signal) on POSIX. On exit, ``report`` receives one line with the peak
    memory seen (and whether the cap killed it); ``None`` is silent.

    Args:
        cmd: The command and its arguments (no shell).
        max_bytes: The cap on the tree's summed :func:`ps.memory.footprint`.
        nice: Niceness added on POSIX (``None``: unchanged); on Windows, any value
            other than None starts it at below-normal priority.
        every: Seconds between readings. A job can pass the cap and grow by what it
            allocates in that time before it is stopped.
        stdout, stderr: As ``subprocess.Popen`` (default: inherited).
        report: Receives the exit line (default: stderr).
        measure: ``pid -> bytes`` of the tree (seam; default :func:`tree_footprint`).
        kill: ``process -> None`` that kills the tree (seam).
        sleep: Waits between readings (seam).
    """
    options: dict = dict(NEW_PROCESS_GROUP)
    if nice is not None:
        if os.name == "nt":
            options["creationflags"] = _WINDOWS_LOW_PRIORITY
        else:
            options["preexec_fn"] = lambda: os.nice(nice)
    process = subprocess.Popen(list(cmd), stdout=stdout, stderr=stderr, **options)
    peak, over = 0, False
    try:
        while process.poll() is None:
            used = measure(process.pid)
            peak = max(peak, used)
            if used > max_bytes:
                over = True
                kill(process)
                break
            sleep(every)
        process.wait()
    except BaseException:
        kill(process)
        process.wait()
        raise
    if report is not None:
        verdict = f"killed: over the {max_bytes / _GIB:.1f} GiB cap" if over else "done"
        report(f"ps capped: peak {peak / _GIB:.2f} GiB ({verdict})")
    return process.returncode
