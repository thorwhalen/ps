"""Run a command under a memory cap and a low priority: a footprint watchdog.

Heavy model jobs (diarization, ASR, embeddings) on a shared machine should run niced
and be stopped when their memory passes a cap, so they are the first to go and never
push the machine into swap. macOS has no cgroups and does not enforce ``RLIMIT_AS``,
so the cap is a watchdog: every ``every`` seconds it sums the
:func:`ps.memory.footprint` of the command's whole process tree and kills the tree
(:func:`ps.util.kill_process_tree`, by pid: workers that lead sessions of their own
are reached too) when the sum passes ``max_bytes``.

What the cap is, and is not:

- It reads the *live* tree below the command (:func:`ps.util.descendants`). A worker
  whose parent died is reparented out of that tree and no longer counted; when the
  command exits, whatever it left in its session is killed.
- It samples: a job can pass the cap and grow by what it allocates in ``every``
  seconds before it is stopped.
- On Linux the footprint is ``VmRSS + VmSwap``, which counts memory shared between
  forked workers once per worker: the cap errs towards killing too early there.
- It needs a footprint reader (macOS, Linux); elsewhere it refuses to start rather
  than run without a cap.
- It cannot survive its own SIGKILL (the job, in a session of its own, would run on
  uncapped); SIGTERM and SIGHUP are handled: they kill the job too.

>>> import sys
>>> int(run_capped([sys.executable, "-c", "pass"], max_bytes=2**40, report=None))
0

From a shell: ``python -m ps capped --max-gb 8 -- python job.py``.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager
from typing import Any, Callable, Optional, Sequence

from ps.memory import footprint
from ps.util import NEW_PROCESS_GROUP, descendants, kill_process_tree

__all__ = ["run_capped", "CappedExit", "tree_footprint", "DFLT_NICE", "DFLT_EVERY_S"]

#: The lowest priority: the capped job yields to everything else on the machine.
DFLT_NICE = 19
#: Seconds between two readings of the tree's memory.
DFLT_EVERY_S = 2.0
_GIB = 2**30
#: Signals that end the watchdog: the job is killed with it, not left uncapped.
_TERMINATING = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)


class CappedExit(int):
    """The command's returncode (an ``int``: a negative one is a POSIX signal), plus what the watchdog saw.

    >>> done = CappedExit(0, peak_bytes=5, killed=False)
    >>> done == 0 and done.peak_bytes == 5 and not done.killed
    True
    """

    peak_bytes: int
    killed: bool

    def __new__(cls, returncode: int, *, peak_bytes: int, killed: bool):
        self = super().__new__(cls, returncode)
        self.peak_bytes, self.killed = peak_bytes, killed
        return self


class _Terminated(BaseException):
    """Raised by the SIGTERM/SIGHUP handler, so the job is killed on the way out."""


def tree_footprint(pid: int) -> int:
    """Bytes of memory the process ``pid`` and all it started cost (those readable); 0 if gone."""
    return sum(footprint(p) or 0 for p in [pid, *descendants(pid)])


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


@contextmanager
def _terminating_signals_raise():
    """For the block, SIGTERM and SIGHUP raise :class:`_Terminated` (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum, frame):
        raise _Terminated(signum)

    saved = {sig: signal.signal(sig, handler) for sig in _TERMINATING}
    try:
        yield
    finally:
        for sig, old in saved.items():
            signal.signal(sig, old)


def _validate(cmd, max_bytes, every, nice, stdout, stderr) -> None:
    if isinstance(cmd, (str, bytes)) or not len(cmd):
        raise ValueError(f"cmd is a non-empty list of arguments (no shell), not {cmd!r}")
    if not (isinstance(max_bytes, (int, float)) and max_bytes > 0 and math.isfinite(max_bytes)):
        raise ValueError(f"max_bytes is a positive number of bytes, not {max_bytes!r}")
    if not (isinstance(every, (int, float)) and every > 0 and math.isfinite(every)):
        raise ValueError(f"every is a positive number of seconds, not {every!r}")
    if nice is not None and nice < 0 and os.name != "nt" and os.geteuid() != 0:
        raise ValueError(f"nice={nice}: only a privileged process can raise priority")
    if subprocess.PIPE in (stdout, stderr):
        raise ValueError(
            "stdout/stderr=PIPE would stall the job on a full pipe, unread while "
            "the watchdog waits: pass a file, DEVNULL or None"
        )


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
) -> CappedExit:
    """Run ``cmd`` niced; kill its whole process tree if it passes ``max_bytes``; return its returncode.

    The result is an ``int`` (the returncode; a negative one is a POSIX signal) that
    also says ``.killed`` (the cap stopped it, not something else) and ``.peak_bytes``
    (the largest tree footprint sampled). ``cmd`` starts in a session of its own, so a
    Ctrl-C at the terminal does not reach it; an interrupt, SIGTERM or SIGHUP of this
    call kills the tree (and an interrupt is re-raised). When ``cmd`` exits, what it
    left behind in its session is killed. On exit, ``report`` receives one line with
    the peak and whether the cap killed it; ``None`` is silent.

    Args:
        cmd: The command and its arguments (a list: no shell).
        max_bytes: The cap on the tree's summed :func:`ps.memory.footprint`.
        nice: Niceness added on POSIX (``None``: unchanged); on Windows, a positive
            value starts it at below-normal priority.
        every: Seconds between readings (see the module note on sampling).
        stdout, stderr: As ``subprocess.Popen``, except ``PIPE`` (nothing would read it).
        report: Receives the exit line (default: stderr).
        measure: ``pid -> bytes`` of the tree (seam; default :func:`tree_footprint`).
        kill: ``process -> None`` that kills the tree (seam).

    Raises:
        NotImplementedError: on a platform with no footprint reader (the default
            ``measure`` would read 0 forever: a cap that never fires).
    """
    _validate(cmd, max_bytes, every, nice, stdout, stderr)
    if measure is tree_footprint and footprint(os.getpid()) is None:
        raise NotImplementedError(
            f"no memory footprint reader on {sys.platform}: run_capped would never "
            "fire. Pass measure= to supply one."
        )
    options: dict = dict(NEW_PROCESS_GROUP)
    if os.name == "nt" and nice:
        options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    peak, over = 0, False
    with _terminating_signals_raise():
        process = subprocess.Popen(list(cmd), stdout=stdout, stderr=stderr, **options)
        try:
            if nice is not None and os.name != "nt":
                try:
                    os.setpriority(os.PRIO_PROCESS, process.pid, min(19, os.getpriority(os.PRIO_PROCESS, 0) + nice))
                except OSError:  # it is already gone, or not ours to renice
                    pass
            while True:
                used = measure(process.pid)
                peak = max(peak, used)
                if used > max_bytes:
                    over = True
                    kill(process)
                    break
                try:
                    process.wait(timeout=every)
                    break
                except subprocess.TimeoutExpired:
                    continue
            process.wait()
            if not over:
                kill(process)  # what the command left behind in its session
        except BaseException:
            kill(process)
            process.wait()
            raise
    if report is not None:
        verdict = f"killed: over the {max_bytes / _GIB:.1f} GiB cap" if over else "done"
        report(f"ps capped: peak {peak / _GIB:.2f} GiB ({verdict})")
    return CappedExit(process.returncode, peak_bytes=peak, killed=over)
