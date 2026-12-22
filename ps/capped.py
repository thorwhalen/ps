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
- On Linux the tree's footprint is the proportional set size (``Pss + SwapPss``, each
  shared page charged once across its sharers), so forked workers are not counted
  once per worker; where ``smaps_rollup`` is unreadable it falls back to ``VmRSS +
  VmSwap``, which does, and the cap errs towards killing too early. The cost of the
  two errors is :data:`ERROR_COSTS`.
- It needs a footprint reader (macOS, Linux); elsewhere it refuses to start rather
  than run without a cap.
- It cannot survive its own SIGKILL (the job, in a session of its own, would run on
  uncapped). SIGTERM and SIGHUP kill the job too, then take the watchdog down as they
  would have (unless they were ignored, as under ``nohup``); only on the main thread,
  where signals can be handled.
- A process it cannot read (another user's) would count as 0 forever: it raises.

>>> import sys
>>> int(run_capped([sys.executable, "-c", "pass"], max_bytes=2**40, report=None, measure=lambda pid: 0))
0

From a shell: ``python -m ps capped --max-gb 8 -- python job.py``.
"""

from __future__ import annotations

import math
import numbers
import os
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Mapping, Optional, Sequence

from ps.memory import footprint
from ps.slots import _env_holding, _hold, default_slot_dir
from ps.util import NEW_PROCESS_GROUP, descendants, kill_process_tree

__all__ = [
    "run_capped",
    "CappedExit",
    "tree_footprint",
    "ERROR_COSTS",
    "DFLT_NICE",
    "DFLT_EVERY_S",
]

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
    >>> import pickle; pickle.loads(pickle.dumps(done)).peak_bytes
    5
    """

    peak_bytes: int
    killed: bool

    def __new__(cls, returncode: int, *, peak_bytes: int, killed: bool):
        self = super().__new__(cls, returncode)
        self.peak_bytes, self.killed = peak_bytes, killed
        return self

    def __getnewargs_ex__(self):  # pickle, copy
        return (int(self),), {"peak_bytes": self.peak_bytes, "killed": self.killed}

    def __repr__(self):
        return f"CappedExit({int(self)}, peak_bytes={self.peak_bytes}, killed={self.killed})"


class _Terminated(BaseException):
    """Raised by the SIGTERM/SIGHUP handler, so the job is killed on the way out."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


#: What each error of the watchdog costs, a wrong kill = 1 (data, for the job's owner to
#: revise; the defaults assume a shared machine where one runaway tree can freeze
#: everyone). A wrong kill loses the job's work; a missed kill risks the machine's
#: memory, so the cap errs towards killing. The proportional footprint moves errors
#: from wrong kills towards missed ones when the tree shares pages with processes
#: outside it (tmpfs, a weights file mapped by two jobs): their exit raises its share.
ERROR_COSTS = {
    "wrong_kill": 1,  # the tree was within the cap (shared pages counted twice, say)
    "missed_kill": 10,  # the tree was over the cap and kept running
}


def tree_footprint(pid: int) -> int:
    """Bytes of memory the process ``pid`` and all it started cost (those readable); 0 if gone.

    Proportional on Linux (:func:`ps.memory.footprint`), so shared pages count once.
    """
    return sum(footprint(p, proportional=True) or 0 for p in [pid, *descendants(pid)])


def _renice_group(pgid: int, nice: int) -> None:
    """Add ``nice`` to this process's niceness for every process of group ``pgid``.

    The job leads a session of its own, so its pid is its group id. A group (not
    ``PRIO_PROCESS`` on the pid) also reaches children forked before this runs, and on
    Linux every thread, where ``PRIO_PROCESS`` changes only the main one.
    """
    base = os.getpriority(os.PRIO_PROCESS, 0)
    try:
        os.setpriority(os.PRIO_PGRP, pgid, max(-20, min(19, base + int(nice))))
    except OSError:  # it is already gone, or not ours to renice
        pass


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr)


class _SignalGuard:
    """While active, SIGTERM and SIGHUP raise :class:`_Terminated`; :meth:`shield` ignores them (and SIGINT)."""

    def __init__(self):
        self.saved: dict = {}

    def install(self) -> None:
        def handler(signum, frame):
            self.shield()  # a second signal must not interrupt the cleanup
            raise _Terminated(signum)

        for sig in _TERMINATING:
            old = signal.getsignal(sig)
            if old is not signal.SIG_IGN:  # nohup and friends: stay ignored
                self.saved[sig] = signal.signal(sig, handler)

    def shield(self) -> None:
        for sig in (*_TERMINATING, signal.SIGINT):
            old = signal.signal(sig, signal.SIG_IGN)
            self.saved.setdefault(sig, old)

    def restore(self) -> None:
        for sig, old in self.saved.items():
            signal.signal(sig, old)
        self.saved = {}


@contextmanager
def _terminating_signals_raise():
    """For the block (main thread only), SIGTERM and SIGHUP end it with the job killed.

    After the block's cleanup, the previous handlers are back and the signal is sent
    again, so the caller dies of it as it would have (exit status 128 + signal), or
    runs the handler it had installed.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    guard = _SignalGuard()
    guard.install()
    try:
        yield guard
    except _Terminated as terminated:
        guard.restore()
        os.kill(os.getpid(), terminated.signum)
        raise  # reached only when the caller's own handler returned
    finally:
        guard.restore()


def _validate(cmd, max_bytes, every, nice, stdout, stderr) -> None:
    if isinstance(cmd, (str, bytes)) or not len(cmd):
        raise ValueError(
            f"cmd is a non-empty list of arguments (no shell), not {cmd!r}"
        )
    if not (
        isinstance(max_bytes, numbers.Real)
        and max_bytes > 0
        and math.isfinite(max_bytes)
    ):
        raise ValueError(f"max_bytes is a positive number of bytes, not {max_bytes!r}")
    if not (isinstance(every, numbers.Real) and every > 0 and math.isfinite(every)):
        raise ValueError(f"every is a positive number of seconds, not {every!r}")
    if nice is not None and not isinstance(nice, numbers.Integral):
        raise ValueError(f"nice is an integer, not {nice!r}")
    if nice is not None and int(nice) < 0 and os.name != "nt" and os.geteuid() != 0:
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
    cwd: Any = None,
    env: Optional[Mapping[str, str]] = None,
    slots: Optional[int] = None,
    wait: bool = True,
    slot_dir: Any = None,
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
        cwd: The folder the command starts in (as ``subprocess.Popen``).
        env: The command's *whole* environment (as ``subprocess.Popen``; ``None``
            inherits this one). To add variables: ``env={**os.environ, "K": "v"}``.
        slots: Run in one of this many machine-wide slots (:func:`ps.slots.slot`),
            shared by all who name the same ``slot_dir``; ``None``: no limit. The slot
            is this process's: killed with SIGKILL, it frees the slot while the job
            runs on. The command's environment says so (``$PS_SLOTS_HELD``), so a
            capped run inside it takes no second slot of that folder, whatever its
            own ``slots``.
        wait: With ``slots``, queue for one; ``False`` raises
            :class:`ps.slots.NoFreeSlot`.
        slot_dir: The slots' lock folder (default: :func:`ps.slots.default_slot_dir`).
        every: Seconds between readings (see the module note on sampling).
        stdout, stderr: As ``subprocess.Popen``, except ``PIPE`` (nothing would read it).
        report: Receives the exit line, and one while waiting for a slot (default:
            stderr).
        measure: ``pid -> bytes`` of the tree (seam; default :func:`tree_footprint`).
        kill: ``process -> None`` that kills the tree (seam).

    Raises:
        NotImplementedError: on a platform with no footprint reader (the default
            ``measure`` would read 0 forever: a cap that never fires).
    """
    if not isinstance(cmd, (str, bytes)):
        cmd = list(cmd)
    _validate(cmd, max_bytes, every, nice, stdout, stderr)
    if measure is tree_footprint and footprint(os.getpid()) is None:
        raise NotImplementedError(
            f"no memory footprint reader on {sys.platform}: run_capped would never "
            "fire. Pass measure= to supply one."
        )
    held = (
        nullcontext()
        if slots is None
        else _hold(slots, wait=wait, lock_dir=slot_dir, report=report)
    )
    options: dict = dict(NEW_PROCESS_GROUP)
    if os.name == "nt" and nice:
        options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    peak, over = 0, False
    process = None
    with held as hold, _terminating_signals_raise() as guard:
        try:
            if hold is not None:  # tell the job: a capped run inside it takes none
                env = _env_holding(slot_dir or default_slot_dir(), env, hold[1])
            process = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=stdout, stderr=stderr, **options
            )
            if nice is not None and os.name != "nt":
                _renice_group(process.pid, nice)
            while True:
                used = measure(process.pid)
                if used == 0 and measure is tree_footprint and process.poll() is None:
                    if footprint(process.pid) is None:  # another user's process, say
                        raise PermissionError(
                            f"cannot read the memory of process {process.pid}: "
                            "the cap would never fire"
                        )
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
            if guard is not None:
                guard.shield()  # nothing interrupts the cleanup
            if (
                process is not None
            ):  # (a signal inside Popen itself can still leave a child)
                kill(process)
                process.wait()
            raise
    if report is not None:
        verdict = f"killed: over the {max_bytes / _GIB:.1f} GiB cap" if over else "done"
        report(f"ps capped: peak {peak / _GIB:.2f} GiB ({verdict})")
    return CappedExit(process.returncode, peak_bytes=peak, killed=over)
