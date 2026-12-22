"""Machine-wide job slots: at most ``n`` holders at once, across processes.

A slot is an exclusive ``flock`` on one of the files ``slot-0`` ... ``slot-<n-1>``
of a lock folder, so the kernel frees it when the process holding it dies, however
it dies. Every process that names the same folder shares the slots (the default is a
per-user folder under ``/tmp``, or ``$PS_SLOT_DIR``). Callers with different ``n``
share the files: one asking for 2 slots only ever takes the first two. Waiters poll,
so there is no queue order. POSIX only.

>>> import tempfile
>>> with tempfile.TemporaryDirectory() as folder:  # doctest: +SKIP (POSIX)
...     with slot(2, lock_dir=folder) as i:
...         print(i)
0
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

__all__ = ["slot", "NoFreeSlot", "default_slot_dir"]

#: Environment variable naming the lock folder.
SLOT_DIR_ENV = "PS_SLOT_DIR"
#: Seconds between two tries while waiting for a slot.
DFLT_POLL_S = 2.0


class NoFreeSlot(RuntimeError):
    """Every slot is taken, and the caller did not want to wait."""


def default_slot_dir() -> Path:
    """``$PS_SLOT_DIR``, else ``/tmp/ps-slots-<uid>``.

    Not ``tempfile.gettempdir()``: that follows ``$TMPDIR``, and the slots are for
    the whole machine.
    """
    return Path(os.environ.get(SLOT_DIR_ENV) or f"/tmp/ps-slots-{os.getuid()}")


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _lock_folder(lock_dir) -> Path:
    """The folder, made if need be. The default one, at a guessable path in ``/tmp``,
    must be this user's own real folder (another user could have put it there)."""
    given = lock_dir or os.environ.get(SLOT_DIR_ENV)
    folder = Path(lock_dir) if lock_dir else default_slot_dir()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not given and (folder.is_symlink() or folder.stat().st_uid != os.getuid()):
        raise PermissionError(
            f"{folder} is not a folder of yours: set {SLOT_DIR_ENV} or lock_dir="
        )
    return folder


@contextmanager
def slot(
    n: int,
    *,
    wait: bool = True,
    lock_dir: Any = None,
    every: float = DFLT_POLL_S,
    report: Optional[Callable[[str], Any]] = _log_to_stderr,
) -> Iterator[int]:
    """Hold one of ``n`` machine-wide slots for the block; yield its number.

    Args:
        n: How many may hold a slot of this folder at once.
        wait: Queue for a slot; ``False`` raises :class:`NoFreeSlot` instead.
        lock_dir: The lock folder (default: :func:`default_slot_dir`).
        every: Seconds between tries while waiting.
        report: Receives one line if it has to wait; ``None`` is silent.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"the number of slots is a positive integer, not {n!r}")
    try:
        import fcntl
    except ImportError:
        raise NotImplementedError(
            f"machine-wide slots need flock, which {sys.platform} has not"
        ) from None
    folder = _lock_folder(lock_dir)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    announced = False
    while True:
        for i in range(n):
            # not inheritable (Python's default): the job does not keep the slot
            fd = os.open(folder / f"slot-{i}", flags, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            except BaseException:
                os.close(fd)
                raise
            try:
                yield i
            finally:
                os.close(fd)  # closing releases the lock
            return
        if not wait:
            raise NoFreeSlot(f"all {n} slots of {folder} are taken")
        if not announced and report is not None:
            report(f"ps: waiting for one of {n} slots in {folder} ...")
            announced = True
        time.sleep(every)
