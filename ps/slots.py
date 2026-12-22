"""Machine-wide job slots: at most ``n`` holders at once, across a user's processes.

A slot is an OS lock on one of the files ``slot-0`` ... ``slot-<n-1>`` of a lock
folder (the lock primitives are :mod:`ps.isolated`'s), so the kernel frees it when
the process holding it dies, however it dies. Every process of this user that names
the same folder shares the slots (the default is a per-user folder, or
``$PS_SLOT_DIR``). Callers with different ``n`` share the files and take the highest
free one first, so those allowing few are not starved by those allowing many.
Waiters poll, so there is no queue order. Removing the folder's files while they are
held (a ``/tmp`` cleaner, say) lets one job too many in.

A job that :func:`ps.run_capped` runs in a slot is told so (``$PS_SLOTS_HELD``):
a capped run inside it, asking for the same folder, takes no second slot, which
would deadlock once every slot was held by such a parent.

>>> import tempfile
>>> with tempfile.TemporaryDirectory() as folder:
...     with slot(2, lock_dir=folder, wait=False) as i:
...         print(i)
1
"""

from __future__ import annotations

import json
import math
import numbers
import os
import secrets
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from ps.isolated import _HELD_FILES, _is_file_at, _try_lock, _unlock

__all__ = ["slot", "NoFreeSlot", "SlotFolderError", "default_slot_dir"]

#: Environment variable naming the lock folder.
SLOT_DIR_ENV = "PS_SLOT_DIR"
#: JSON ``{folder: [number, token]}``: the slots held by a job's ancestors.
HELD_ENV = "PS_SLOTS_HELD"
#: Seconds between two tries while waiting for a slot.
DFLT_POLL_S = 2.0
#: A check of an inherited mark locks a slot for an instant: ``wait=False`` looks
#: once more after this many seconds before calling every slot taken.
_PROBE_GRACE_S = 0.01
_TOKEN_BYTES = 16


class NoFreeSlot(RuntimeError):
    """Every slot is taken, and the caller did not want to wait."""


class SlotFolderError(PermissionError):
    """The lock folder cannot serve: not a folder, not yours, not writable, or named
    by a relative ``$PS_SLOT_DIR``."""


def _expand_home(folder) -> Path:
    """``folder`` with ``~`` expanded."""
    try:
        return Path(folder).expanduser()
    except RuntimeError as e:  # "~someone": no such user
        raise SlotFolderError(f"cannot expand the slot folder {folder}: {e}") from e


def default_slot_dir() -> Path:
    """``$PS_SLOT_DIR`` (``~`` expanded), else ``/tmp/ps-slots-<uid>``.

    Not ``tempfile.gettempdir()`` on POSIX: that follows ``$TMPDIR``, and the slots
    are for the whole machine. (On Windows it is the user's temporary folder.)
    """
    given = os.environ.get(SLOT_DIR_ENV)
    if given:
        folder = _expand_home(given)
        if not folder.is_absolute():  # each working directory would get its own slots
            raise SlotFolderError(f"{SLOT_DIR_ENV} must be an absolute path: {given!r}")
        return folder
    if not hasattr(os, "getuid"):
        return Path(tempfile.gettempdir()) / "ps-slots"
    return Path(f"/tmp/ps-slots-{os.getuid()}")


def _log_to_stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _slot_folder(lock_dir=None) -> Path:
    """The absolute path of the lock folder named by ``lock_dir`` (None: default)."""
    if not lock_dir:
        return default_slot_dir()
    # not os.path.abspath, which drops ".." textually, wrongly after a symlink
    return _expand_home(lock_dir).absolute()


def _lock_folder(lock_dir) -> Path:
    """The folder, made if need be. The default one, at a guessable path in ``/tmp``,
    must be a real folder of this user that no one else can write to."""
    folder = _slot_folder(lock_dir)
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as e:
        raise SlotFolderError(f"cannot make the slot folder {folder}: {e}") from e
    if lock_dir or os.environ.get(SLOT_DIR_ENV) or not hasattr(os, "getuid"):
        return folder
    info = folder.lstat()
    if folder.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise SlotFolderError(
            f"{folder} is not a private folder of yours: set {SLOT_DIR_ENV} or lock_dir="
        )
    return folder


def _try_hold(path: Path) -> Optional[list]:
    """The held box of the lock file ``path``, or None when it is taken."""
    try:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
    except OSError as e:
        raise SlotFolderError(f"cannot open the slot file {path}: {e}") from e
    try:
        if _try_lock(fd):
            if _is_file_at(fd, path):
                held = [fd]
                _HELD_FILES.append(held)  # a forked child closes its copy
                return held
            _unlock(fd)
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


def _release(held: list) -> None:
    fd = held[0]
    if fd is None:  # a forked child, which already closed it
        return
    _HELD_FILES.remove(held)
    try:
        # no mark may count once the hold is over, whoever locks the file next
        with suppress(OSError):
            _write_token(fd, "\0" * 2 * _TOKEN_BYTES)
        _unlock(fd)
    finally:
        os.close(fd)


def _write_token(fd: int, token: str) -> None:
    # after byte 0, which is the one msvcrt locks
    os.lseek(fd, 1, os.SEEK_SET)
    os.write(fd, token.encode())
    os.lseek(fd, 0, os.SEEK_SET)


def _locked_by_a_holder(fd: int) -> bool:
    """Whether someone holds the slot open on ``fd``; leaves no lock behind.

    On POSIX a shared lock asks, so that two checks do not see each other as holders.
    """
    if os.name == "nt":
        if not _try_lock(fd):
            return True
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    _unlock(fd)
    return False


def _still_held(path: Path, token: str) -> bool:
    """Whether the slot file ``path`` is locked and was last taken with ``token``."""
    try:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False
    try:
        if not _locked_by_a_holder(fd):
            return False
        os.lseek(fd, 1, os.SEEK_SET)
        return os.read(fd, len(token)) == token.encode()
    finally:
        os.close(fd)


def _marks(env) -> dict:
    """``{folder: [number, token]}`` of the slots ``env`` says its ancestors hold."""
    try:
        marks = json.loads(env.get(HELD_ENV) or "{}")
    except ValueError:
        return {}
    return marks if isinstance(marks, dict) else {}


def _env_holding(folder: Path, env, mark: list) -> dict:
    """``env`` (None: this process's) saying which slot of ``folder`` is held for it.

    What this process was told stays told, even in an ``env`` built from scratch.
    """
    env = dict(os.environ if env is None else env)
    marks = {**_marks(os.environ), **_marks(env), os.path.realpath(folder): mark}
    env[HELD_ENV] = json.dumps(marks)
    return env


def _inherited(folder: Path) -> Optional[list]:
    """The mark of a slot of ``folder`` an ancestor still holds, else None.

    A mark outlives its slot in whatever escaped the job (a daemon): it counts only
    while that very hold lasts.
    """
    mark = _marks(os.environ).get(os.path.realpath(folder))
    try:
        number, token = mark
        if _still_held(folder / f"slot-{int(number)}", str(token)):
            return mark
    except (TypeError, ValueError):
        pass
    return None


@contextmanager
def _hold(
    n: int,
    *,
    wait: bool = True,
    lock_dir: Any = None,
    every: float = DFLT_POLL_S,
    report: Optional[Callable[[str], Any]] = _log_to_stderr,
) -> Iterator[tuple]:
    """:func:`slot`, yielding ``(number or None, mark)``: the mark names the hold."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"the number of slots is a positive integer, not {n!r}")
    if not (isinstance(every, numbers.Real) and every > 0 and math.isfinite(every)):
        raise ValueError(f"every is a positive number of seconds, not {every!r}")
    folder = _lock_folder(lock_dir)
    mark = _inherited(folder)
    if mark is not None:
        yield None, mark
        return
    announced = looked_again = False
    while True:
        folder = _lock_folder(lock_dir)  # again: it may have been removed
        for i in reversed(range(n)):
            held = _try_hold(folder / f"slot-{i}")
            if held is None:
                continue
            try:
                token = secrets.token_hex(_TOKEN_BYTES)
                _write_token(held[0], token)
                yield i, [i, token]
            finally:
                _release(held)
            return
        if not wait:
            if not looked_again:
                looked_again = True
                time.sleep(_PROBE_GRACE_S)
                continue
            raise NoFreeSlot(f"all {n} slots of {folder} are taken")
        if not announced and report is not None:
            report(f"ps: waiting for one of {n} slots in {folder} ...")
            announced = True
        time.sleep(every)


@contextmanager
def slot(
    n: int,
    *,
    wait: bool = True,
    lock_dir: Any = None,
    every: float = DFLT_POLL_S,
    report: Optional[Callable[[str], Any]] = _log_to_stderr,
) -> Iterator[Optional[int]]:
    """Hold one of ``n`` machine-wide slots for the block; yield its number.

    Inside a job that already runs in a slot of this folder, yield ``None`` and take
    none, *whatever* ``n`` asks: for a stricter limit inside a job, name another
    folder. Not re-entrant otherwise: a block that asks again for the only slot it
    holds waits for itself.

    Args:
        n: How many may hold a slot of this folder at once.
        wait: Queue for a slot; ``False`` raises :class:`NoFreeSlot` instead.
        lock_dir: The lock folder (default: :func:`default_slot_dir`).
        every: Seconds between tries while waiting.
        report: Receives one line if it has to wait; ``None`` is silent.
    """
    with _hold(n, wait=wait, lock_dir=lock_dir, every=every, report=report) as (
        number,
        _,
    ):
        yield number
