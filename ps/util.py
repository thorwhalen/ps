"""Utils"""

import functools
import os
import re
from contextlib import suppress
from math import isinf, isnan
from shlex import quote as shlex_quote, split as shlex_split
from subprocess import PIPE, Popen, TimeoutExpired
from itertools import chain
from collections import defaultdict
from typing import Dict, Union
from collections.abc import Iterable, Callable
from warnings import warn
from functools import partial

# How long to keep draining a killed process's pipes before giving up on them.
# A killed child can leave grandchildren holding the write end, in which case
# draining would block for as long as *they* live -- the very hang a timeout is
# there to prevent.
_REAP_TIMEOUT = 1.0

# Dropping our end of a pipe another thread may still be reading is safe on POSIX,
# where ``Popen.communicate`` drains in the calling thread, but not on Windows,
# where it drains in reader threads: ``close()`` would then block on the stream's
# buffer lock for as long as the read does -- exactly the hang we are avoiding.
# On Windows we therefore leave the pipes to those (daemon) reader threads.
_CAN_CLOSE_PIPES_MID_READ = os.name != "nt"

Identifier = str  # but satisfying str.isidentifier
IdentifierCommandDict = dict[Identifier, str]
IdentifiedCommands = Union[
    Iterable[Identifier], IdentifierCommandDict, Callable[..., IdentifierCommandDict]
]


class ProcessError(OSError):
    """To be raised when running a command yields an error"""


class ProcessTimeout(ProcessError):
    """To be raised when a command did not finish within its allotted time"""


def raise_process_error(stderr):
    raise ProcessError(stderr.decode())


def simple_run_command(cmd, *, strip_output=True):
    with os.popen(cmd) as stream:
        output = stream.read()
    if strip_output:
        output = output.strip()
    return output


def strip(x):
    return x.strip()


def _validated_timeout(timeout):
    """``timeout``, validated: a non-negative number of seconds, or ``None``.

    Both ``None`` and an infinite timeout mean "wait forever" -- ``float('inf')``
    is a natural way to spell "no limit", but ``subprocess`` cannot consume it.

    >>> _validated_timeout(None) is _validated_timeout(float('inf')) is None
    True
    >>> _validated_timeout(2.5)
    2.5

    Anything that could not bound a wait is rejected up front, before a process
    exists to be leaked by the failure:

    >>> _validated_timeout('5')
    Traceback (most recent call last):
      ...
    TypeError: timeout should be a number of seconds, or None. Got: '5'
    >>> _validated_timeout(-1)
    Traceback (most recent call last):
      ...
    ValueError: timeout should be a non-negative number of seconds, or None. Got: -1
    """
    if timeout is None:
        return None
    if not isinstance(timeout, (int, float)):
        raise TypeError(
            f"timeout should be a number of seconds, or None. Got: {timeout!r}"
        )
    if isnan(timeout) or timeout < 0:
        raise ValueError(
            f"timeout should be a non-negative number of seconds, or None. "
            f"Got: {timeout!r}"
        )
    return None if isinf(timeout) else timeout


#: ``Popen`` arguments that start a process as the leader of its own group, so
#: :func:`kill_process_tree` can take its descendants down with it. On POSIX that
#: is a new session: the process also leaves the terminal's process group, so a
#: Ctrl-C or SIGHUP sent to the terminal does not reach it, and if the host is
#: killed outright (SIGKILL) the process is not killed with it.
NEW_PROCESS_GROUP = {} if os.name == "nt" else {"start_new_session": True}


_LIBPROC: list = []


def _libproc():
    """macOS's libproc, loaded once (``None`` if it cannot be found)."""
    import ctypes
    import ctypes.util

    if not _LIBPROC:
        path = ctypes.util.find_library("proc")
        lib = ctypes.CDLL(path) if path else None
        if lib is not None:
            lib.proc_pidinfo.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
        _LIBPROC.append(lib)
    return _LIBPROC[0]


def _darwin_children(pid: int) -> list:
    import ctypes

    lib = _libproc()
    if lib is None:
        return []
    buf = (ctypes.c_int * 4096)()  # proc_listchildpids returns a count of pids
    n = lib.proc_listchildpids(int(pid), buf, ctypes.sizeof(buf))
    return [p for p in buf[: max(n, 0)] if p > 0]


# struct proc_bsdinfo (sys/proc_info.h): 136 bytes; pbi_start_tvsec, pbi_start_tvusec
# (two uint64) sit at offset 120. Flavour PROC_PIDTBSDINFO is 3.
_PROC_PIDTBSDINFO, _BSDINFO_SIZE, _BSDINFO_START = 3, 136, 120


def _darwin_start_time(pid: int, *, or_zombie=False):
    import ctypes
    import struct

    lib = _libproc()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(_BSDINFO_SIZE)
    n = lib.proc_pidinfo(
        int(pid), _PROC_PIDTBSDINFO, int(or_zombie), buf, _BSDINFO_SIZE
    )
    if n != _BSDINFO_SIZE:
        return None
    return struct.unpack_from("QQ", buf.raw, _BSDINFO_START)


# ---- Windows: the process table through kernel32 (no process started) ----------------

_TH32CS_SNAPPROCESS = 0x2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_PROCESS_TERMINATE = 0x0001


@functools.lru_cache(maxsize=None)
def _kernel32():
    """kernel32 with the signatures used here (Windows only).

    Built once: a new ctypes struct (and ``POINTER`` to it) per call would grow
    ctypes' pointer-type cache for the life of the process.
    """
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    for name in ("Process32FirstW", "Process32NextW"):
        getattr(k, name).argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
        getattr(k, name).restype = wintypes.BOOL
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [
        ctypes.POINTER(wintypes.FILETIME)
    ] * 4
    k.GetProcessTimes.restype = wintypes.BOOL
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.GetExitCodeProcess.restype = wintypes.BOOL
    k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k.TerminateProcess.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    return ctypes, wintypes, k, PROCESSENTRY32W


def _windows_children_map() -> dict:
    """Parent pid -> child pids, from one Toolhelp snapshot of the process table."""
    ctypes, _wintypes, k, entry_type = _kernel32()
    snap = k.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:  # INVALID_HANDLE_VALUE
        return {}
    tree: dict = {}
    try:
        entry = entry_type()
        entry.dwSize = ctypes.sizeof(entry)
        ok = k.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.th32ProcessID:
                tree.setdefault(entry.th32ParentProcessID, []).append(
                    entry.th32ProcessID
                )
            ok = k.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k.CloseHandle(snap)
    return tree


def _windows_created(handle):
    """Creation time (100 ns ticks) of the live process behind ``handle``, else ``None``."""
    ctypes, wintypes, k, _ = _kernel32()
    code = wintypes.DWORD()
    if k.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != _STILL_ACTIVE:
        return None  # exited; someone still holds a handle to it
    times = [wintypes.FILETIME() for _ in range(4)]
    if not k.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return None
    created = times[0]
    return (created.dwHighDateTime << 32) | created.dwLowDateTime


def _windows_start_time(pid: int):
    """Process creation time (100 ns ticks), or ``None`` if gone or not readable."""
    _ctypes, _wintypes, k, _ = _kernel32()
    handle = k.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        return _windows_created(handle)
    finally:
        k.CloseHandle(handle)


def _windows_terminate(pid: int, started) -> None:
    """Terminate ``pid`` if it is still the process that started at ``started``,
    checked on the handle that kills it, so a recycled pid is never hit."""
    _ctypes, _wintypes, k, _ = _kernel32()
    access = _PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED_INFORMATION
    handle = k.OpenProcess(access, False, int(pid))
    if not handle:
        return
    try:
        if _windows_created(handle) == started:
            k.TerminateProcess(handle, 1)
    finally:
        k.CloseHandle(handle)


def start_time(pid: int):
    """When process ``pid`` started, as an opaque value to compare, or ``None`` if unknown.

    Two readings are equal only for the same process, so a pid that now belongs to a
    later process can be told apart from the one first seen under it. Starts no
    process: ``proc_pidinfo`` on macOS, ``/proc/<pid>/stat`` on Linux,
    ``GetProcessTimes`` on Windows; ``None`` for a process that is gone (on Linux and
    macOS that includes a zombie: ended, but not yet collected by its parent), and always
    ``None`` elsewhere.

    >>> import os, sys
    >>> mine = start_time(os.getpid())
    >>> mine == start_time(os.getpid())
    True
    >>> mine is not None or sys.platform not in ("darwin", "linux", "win32")
    True
    """
    import sys

    if sys.platform == "darwin":
        return _darwin_start_time(pid)
    if not sys.platform.startswith("linux"):
        return _recorded_start_time(pid)
    fields = _linux_stat(pid)
    if len(fields) <= 19:
        return None
    # fields[0] is the state, fields[17] the number of threads: a process whose first
    # thread has ended also reads "Z", but its other threads still run
    if fields[0] in ("Z", "X") and int(fields[17]) <= 1:
        return None
    return fields[19]  # field 22: starttime, in ticks


def _linux_stat(pid: int, *, proc="/proc") -> list:
    """``/proc/<pid>/stat`` from the state field on, or ``[]`` when unreadable."""
    try:
        # Linux cuts the command name at 15 bytes, which can split a letter
        with open(f"{proc}/{int(pid)}/stat", errors="replace") as f:
            stat = f.read()
    except OSError:
        return []
    # the name may hold spaces and parentheses: the state follows the last ')'
    return stat[stat.rfind(")") + 2 :].split()


def _recorded_start_time(pid: int):
    """:func:`start_time`, but still answering for a zombie: an ended process whose
    process group may hold others, which :func:`wait_and_reap` has to find."""
    import sys

    if os.name == "nt":
        return _windows_start_time(pid)
    if sys.platform.startswith("linux"):
        fields = _linux_stat(pid)
        return fields[19] if len(fields) > 19 else None
    if sys.platform == "darwin":
        return _darwin_start_time(pid, or_zombie=True)
    return None


def _linux_children_map(*, proc="/proc") -> dict:
    """Parent pid -> child pids, from one scan of ``/proc``."""
    tree = {}
    for entry in os.listdir(proc):
        if not entry.isdigit():
            continue
        fields = _linux_stat(int(entry), proc=proc)
        if len(fields) > 1:  # else it exited while we looked
            tree.setdefault(int(fields[1]), []).append(int(entry))
    return tree


def descendants(pid=None) -> list:
    """The live process ids below ``pid`` (default: this process), children first.

    Starts no process: ``proc_listchildpids`` on macOS, one scan of ``/proc`` on
    Linux, one Toolhelp snapshot on Windows; an empty list elsewhere. Windows keeps a
    process's parent pid after the parent exits, and reuses pids, so there a process
    created before its recorded parent is not counted as its child.

    >>> import subprocess, sys
    >>> child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    >>> sys.platform not in ("darwin", "linux", "win32") or child.pid in descendants()
    True
    >>> child.kill(); _ = child.wait()
    """
    import sys

    pid = os.getpid() if pid is None else pid
    if pid <= 0:
        raise ValueError(f"descendants needs a process id, not {pid}")
    if sys.platform == "darwin":
        children = _darwin_children
    elif sys.platform.startswith("linux"):
        tree = _linux_children_map()
        children = lambda p: tree.get(p, [])  # noqa: E731
    elif os.name == "nt":
        tree = _windows_children_map()

        def children(p):
            # A recorded parent pid may now be another process: keep only children
            # created after it (pid reuse), and none whose times cannot be read.
            born = start_time(p)
            if born is None:
                return []
            kids = []
            for kid in tree.get(p, []):
                kid_born = start_time(kid)
                if kid != p and kid_born is not None and kid_born >= born:
                    kids.append(kid)
            return kids

    else:
        return []
    found, frontier, visited = [], [pid], {pid}
    while frontier:
        # Recorded parent pids can form a cycle after pid reuse: visit each once.
        kids = [kid for kid in children(frontier.pop(0)) if kid not in visited]
        visited.update(kids)
        found += kids
        frontier += kids
    return found


def _signal_tree(pids, sig, *, own_group) -> None:
    """Send ``sig`` to the groups ``pids`` lead or belong to, but only to the processes
    themselves when they are in ``own_group`` (the caller's: never signalled whole)."""
    groups, loose = set(), []
    for pid in pids:
        if pid <= 1:
            continue
        try:
            group = os.getpgid(pid)
        except OSError:  # gone, or not ours to look at
            continue
        if group == own_group:
            loose.append(pid)
        elif group > 1:
            groups.add(group)
    for group in groups:
        try:
            os.killpg(group, sig)
        except OSError:
            pass
    for pid in loose:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def kill_process_tree(process):
    """Kill ``process`` and everything it spawned, including processes in sessions of their own.

    On POSIX the tree below a live ``process`` is read first (:func:`descendants`),
    every process in it is stopped (so none can start another), the tree is read
    again, and then every process group found is killed (``ps.isolated`` workers,
    say, which lead groups of their own); processes in the caller's own group are
    killed one by one, never the group, and the caller itself is never signalled.
    ``process``'s own group is killed too, reaching orphans it left behind,
    provided ``process`` was started with :data:`NEW_PROCESS_GROUP`.

    Limits: a process that starts a session of its own between the two reads is
    killed but its children may escape; when the tree cannot be read, only ``process``
    and its group are killed, with a warning that says so; and when ``process`` had already been
    reaped, its group is killed only if its pid is not alive (alive, it is another
    process now). A reused pid whose new owner made a group, forked and exited
    is not told apart from orphans of ``process``: rare, as pids cycle slowly.

    On Windows ``taskkill /T`` follows the tree from a live ``process``; children it
    left behind when it exited cannot be found that way. ``process`` itself is
    killed in any case.
    """
    if os.name == "nt":
        if process.poll() is None:
            from subprocess import DEVNULL, call

            try:
                call(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    stdout=DEVNULL,
                    stderr=DEVNULL,
                )
            except OSError:
                pass
    else:
        import signal

        reaped = process.returncode is not None
        own, me = os.getpgrp(), os.getpid()
        if not reaped:
            _kill_trees([process.pid])
        if not reaped or not _pid_alive(process.pid):
            try:  # orphans still in the group (its id cannot be reused while it has members)
                if process.pid not in (own, me):
                    os.killpg(process.pid, signal.SIGKILL)
            except OSError:  # no such group (all gone, or not started as a leader)
                pass
    if process.poll() is None:
        process.kill()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # alive, not ours
        return True
    return True


def _kill_trees(roots) -> None:
    """Stop ``roots`` and everything below them, read the trees again, and kill every
    group found (POSIX); the caller is never signalled, nor its group as a whole."""
    import signal

    own, me = os.getpgrp(), os.getpid()
    unread = {}  # root -> why its tree could not be read

    def tree():
        found = list(roots)
        for root in roots:
            try:
                found += descendants(root)
            except Exception as e:  # noqa: BLE001 - this must not spare the root
                unread[root] = e
        return [p for p in dict.fromkeys(found) if p != me]

    first = everything = tree()
    try:
        _signal_tree(first, signal.SIGSTOP, own_group=own)
        everything = list(dict.fromkeys(first + tree()))
    finally:  # whatever happens, nothing is left stopped
        _signal_tree(everything, signal.SIGKILL, own_group=own)
    for root, error in unread.items():
        warn(
            f"Killed process {root} and its group, but could not read what it started "
            f"({error!r}): a process in a session of its own may still be running"
        )


def _kill_survivors(survivors) -> None:
    """Kill the ``(pid, start time)`` survivors and what they started.

    On POSIX, their trees and the groups they lead. On Windows, each by handle after
    checking its start time on that handle: ``taskkill /T`` would follow recorded
    parent pids into recycled ones, and the watcher's record already holds the tree.
    """
    if os.name != "nt":
        _kill_trees([pid for pid, _ in survivors])
        return
    for pid, started in survivors:
        _windows_terminate(pid, started)


def wait_and_reap(process, *, timeout=None, interval=0.25):
    """Wait for ``process`` to exit, then kill whatever it started that outlived it.

    :func:`kill_process_tree` reads the tree below a *live* process, so it cannot
    help once the process has ended on its own (a crash, an ``os._exit``), or ended
    between a timeout and the kill: by then its children have been re-parented and
    are in nobody's tree. So while waiting, a thread reads the tree every
    ``interval`` seconds and remembers each descendant with its :func:`start_time`.
    However ``process`` ends, the remembered ones still alive under the same start
    time (not a later process given a recycled pid) are killed, with their own
    descendants and the groups they lead (``ps.isolated`` workers lead sessions of
    their own); so are orphans left in ``process``'s own group, provided it was
    started with :data:`NEW_PROCESS_GROUP`. Everything ``process`` started is taken
    to be its to clean up: do not use this for a process that is meant to leave a
    daemon behind.

    Returns the exit code. On timeout, kills the tree (:func:`kill_process_tree`)
    and the survivors, then raises ``subprocess.TimeoutExpired``.

    Limits: a descendant that starts and is orphaned within one ``interval`` is not
    seen (only its group, if it stayed in ``process``'s); a process whose start time
    cannot be read (another user's: one started through ``sudo``, say) is never killed
    as a survivor. On POSIX a warning names one whose start time could be read earlier,
    and on Linux another says when the last reading of the tree failed. On Windows the
    tree is read from the process table, and below a process only while its start time
    can be read; each survivor is terminated by handle after its start time is checked
    again. There is no process group there to reach orphans the watcher never saw.

    >>> import subprocess, sys
    >>> child = subprocess.Popen([sys.executable, "-c", "pass"], **NEW_PROCESS_GROUP)
    >>> wait_and_reap(child, timeout=30)
    0
    """
    import threading

    timeout = _validated_timeout(timeout)
    if not interval > 0:
        raise ValueError(
            f"interval should be a positive number of seconds. Got: {interval!r}"
        )
    seen = set()  # (pid, start time) pairs: a recycled pid is a new pair
    unread = None  # why the last reading of the tree failed, if it did
    stop = threading.Event()

    def watch():
        nonlocal unread
        while process.returncode is None:  # once reaped, its pid may be someone else's
            try:
                for pid in descendants(process.pid):
                    started = _recorded_start_time(pid)
                    if started is not None:
                        seen.add((pid, started))
                unread = None
            except Exception as e:  # noqa: BLE001 - a missed reading must not break the wait
                unread = e
            if stop.wait(interval):
                return

    watcher = threading.Thread(target=watch, name="wait_and_reap", daemon=True)

    def reap():
        stop.set()
        with suppress(RuntimeError):  # it never started
            watcher.join()
        now = {pid: _recorded_start_time(pid) for pid, _ in seen}
        survivors = [(pid, t) for pid, t in seen if now[pid] == t]
        try:
            if survivors:
                _kill_survivors(survivors)
        finally:  # its warning may have been made an error
            kill_process_tree(process)  # orphans in its group; ``process`` if alive
        # not on Windows: there ``os.kill(pid, 0)`` is no question but a Ctrl-C
        unsure = [
            p for p, t in now.items() if t is None and os.name != "nt" and _pid_alive(p)
        ]
        if unread is not None:
            warn(
                f"Could not read what process {process.pid} started ({unread!r}): "
                "a process in a session of its own may still be running"
            )
        if unsure:
            warn(
                f"Could not read when these processes started, so they were not killed: "
                f"{unsure}. Process {process.pid} may have started them"
            )

    try:
        watcher.start()
        code = process.wait(timeout=timeout)
    except BaseException:  # a timeout, and Ctrl-C too: the child is in its own session
        # a warning made an error must not hide why the wait ended, nor stop the clean-up
        with suppress(Warning):
            kill_process_tree(process)
        try:
            process.wait(timeout=_REAP_TIMEOUT)
        except TimeoutExpired:  # stuck in the kernel: leave it, the kill is sent
            pass
        with suppress(Warning):
            reap()
        raise
    reap()
    return code


def _kill_and_reap(process, *, reap_timeout=_REAP_TIMEOUT, kill=None):
    """Kill ``process`` and let go of its pipes, without blocking the caller.

    ``Popen.communicate`` drains the pipes, but a killed child can leave
    grandchildren holding their write ends, in which case draining blocks for as
    long as *those* live -- the very hang a timeout is there to prevent. So the
    drain is bounded, and we fall back to dropping our own ends of the pipes
    (where that is safe -- see ``_CAN_CLOSE_PIPES_MID_READ``) and collecting the
    already-killed direct child.

    By default only the direct child is killed: anything *it* spawned is not ours
    to find, and outlives the call. Pass ``kill=kill_process_tree`` (for a process
    started with :data:`NEW_PROCESS_GROUP`) to kill its descendants too.
    """
    if kill is None:
        process.kill()
    else:
        kill(process)
    try:
        process.communicate(timeout=reap_timeout)
        return
    except TimeoutExpired:
        pass
    if _CAN_CLOSE_PIPES_MID_READ:
        for stream in filter(None, (process.stdin, process.stdout, process.stderr)):
            stream.close()
    try:
        process.wait(timeout=reap_timeout)
    except TimeoutExpired:
        pass


def run(
    *args,
    timeout=None,
    on_error=raise_process_error,
    egress=strip,
    stdout=PIPE,
    stderr=PIPE,
    **kwargs,
):
    """
    A parametrizable way to run shell commands.

    :param args: The "command" or "instruction" to run.
    It can be the same string you'd type in the console, or parts of it. Every part is
    split as a POSIX shell would: quote what must stay whole (``shlex.quote``).
    :param timeout: Maximum number of seconds to wait for the command to finish.
    ``None`` (the default) waits forever, as it always has, and so does ``inf``.
    When the command overruns, the command's own process is killed and a
    ``ProcessTimeout`` (a ``ProcessError``, therefore an ``OSError``) is raised.
    Note that processes the command itself spawned are not ours to find, so they
    are not killed with it.
    :param on_error: A function to be called on the stderr generated by running the
    command, if the stderr is not empty.
    :param egress: A function to call on the stdout. The output of this function is
    what will be returned to the user.
    :param stdout, stderr, kwargs: Extra ``subprocess.Popen`` arguments.
    :return: The output of running the command.

    Works somewhat like the `subprocess.run
    <https://docs.python.org/3/library/subprocess.html#subprocess.run>`_ function,
    but with different defaults, as well as the additional arguments `on_error` and
    `egress`.

    >>> output = run('pwd')
    >>> os.path.isdir(output)  # verify that output is indeed a valid directory path
    True

    Also very important difference with ``subprocess.run``:
    You don't specify a LIST of tokenized arguments here:
    You can specify the full (string) command or parts of it as a sequence of strings:

    >>> assert run('echo hello world') == run('echo', 'hello', 'world') == b'hello world'

    Note that ``run`` will return ``bytes`` of the output, stripped of extremal
    newlines. The argument that does the stripping is ``egress``.
    You can use this argument to do something else with the output.
    For example, if you want to to cast the output to a ``str``, strip it, then
    print it, you could specify this in the ``egress``:

    >>> run('echo hello world', egress=lambda x: print(x.decode().strip()))
    hello world

    ``run``'s purpose in life is designed to be curried.
    That is, you can use ``functools.partial`` to make your own specialized
    functions that use shell scripts as their backend.

    >>> from functools import partial
    >>> stripped_str = lambda x: x.decode().strip()
    >>> pwd = partial(run, 'pwd', egress=stripped_str)
    >>> ls_la = partial(run, 'ls', '-la', egress=lambda x: print(stripped_str(x)))
    >>> current_dir = pwd()
    >>> os.path.isdir(current_dir)
    True
    >>> ls_la(current_dir)  # doctest: +SKIP
    total 56
    drwxr-xr-x@  7 Thor.Whalen  staff   224 Sep 23 12:12 .
    drwxr-xr-x@ 11 Thor.Whalen  staff   352 Sep 23 11:33 ..
    -rw-r--r--@  1 Thor.Whalen  staff    48 Sep 22 12:47 __init__.py
    -rw-r--r--@  1 Thor.Whalen  staff  4649 Sep 23 11:33 base.py
    -rw-r--r--@  1 Thor.Whalen  staff   348 Sep 22 12:38 raw.py
    -rw-r--r--@  1 Thor.Whalen  staff  8980 Sep 23 12:12 util.py

    """
    timeout = _validated_timeout(timeout)
    args = list(chain.from_iterable(map(shlex_split, args)))
    process = Popen(args, stdout=stdout, stderr=stderr, **kwargs)
    try:
        output, error = process.communicate(timeout=timeout)
    except TimeoutExpired:
        _kill_and_reap(process)
        # ``from None``: the internal TimeoutExpired adds a second stack without
        # adding information -- the message below already says everything.
        raise ProcessTimeout(f"Timed out after {timeout}s: {' '.join(args)}") from None
    except BaseException:
        # Anything else out of ``communicate`` (a KeyboardInterrupt, say) would
        # otherwise leave the command running and its pipes open.
        _kill_and_reap(process)
        raise
    if error:
        return on_error(error)
    else:
        return egress(output)


def str_if_bytes(x, encoding="utf-8", errors="strict"):
    if isinstance(x, bytes):
        x = x.decode(encoding, errors)
    return x


def print_text_egress(
    output, *, encoding="utf-8", errors="strict", end="\n", file=None
):
    """
    Decodes output and prints it (with control on decoder and printing).
    A useful ``egress`` argument for the ``run`` function.
    """
    return print(str_if_bytes(output, encoding, errors), end=end, file=file)


is_executable_path = partial(os.access, mode=os.X_OK)

#: Used when ``PATHEXT`` is not set (it always is on a real Windows machine).
DFLT_PATHEXT = ".COM;.EXE;.BAT;.CMD"


def _windows_executable_extensions(pathext: str | None = None) -> tuple[str, ...]:
    """Lower-cased extensions Windows treats as runnable, from ``PATHEXT``.

    >>> _windows_executable_extensions(".COM;.EXE;;.Bat")
    ('.com', '.exe', '.bat')
    """
    if pathext is None:
        pathext = os.environ.get("PATHEXT") or DFLT_PATHEXT
    return tuple(ext.lower() for ext in pathext.split(";") if ext)


def is_executable_file(path, *, windows: bool | None = None, pathext=None) -> bool:
    """Is ``path`` a file the OS would run as a command?

    On POSIX that is a file with the execute bit. On Windows ``os.access(X_OK)``
    ignores the mode (it is true for any readable file), so the extension must be
    listed in ``PATHEXT`` instead. ``windows`` and ``pathext`` default to the
    current platform and environment; they exist so both rules are testable anywhere.

    >>> is_executable_file('/no/such/file')
    False
    """
    if not os.path.isfile(path):  # directories are also "executable" on POSIX
        return False
    if windows is None:
        windows = os.name == "nt"
    if windows:
        return str(path).lower().endswith(_windows_executable_extensions(pathext))
    return is_executable_path(path)


def is_executable_according_to_which(string: str):
    """
    Says if a string is an executable command according to the (linux) which command.

    That is, it will try resolving finding the executable file with a ``which COMMAND``
    command, deciding the ``COMMAND`` is indeed an executable if, and only if, ``which``
    comes back with something.


    Note that ``string`` is treated as a single command name, not as a shell
    fragment: it is quoted before being handed to the shell, so metacharacters in
    it are never interpreted (and never executed).

    See: https://linuxize.com/post/linux-which-command

    """
    return bool(simple_run_command(f"which {shlex_quote(string)}", strip_output=True))


# See options for getting available commands here:
# https://stackoverflow.com/questions/948008/linux-command-to-list-all-available-commands-and-aliases
def local_commands(verbose=False):
    """
    Get a list of available commands (strings).

    The function will look at all folders listed in the PATH environment variables,
    and gather all filenames of files therein (in first level of folder only) that
    are executable. "Executable" is the execute bit on POSIX and a ``PATHEXT``
    extension on Windows (see :func:`is_executable_file`).

    Essentially do what the command:
    ``ls $(echo $PATH | tr ':' ' ') | grep -v '/' | grep . | sort``
    would, with deduplication.


    """

    def _keep_only_existing_paths(dirpaths, verbose=False):
        dirpaths = set(filter(None, dirpaths))
        existing_dirpaths = set(filter(os.path.isdir, dirpaths))
        if non_existing_dirs := (set(dirpaths) - existing_dirpaths):
            _non_existing_dirs = "\n\t" + "\n\t".join(non_existing_dirs)
            if verbose:
                warn(
                    "These paths were in your PATH environment variable, but were not "
                    f"found as directories:{_non_existing_dirs}"
                )
        return sorted(existing_dirpaths)

    def _executables_of_dir(dirpath):
        for filename in os.listdir(dirpath):
            filepath = os.path.join(dirpath, filename)
            if is_executable_file(filepath):
                yield filename

    # os.pathsep, not ":" -- PATH is separated by ";" on Windows, where a
    # hardcoded ":" yielded a single unsplit string, no valid directories, and
    # therefore no commands at all.
    dirpaths = os.environ.get("PATH", "").split(os.pathsep)
    dirpaths = _keep_only_existing_paths(dirpaths, verbose)

    def _commands():
        for dirpath in dirpaths:
            yield from _executables_of_dir(dirpath)

    return sorted(set(_commands()))


def str_to_identifier(string: str) -> Identifier:
    """
    Transforms a string into an identifier

    >>> str_to_identifier("a-string$with@non*identifier(characters)")
    'a_string_with_non_identifier_characters_'
    >>> str_to_identifier("123go")
    '_123go'
    """

    def _replace_all_non_alphnumerics_with_underscore(string: str):
        return re.sub(r"\W", "_", string)

    def _first_character_is_a_digit(string: str):
        if len(string) == 0:
            raise ValueError("string was empty")
        first_character, *_ = string
        return bool(re.match(r"\d", first_character))

    def _prefix_with_underscore_if_starts_with_digit(string: str):
        if _first_character_is_a_digit(string):
            return "_" + string
        else:
            return string

    identifier = _replace_all_non_alphnumerics_with_underscore(string)
    identifier = _prefix_with_underscore_if_starts_with_digit(identifier)
    return identifier


def _gather_duplicates(values, value_to_group_key):
    """
    >>> _gather_duplicates(['this', 'or', 'that'], len)
    {4: ['this', 'that']}
    """
    d = defaultdict(list)
    for value in values:
        d[value_to_group_key(value)].append(value)
    return {k: group for k, group in d.items() if len(group) > 1}


def _gather_collisions(values, value_to_group_key):
    """Groups of *distinct* values sharing a key -- i.e. genuine collisions.

    A value that simply appears twice is not in collision with itself:

    >>> _gather_collisions(['this', 'this'], len)
    {}
    >>> _gather_collisions(['this', 'that'], len)
    {4: ['this', 'that']}
    """
    return {
        key: group
        for key, group in _gather_duplicates(values, value_to_group_key).items()
        if any(value != group[0] for value in group)
    }


def identifier_mapping(
    strings: Iterable[str], str_to_id=str_to_identifier, *, on_collision: str = "raise"
) -> dict[str, Identifier]:
    """
    Maps strings to identifiers, returning a map from identifiers to the strings,
    raising on any collision (when two *distinct* strings map to the same
    identifier).

    Note the direction: the keys are the identifiers, the values the strings.

    >>> identifier_mapping(['foo-bar', 'pwd'])
    {'foo_bar': 'foo-bar', 'pwd': 'pwd'}

    A string appearing twice is the same command twice, not a collision:

    >>> identifier_mapping(['ls', 'ls', 'pwd'])
    {'ls': 'ls', 'pwd': 'pwd'}

    Two distinct strings sharing an identifier, on the other hand, is one:

    >>> identifier_mapping(['foo-bar', 'foo.bar'])
    Traceback (most recent call last):
      ...
    ValueError: Some commands mapped to the same identifier: {'foo_bar': ['foo-bar', 'foo.bar']}

    With ``on_collision="suffix"`` the first keeps the identifier and the others get
    ``_2``, ``_3``, ... (in input order), with a warning, instead of raising:

    >>> identifier_mapping(['foo-bar', 'foo.bar', 'foo bar'], on_collision="suffix")
    {'foo_bar': 'foo-bar', 'foo_bar_2': 'foo.bar', 'foo_bar_3': 'foo bar'}
    """
    if on_collision not in ("raise", "suffix"):
        raise ValueError(
            f"on_collision must be 'raise' or 'suffix', got {on_collision!r}"
        )
    strings = list(strings)
    if on_collision == "suffix":
        return _suffix_colliding_identifiers(strings, str_to_id)
    str_of_id = {str_to_id(string): string for string in strings}
    if len(str_of_id) != len(strings):
        # Fewer identifiers than strings, so *something* shares one. That is only
        # an error if the sharers are distinct strings; a repeat is just a repeat.
        if collisions := _gather_collisions(strings, str_to_id):
            raise ValueError(
                f"Some commands mapped to the same identifier: {collisions}"
            )
    return str_of_id


def _suffix_colliding_identifiers(strings: list, str_to_id) -> dict:
    """The ``on_collision="suffix"`` strategy of :func:`identifier_mapping`."""
    str_of_id: dict = {}
    seen = []
    collided = []
    for string in strings:
        if string in seen:  # a repeat is the same command, not a collision
            continue
        seen.append(string)
        identifier = candidate = str_to_id(string)
        n = 1
        while candidate in str_of_id:
            n += 1
            candidate = f"{identifier}_{n}"
        if n > 1:
            collided.append((string, candidate))
        str_of_id[candidate] = string
    if collided:
        warn(
            "Some commands mapped to an identifier already taken, so they were "
            f"suffixed: {dict(collided)}"
        )
    return str_of_id


def _pathext_stem(command: str, extensions: tuple[str, ...]) -> tuple[str, int | None]:
    """``(name without its PATHEXT extension, that extension's rank)``; rank is
    ``None`` when the name has no such extension.

    >>> _pathext_stem('git.EXE', ('.com', '.exe'))
    ('git', 1)
    >>> _pathext_stem('git-lfs', ('.com', '.exe'))
    ('git-lfs', None)
    """
    lowered = command.lower()
    for rank, ext in enumerate(extensions):
        if lowered.endswith(ext) and len(command) > len(ext):
            return command[: -len(ext)], rank
    return command, None


def windows_identifier_mapping(
    commands: Iterable[str],
    str_to_id=str_to_identifier,
    *,
    pathext: str | None = None,
) -> dict[Identifier, str]:
    """Like ``identifier_mapping(on_collision="suffix")``, but ``git.exe`` is ``git``.

    On Windows a command is typed without its ``PATHEXT`` extension, so the extension
    is dropped from the identifier. When one name exists with several extensions, the
    one earlier in ``PATHEXT`` wins the bare identifier (as it does at the Windows
    prompt); the others keep their extension in theirs. The mapped value is always the
    real file name, so calling it still runs exactly that file.

    >>> windows_identifier_mapping(['git.exe', 'git.cmd', 'tool.exe'], pathext='.COM;.EXE;.CMD')
    {'git': 'git.exe', 'tool': 'tool.exe', 'git_cmd': 'git.cmd'}
    """
    extensions = _windows_executable_extensions(pathext)
    commands = list(dict.fromkeys(commands))
    best: dict[str, tuple[int, str, str]] = {}  # lowered stem -> (rank, command, stem)
    for command in commands:
        stem, rank = _pathext_stem(command, extensions)
        if rank is not None and (
            stem.lower() not in best or rank < best[stem.lower()][0]
        ):
            best[stem.lower()] = (rank, command, stem)
    winners = {command: stem for _, command, stem in best.values()}
    display = {c: winners.get(c, c) for c in commands}
    ordered = sorted(
        commands, key=lambda c: c not in winners
    )  # winners claim names first
    named = identifier_mapping(
        [display[c] for c in ordered], str_to_id, on_collision="suffix"
    )
    command_of_display = {display[c]: c for c in ordered}
    return {ident: command_of_display[name] for ident, name in named.items()}


def local_identifier_command_dict(
    str_to_id=str_to_identifier, verbose=False, *, windows: bool | None = None
) -> dict[Identifier, str]:
    """
    A dict of ``{identifier: command, ...`` for all commands found in the local system.

    ``identifier`` is a python-valid name that uniquely identifies ``command``.
    When ``command`` is a valid identifier itself (as defined by ``str.isidentifier``),
    ``identifier`` is equal to ``command``. But when ``command`` is not
    (when it contains anything that is not alphanumeric or an underscore, for example;
    dots or dashes), the ``identifier`` saves the day to make a valid python function
    name

    On Windows (``windows=None`` follows ``os.name``) the ``PATHEXT`` extension is
    dropped, so ``git.exe`` is ``ps.git`` (see :func:`windows_identifier_mapping`).
    """
    if windows is None:
        windows = os.name == "nt"
    if windows:
        return windows_identifier_mapping(local_commands(verbose), str_to_id)
    # Importing ps scans the whole PATH, so a collision anywhere on the system must
    # not make `import ps` fail: suffix and warn instead of raising.
    return identifier_mapping(local_commands(verbose), str_to_id, on_collision="suffix")
