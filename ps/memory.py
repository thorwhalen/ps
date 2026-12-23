"""Read how much memory the machine and each process use, without starting a process.

Everything here is a direct kernel read through the standard library (``ctypes`` on
macOS, ``/proc`` on Linux), so it is cheap enough to call in a loop: on a 2024 Mac a
:func:`system_memory` reading takes a few microseconds and a :func:`footprint` of
every readable process about 2 ms. Nothing here prints, raises for a missing or
foreign process (it answers ``None``), or needs a dependency.

- :func:`system_memory`: RAM, how much of it is available, the kernel's pressure
  level, and swap.
- :func:`footprint`: what a process costs the machine in memory. On macOS this is the
  *physical footprint* (what Activity Monitor and ``top -o mem`` show), which counts
  compressed, swapped and GPU (Metal) memory; the resident set does not, so a process
  swapping itself out looks *smaller* by RSS while it grows. On Linux, ``VmRSS +
  VmSwap``.
- :func:`peak_footprint`: the largest that footprint has been over the process's life
  (macOS: the lifetime peak physical footprint; Linux: the peak resident set,
  ``VmHWM``), so a peak can be read from a live process without sampling it.
- :func:`all_pids`, :func:`parent_pid`, :func:`process_name`, :func:`argv`: the
  process table.
- :func:`environ_values`: the named variables of another process's environment (as it
  was at exec time). Only the keys asked for are returned, so a caller never holds a
  process's secrets by accident. macOS withholds the environment of Apple platform
  binaries (``/bin/sleep``, ``/bin/sh``): it reads as empty, so a caller looking for a
  variable those inherit should also look at the process's ancestors.

Processes of other users cannot be read by an unprivileged caller; they answer
``None`` like processes that are gone. Other platforms answer ``None`` throughout.

>>> import os
>>> parent_pid(os.getpid()) == os.getppid() or parent_pid(os.getpid()) is None
True
>>> footprint(-1) is None
True
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = [
    "SystemMemory",
    "system_memory",
    "all_pids",
    "parent_pid",
    "footprint",
    "process_name",
    "argv",
    "environ_values",
]

_DARWIN = sys.platform == "darwin"
_LINUX = sys.platform.startswith("linux")


@dataclass(frozen=True)
class SystemMemory:
    """One reading of the machine's memory. Sizes are in bytes; ``None`` means unknown.

    Attributes:
        total: physical RAM.
        available_percent: how much of RAM the kernel can still hand out, in percent
            (macOS ``kern.memorystatus_level``, which ``memory_pressure`` prints as
            "System-wide memory free percentage"; Linux ``MemAvailable / MemTotal``).
            It moves the moment something allocates, so its drop between two readings
            is a good early sign of a runaway.
        pressure: the kernel's pressure level, macOS only: 1 normal, 2 warning,
            4 critical.
        swap_total: swap space now set up (on macOS it grows as swap files are added).
        swap_used: swap in use. On macOS it stays high long after the pressure that
            caused it, so it says little on its own; its *growth* does.
        psi_some_avg10: Linux pressure-stall information, the share of the last
            10 seconds in which some task waited for memory, in percent.
    """

    total: Optional[int] = None
    available_percent: Optional[float] = None
    pressure: Optional[int] = None
    swap_total: Optional[int] = None
    swap_used: Optional[int] = None
    psi_some_avg10: Optional[float] = None


# ---- macOS ----------------------------------------------------------------------------

_HANDLES: dict = {}


def _libc():
    import ctypes
    import ctypes.util

    if "libc" not in _HANDLES:
        _HANDLES["libc"] = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    return _HANDLES["libc"]


def _libproc():
    from ps.util import _libproc as shared  # one load of libproc for the whole package

    return shared()


def _sysctl(name: str, ctype):
    import ctypes

    value = ctype()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if _libc().sysctlbyname(
        name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0
    ):
        return None
    return value


def _xsw_usage():
    """``struct xsw_usage`` (``<sys/sysctl.h>``), built once."""
    import ctypes

    if "xsw_usage" not in _HANDLES:

        class _XswUsage(ctypes.Structure):
            _fields_ = [
                ("xsu_total", ctypes.c_uint64),
                ("xsu_avail", ctypes.c_uint64),
                ("xsu_used", ctypes.c_uint64),
                ("xsu_pagesize", ctypes.c_uint32),
                ("xsu_encrypted", ctypes.c_bool),
            ]

        _HANDLES["xsw_usage"] = _XswUsage
    return _HANDLES["xsw_usage"]


def _darwin_system_memory() -> SystemMemory:
    import ctypes

    total = _sysctl("hw.memsize", ctypes.c_uint64)
    level = _sysctl("kern.memorystatus_level", ctypes.c_int)
    pressure = _sysctl("kern.memorystatus_vm_pressure_level", ctypes.c_int)
    swap = _sysctl("vm.swapusage", _xsw_usage())
    return SystemMemory(
        total=total.value if total is not None else None,
        available_percent=float(level.value) if level is not None else None,
        pressure=pressure.value if pressure is not None else None,
        swap_total=swap.xsu_total if swap is not None else None,
        swap_used=swap.xsu_used if swap is not None else None,
    )


# rusage_info_v2 (<sys/resource.h>): a 16-byte uuid, then uint64 fields; ri_phys_footprint
# is the 8th of them. The buffer is larger than the struct so a newer kernel cannot
# write past it.
_RUSAGE_INFO_V2, _FOOTPRINT_OFFSET, _RUSAGE_BUFSIZE = 2, 16 + 7 * 8, 512
# rusage_info_v4 (macOS 10.14+) extends v2 to v3 to v4; ri_lifetime_max_phys_footprint is
# its 29th uint64 after the uuid (v4 adds it after ri_logical_writes).
_RUSAGE_INFO_V4, _PEAK_FOOTPRINT_OFFSET = 4, 16 + 28 * 8


def _darwin_rusage_u64(pid: int, flavor: int, offset: int) -> Optional[int]:
    """One uint64 field of ``proc_pid_rusage(pid, flavor)`` (``None`` if unreadable)."""
    import ctypes
    import struct

    lib = _libproc()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(_RUSAGE_BUFSIZE)
    if lib.proc_pid_rusage(int(pid), flavor, buf) != 0:
        return None  # gone, or not ours to read
    return struct.unpack_from("Q", buf.raw, offset)[0]


def _darwin_footprint(pid: int) -> Optional[int]:
    return _darwin_rusage_u64(pid, _RUSAGE_INFO_V2, _FOOTPRINT_OFFSET)


def _darwin_peak_footprint(pid: int) -> Optional[int]:
    return _darwin_rusage_u64(pid, _RUSAGE_INFO_V4, _PEAK_FOOTPRINT_OFFSET)


# struct proc_bsdinfo (<sys/proc_info.h>): pbi_ppid is the uint32 at offset 16.
_PROC_PIDTBSDINFO, _BSDINFO_SIZE, _BSDINFO_PPID = 3, 136, 16


def _darwin_parent(pid: int) -> Optional[int]:
    import ctypes
    import struct

    lib = _libproc()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(_BSDINFO_SIZE)
    if (
        lib.proc_pidinfo(int(pid), _PROC_PIDTBSDINFO, 0, buf, _BSDINFO_SIZE)
        != _BSDINFO_SIZE
    ):
        return None
    return struct.unpack_from("I", buf.raw, _BSDINFO_PPID)[0]


def _darwin_pids() -> list:
    import ctypes

    lib = _libproc()
    if lib is None:
        return []
    count = lib.proc_listallpids(None, 0)
    if count <= 0:
        return []
    buf = (ctypes.c_int * (count + 256))()  # room for processes started meanwhile
    n = lib.proc_listallpids(buf, ctypes.sizeof(buf))
    return sorted(p for p in buf[: max(n, 0)] if p > 0)


def _darwin_name(pid: int) -> Optional[str]:
    import ctypes

    lib = _libproc()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(256)
    n = lib.proc_name(int(pid), buf, ctypes.sizeof(buf))
    return buf.value.decode(errors="replace") if n > 0 else None


_CTL_KERN, _KERN_ARGMAX, _KERN_PROCARGS2 = 1, 8, 49


def _darwin_procargs(pid: int):
    """``(argv, environ)`` of ``pid`` from ``KERN_PROCARGS2``, or ``None``."""
    import ctypes

    argmax = _sysctl("kern.argmax", ctypes.c_int)
    size = ctypes.c_size_t(argmax.value if argmax is not None else 1 << 20)
    buf = ctypes.create_string_buffer(size.value)
    mib = (ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, int(pid))
    if _libc().sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
        return None
    if size.value >= len(buf):
        return None  # too long for the kernel to hand over: it gives the end only
    return _parse_procargs2(buf.raw[: size.value])


#: The kernel pads the executable path with NULs up to a multiple of a pointer's size.
_PROCARGS_ALIGN = 8


def _parse_procargs2(raw: bytes):
    """``(argv, environ)`` from a ``KERN_PROCARGS2`` buffer, or ``None`` if it is cut.

    The buffer is ``argc`` (int32), the executable path, NUL padding, the ``argc``
    arguments, then the environment as ``KEY=value`` strings, each NUL-terminated. An
    argument may be empty, the first one too, so exactly the padding is skipped and
    exactly ``argc`` strings are counted. (A process that joined its arguments into one
    longer string has fewer than ``argc``: the count then goes on into the environment,
    and the buffer does not show it.)

    >>> raw = b"/bin/ab" + bytes(1) + b"tool" + bytes(1) + bytes(1) + b"KEY=value" + bytes(1)
    >>> _parse_procargs2((2).to_bytes(4, sys.byteorder) + raw)
    (['tool', ''], ['KEY=value'])
    """
    if len(raw) < 4:
        return None
    argc = int.from_bytes(raw[:4], sys.byteorder)
    path, _, rest = raw[4:].partition(b"\0")
    padding = -(len(path) + 1) % _PROCARGS_ALIGN
    strings = _nul_strings(rest[padding:])
    if rest[:padding].strip(b"\0") or len(strings) < argc:
        return None
    return strings[:argc], [s for s in strings[argc:] if s]


def _nul_strings(raw: bytes) -> list:
    """The NUL-terminated strings of ``raw``, the empty ones included."""
    if raw.endswith(b"\0"):
        raw = raw[:-1]
    elif not raw:
        return []
    return [s.decode(errors="replace") for s in raw.split(b"\0")]


# ---- Linux ----------------------------------------------------------------------------


def _read(path: str) -> Optional[str]:
    try:
        # a process name can be cut inside a multi-byte letter
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _kb_fields(text: Optional[str]) -> dict:
    out = {}
    for line in (text or "").splitlines():
        key, _, rest = line.partition(":")
        bits = rest.split()
        if bits and bits[0].isdigit():
            out[key.strip()] = int(bits[0]) * 1024
    return out


def _linux_system_memory() -> SystemMemory:
    mem = _kb_fields(_read("/proc/meminfo"))
    total, available = mem.get("MemTotal"), mem.get("MemAvailable")
    psi = None
    for line in (_read("/proc/pressure/memory") or "").splitlines():
        if line.startswith("some "):
            fields = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
            psi = float(fields["avg10"]) if "avg10" in fields else None
    swap_total, swap_free = mem.get("SwapTotal"), mem.get("SwapFree")
    return SystemMemory(
        total=total,
        available_percent=100.0 * available / total
        if total and available is not None
        else None,
        swap_total=swap_total,
        swap_used=swap_total - swap_free
        if swap_total is not None and swap_free is not None
        else None,
        psi_some_avg10=psi,
    )


def _linux_procargs(pid: int, which: str) -> Optional[list]:
    try:
        with open(f"/proc/{int(pid)}/{which}", "rb") as f:
            raw = f.read()
    except OSError:
        return None
    return _nul_strings(raw)


# ---- the interface --------------------------------------------------------------------


def system_memory() -> SystemMemory:
    """A :class:`SystemMemory` reading of this machine (all ``None`` where unknown).

    >>> m = system_memory()
    >>> m.total is None or m.total > 0
    True
    >>> m.available_percent is None or 0 <= m.available_percent <= 100
    True
    """
    if _DARWIN:
        return _darwin_system_memory()
    if _LINUX:
        return _linux_system_memory()
    return SystemMemory()


def all_pids() -> list:
    """The ids of every process on the machine, sorted (``[]`` where unknown)."""
    if _DARWIN:
        return _darwin_pids()
    if _LINUX:
        try:
            return sorted(int(d) for d in os.listdir("/proc") if d.isdigit())
        except OSError:
            return []
    return []


def parent_pid(pid: int) -> Optional[int]:
    """The parent of process ``pid``, or ``None`` if it is gone or cannot be read."""
    if _DARWIN:
        return _darwin_parent(pid)
    if _LINUX:
        stat = _read(f"/proc/{int(pid)}/stat")
        if not stat:
            return None
        fields = stat[stat.rfind(")") + 2 :].split()  # the name may hold spaces and ')'
        return int(fields[1]) if len(fields) > 1 else None
    return None


def _linux_proportional(text: Optional[str]) -> Optional[int]:
    """``Pss + SwapPss`` (bytes) from the text of ``/proc/<pid>/smaps_rollup``; None if absent.

    >>> _linux_proportional("Rss: 100 kB\\nPss: 60 kB\\nSwap: 10 kB\\nSwapPss: 4 kB\\n")
    65536
    """
    fields = _kb_fields(text)
    if "Pss" not in fields:
        return None
    return fields["Pss"] + fields.get("SwapPss", 0)


def footprint(pid: int, *, proportional: bool = False) -> Optional[int]:
    """What process ``pid`` costs the machine in memory, in bytes (``None`` if unknown).

    macOS: the physical footprint (counts compressed, swapped and GPU memory). Linux:
    resident plus swapped (``VmRSS + VmSwap``).

    ``proportional`` (Linux only, ignored elsewhere): charge each shared page once
    across the processes that share it (``Pss + SwapPss`` from ``smaps_rollup``), so
    the footprints of a forked tree add up to what the tree really uses; it falls
    back to the plain figure where the kernel has no ``smaps_rollup`` (before 4.14)
    or it cannot be read. Slower, and not free for the process read: the kernel walks its page tables under
    the process's ``mmap_lock`` (read side), so do not sample it more often than needed.

    >>> import os
    >>> mine = footprint(os.getpid())
    >>> mine is None or mine > 1_000_000
    True
    """
    if pid is None or int(pid) <= 0:
        return None
    if _DARWIN:
        return _darwin_footprint(pid)
    if _LINUX:
        status = _kb_fields(_read(f"/proc/{int(pid)}/status"))
        if "VmRSS" not in status:
            return None  # gone, or a kernel thread
        if proportional:
            pss = _linux_proportional(_read(f"/proc/{int(pid)}/smaps_rollup"))
            if pss is not None:
                return pss
        return status["VmRSS"] + status.get("VmSwap", 0)
    return None


def peak_footprint(pid: int) -> Optional[int]:
    """The largest :func:`footprint` of process ``pid`` over its life, in bytes (``None`` if unknown).

    macOS: the lifetime peak physical footprint (``ri_lifetime_max_phys_footprint``,
    counting compressed, swapped and GPU memory). Linux: the peak resident set
    (``VmHWM``), which leaves swap out, so it can be below the current :func:`footprint`
    of a process that is swapping.

    >>> import os
    >>> peak = peak_footprint(os.getpid())
    >>> peak is None or peak > 1_000_000
    True
    """
    if pid is None or int(pid) <= 0:
        return None
    if _DARWIN:
        return _darwin_peak_footprint(pid)
    if _LINUX:
        status = _kb_fields(_read(f"/proc/{int(pid)}/status"))
        return status.get("VmHWM")
    return None


def process_name(pid: int) -> Optional[str]:
    """The short name of process ``pid`` (what ``ps -o comm`` shows), or ``None``."""
    if _DARWIN:
        return _darwin_name(pid)
    if _LINUX:
        name = _read(f"/proc/{int(pid)}/comm")
        return name.strip() if name else None
    return None


def argv(pid: int) -> Optional[list]:
    """The command line of process ``pid`` as a list, or ``None`` if it cannot be read.

    Empty arguments are kept. (A process that rewrote its own command line to a shorter
    title can therefore show empty strings after it.) On macOS a command line and
    environment of about 1 MB together cannot be read, and after a process has written a
    title over all of its arguments, nothing tells where they ended: entries of its
    environment can follow the title. So do not log the ``argv`` of a process you did not
    start.
    """
    if _DARWIN:
        got = _darwin_procargs(pid)
        return got[0] if got else None
    if _LINUX:
        return _linux_procargs(pid, "cmdline")
    return None


def environ_values(pid: int, keys: Iterable[str]) -> Optional[dict]:
    """The values of ``keys`` in process ``pid``'s environment, as it was at exec time.

    Only keys present are in the result. ``None`` when the environment cannot be read
    (the process is gone or another user's). An Apple platform binary on macOS reads
    as an empty environment.
    """
    keys = set(keys)
    if _DARWIN:
        got = _darwin_procargs(pid)
        env = got[1] if got else None
    elif _LINUX:
        env = _linux_procargs(pid, "environ")
    else:
        env = None
    if env is None:
        return None
    out = {}
    for entry in env:
        key, sep, value = entry.partition("=")
        if sep and key in keys:
            out[key] = value
    return out
