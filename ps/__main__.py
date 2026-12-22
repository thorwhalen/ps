"""``python -m ps capped --max-gb 8 -- <command>``: run a command under a memory cap."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from ps.capped import DFLT_EVERY_S, DFLT_NICE, run_capped
from ps.slots import NoFreeSlot, SlotFolderError

_GIB = 2**30
_TRY_AGAIN = 75  # sysexits' EX_TEMPFAIL
_BAD_CONFIG = 78  # sysexits' EX_CONFIG: the slot folder cannot serve
_NOT_EXECUTABLE, _NOT_FOUND, _INTERRUPTED = 126, 127, 130  # the shell's own codes


def _exit_code(returncode: int) -> int:
    """A shell's exit status: a signal's death (negative) is ``128 + signal``."""
    return 128 - returncode if returncode < 0 else returncode


def _positive_finite(text: str) -> float:
    value = float(text)
    if not (0 < value < float("inf")):
        raise argparse.ArgumentTypeError(f"a positive, finite number, not {text!r}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"a positive integer, not {text!r}")
    return value


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ps", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capped = sub.add_parser(
        "capped",
        help="run a command niced, and kill it if its process tree passes a memory cap",
    )
    capped.add_argument(
        "--max-gb", type=_positive_finite, required=True, help="cap, in GiB"
    )
    capped.add_argument("--nice", type=int, default=DFLT_NICE)
    capped.add_argument(
        "--every", type=float, default=DFLT_EVERY_S, help="seconds between readings"
    )
    capped.add_argument(
        "--slots",
        type=_positive_int,
        help="run in one of this many machine-wide slots (folder: $PS_SLOT_DIR)",
    )
    capped.add_argument(
        "--no-wait", action="store_true", help="with --slots: fail if none is free"
    )
    capped.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command")
    args = parser.parse_args(argv)
    if args.no_wait and not args.slots:
        parser.error("--no-wait needs --slots")
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        parser.error("capped needs a command after --")
    kwargs = dict(max_bytes=int(args.max_gb * _GIB), nice=args.nice, every=args.every)
    kwargs.update(slots=args.slots, wait=not args.no_wait)
    try:
        result = run_capped(cmd, **kwargs)
    except NoFreeSlot as e:
        print(f"ps capped: {e}", file=sys.stderr)
        return _TRY_AGAIN
    except SlotFolderError as e:
        print(f"ps capped: {e}", file=sys.stderr)
        return _BAD_CONFIG
    except FileNotFoundError as e:
        print(f"ps capped: {e}", file=sys.stderr)
        return _NOT_FOUND
    except PermissionError as e:
        print(f"ps capped: {e}", file=sys.stderr)
        return _NOT_EXECUTABLE
    except KeyboardInterrupt:
        return _INTERRUPTED
    return _exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
