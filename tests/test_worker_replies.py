"""What a :class:`ps.isolated.Worker` does with a reply that cannot be made as usual."""

import sys

import pytest

from ps.isolated import Worker, WorkerError

ADAPTER = """\
import os, pathlib

def load(**kw):
    return {"loaded_by": os.getpid()}

def path(state): return {"file": pathlib.Path("model.bin")}
def circular(state):
    d = {}
    d["self"] = d
    return d
def deep(state):
    d = []
    for _ in range(100_000):
        d = [d]
    return d
class Mute(Exception):
    def __str__(self): raise ValueError("no text")
def mute(state): raise Mute
def odd_syntax(state): raise SyntaxError("bad", ("f.py", 1, "3", "some text"))
def pid(state): return state["loaded_by"]
"""


@pytest.mark.parametrize(
    "op, error",
    [
        ("path", "TypeError: .*Path is not JSON serializable"),
        ("circular", "ValueError: Circular reference"),
        ("deep", "RecursionError"),
        ("mute", "Mute"),
        ("odd_syntax", "SyntaxError: bad"),
    ],
)
def test_a_reply_that_cannot_be_made_leaves_the_worker_serving(tmp_path, op, error):
    adapter = tmp_path / "an_adapter.py"
    adapter.write_text(ADAPTER)
    with Worker(sys.executable, adapter, stderr=tmp_path / "w.log") as worker:
        pid = worker.call("pid")
        with pytest.raises(WorkerError, match=error):
            worker.call(op)
        assert worker.running and worker.call("pid") == pid  # what it loaded is kept
