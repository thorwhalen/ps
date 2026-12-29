"""What a :class:`ps.isolated.Worker` does with a result that JSON cannot hold."""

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
def pid(state): return state["loaded_by"]
"""


@pytest.mark.parametrize(
    "op, error",
    [
        ("path", "TypeError: .*Path is not JSON serializable"),
        ("circular", "ValueError: Circular reference"),
        ("deep", "RecursionError"),
    ],
)
def test_a_result_that_is_not_json_leaves_the_worker_serving(tmp_path, op, error):
    adapter = tmp_path / "an_adapter.py"
    adapter.write_text(ADAPTER)
    with Worker(sys.executable, adapter, stderr=tmp_path / "w.log") as worker:
        pid = worker.call("pid")
        with pytest.raises(WorkerError, match=error):
            worker.call(op)
        assert worker.running and worker.call("pid") == pid  # what it loaded is kept
