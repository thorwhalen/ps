"""Tests for ps.isolated: locating and building environments, the adapter worker, and
the one-shot runner. No models, no network: workers run this interpreter, and the one
real ``uv`` build is skipped when uv is missing.
"""

import hashlib
import io
import json
import errno
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from ps import isolated
from ps.isolated import (
    LOG_TAIL_CHARS,
    EnvSpec,
    Runtime,
    RuntimeNotInstalled,
    Worker,
    WorkerError,
    clean_environ,
    ensure_env,
    is_env_ready,
    run_process,
    venv_python,
)

posix_only = pytest.mark.skipif(
    os.name == "nt", reason="checks a pid with os.kill(pid, 0)"
)

ECHO_ADAPTER = """\
import os, sys, threading, time
print('import-time noise')

def load(**kw):
    return kw

def echo(state, **kw):
    print('noise on stdout')
    sys.__stdout__.write('noise on the original stdout\\n')
    os.write(1, b'C-level noise on fd 1\\n')
    return {'state': state, **kw}

def nothing(state):
    return None

def zero(state):
    return 0

def environ(state):
    return {k: os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')}

def where(state):
    return {'prefix': sys.prefix, 'cwd': os.getcwd(), 'path': sys.path, 'pid': os.getpid()}

def boom(state):
    raise KeyError('nope')

def die(state, pad=0):
    sys.stderr.write('x' * pad + 'dying clue in the log\\n'); sys.stderr.flush(); os._exit(3)

def sleep(state, seconds):
    time.sleep(seconds); return {'slept': seconds}

def fork(state):
    # a forked child (a data loader, say) holding the reply pipe
    pid = os.fork()
    if pid == 0:
        time.sleep(60)
        os._exit(0)
    return {'child': pid}

def escape(state):
    # a child that leaves the worker's group and holds the reply pipe for 3 s
    if os.fork() == 0:
        os.setsid()
        time.sleep(3)
        os._exit(0)
    return {}

def linger(state):
    # a non-daemon thread: the process will not end when its stdin closes
    threading.Thread(target=time.sleep, args=(60,)).start(); return {}
"""


@pytest.fixture
def echo(tmp_path):
    path = tmp_path / "adapters" / "echo_adapter.py"
    path.parent.mkdir()
    path.write_text(ECHO_ADAPTER)
    return path


def _worker(adapter, tmp_path, **kw):
    return Worker(sys.executable, adapter, stderr=tmp_path / "w.log", **kw)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_dead(pid, seconds=10):
    deadline = time.monotonic() + seconds
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not _pid_alive(pid)


# Runtime -------------------------------------------------------------------------------


def _runtime(**kw):
    kw = {"default_dir": "/unused", **kw}
    return Runtime(
        name="toy",
        env_var="PS_TOY_DIR",
        base_dir_var="PS_TOY_BASE",
        setup="install into {root}",
        **kw,
    )


def test_runtime_root_order_own_variable_then_base_variable_then_default(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("PS_TOY_DIR", raising=False)
    monkeypatch.delenv("PS_TOY_BASE", raising=False)
    assert _runtime(default_dir=str(tmp_path / "d")).root() == tmp_path / "d" / "toy"
    monkeypatch.setenv("PS_TOY_BASE", str(tmp_path / "all"))
    assert _runtime().root() == tmp_path / "all" / "toy"
    monkeypatch.setenv("PS_TOY_DIR", str(tmp_path / "mine"))
    assert _runtime().root() == tmp_path / "mine"


def test_missing_runtime_raises_with_the_setup_commands(monkeypatch, tmp_path):
    monkeypatch.setenv("PS_TOY_DIR", str(tmp_path))
    rt = _runtime()
    assert not rt.installed()
    with pytest.raises(
        RuntimeNotInstalled, match=re.escape(f"install into {tmp_path}")
    ) as err:
        rt.interpreter()
    assert "$PS_TOY_DIR" in str(err.value)


def test_installed_runtime_gives_its_interpreter_and_workdir(monkeypatch, tmp_path):
    monkeypatch.setenv("PS_TOY_DIR", str(tmp_path))
    (tmp_path / "sub" / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "sub" / ".venv" / "bin" / "python").touch()
    rt = _runtime(python="sub/.venv/bin/python", cwd="sub")
    assert rt.interpreter() == tmp_path / "sub/.venv/bin/python"
    assert rt.workdir() == tmp_path / "sub"


def test_runtime_finds_a_windows_layout_venv(monkeypatch, tmp_path):
    monkeypatch.setenv("PS_TOY_DIR", str(tmp_path))
    (tmp_path / "sub" / ".venv" / "Scripts").mkdir(parents=True)
    (tmp_path / "sub" / ".venv" / "Scripts" / "python.exe").touch()
    assert _runtime(venv="sub/.venv").interpreter() == (
        tmp_path / "sub/.venv/Scripts/python.exe"
    )


def test_venv_python_prefers_the_layout_that_exists(tmp_path):
    native = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    other = "bin/python" if os.name == "nt" else "Scripts/python.exe"
    assert venv_python(tmp_path) == tmp_path / native  # neither exists: this platform's
    (tmp_path / other).parent.mkdir(parents=True)
    (tmp_path / other).touch()
    assert venv_python(tmp_path) == tmp_path / other


# EnvSpec / ensure_env -------------------------------------------------------------------


def test_digest_is_the_one_voxy_built_its_environments_with():
    """Same fields, same JSON: environments built before the move are not rebuilt."""
    spec = EnvSpec("demo", ("numpy",), python="3.11", torch_backend="cpu")
    content = {
        "name": "demo",
        "requirements": ["numpy"],
        "python": "3.11",
        "torch_backend": "cpu",
    }
    blob = json.dumps(content, sort_keys=True).encode()
    assert spec.digest() == hashlib.sha256(blob).hexdigest()[:12]


def test_digest_ignores_fields_a_host_adds():
    @dataclass(frozen=True)
    class HostSpec(EnvSpec):
        env_vars: dict = field(default_factory=dict)

    plain = EnvSpec("demo", ("numpy",))
    assert HostSpec("demo", ("numpy",), env_vars={"X": "1"}).digest() == plain.digest()


@pytest.fixture
def fake_uv(monkeypatch):
    """A ``run`` that records commands and fakes what uv would leave on disk."""
    monkeypatch.setattr(isolated, "_find_uv", lambda: "uv")
    commands = []

    def run(cmd, **kwargs):
        commands.append(list(cmd))
        assert kwargs["check"] is True
        for var in isolated.HOST_UV_VARS:  # host pins don't leak in
            assert kwargs["env"][var] == ""
        if cmd[1] == "venv":
            path = Path(cmd[-1])
            assert not path.exists() or not any(path.iterdir()), "a fresh venv"
            path.mkdir(parents=True, exist_ok=True)
            (path / "pyvenv.cfg").write_text(f"version = {cmd[3]}\n")
            venv_python(path).parent.mkdir(parents=True)
            venv_python(path).touch()
        else:
            if run.fail_install:
                run.fail_install = False
                raise subprocess.CalledProcessError(1, cmd)
            site = Path(cmd[cmd.index("--python") + 1]).parent.parent / "site"
            site.mkdir(exist_ok=True)
            for req in (a for a in cmd[5:] if not a.startswith("-") and a != "cpu"):
                (site / re.sub(r"[^\w.-]", "_", req)).touch()  # Windows-safe

    run.commands, run.fail_install = commands, False
    return run


def _build(spec, path, run, **kw):
    return ensure_env(spec, path, run=run, log=lambda m: None, **kw)


def test_ensure_env_builds_once_then_reuses(tmp_path, fake_uv, monkeypatch):
    for var in isolated.HOST_UV_VARS:
        monkeypatch.setenv(var, "/host/pins.txt")
    spec, path = EnvSpec("demo", ("numpy",), torch_backend="cpu"), tmp_path / "demo"
    assert _build(spec, path, fake_uv) == venv_python(path)
    assert is_env_ready(spec, path)
    assert [c[:2] for c in fake_uv.commands] == [["uv", "venv"], ["uv", "pip"]]
    assert fake_uv.commands[1][-3:] == ["--torch-backend", "cpu", "numpy"]
    _build(spec, path, fake_uv)
    assert len(fake_uv.commands) == 2  # ready: nothing runs


def test_two_builders_of_the_same_environment_build_it_once(tmp_path, fake_uv):
    """The second caller waits for the first's build, then finds the environment ready."""
    import threading

    path, spec = tmp_path / "demo", EnvSpec("demo", ("numpy",))
    barrier, logs = threading.Barrier(2), []

    def slow(cmd, **kw):
        time.sleep(0.5)  # long enough for the other thread to find the lock taken
        return fake_uv(cmd, **kw)

    slow.commands = fake_uv.commands
    results, errors = [], []

    def build():
        try:
            barrier.wait(10)
            results.append(ensure_env(spec, path, run=slow, log=logs.append))
        except Exception as e:  # pragma: no cover - the failure being tested
            errors.append(e)

    threads = [threading.Thread(target=build) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors
    assert results == [venv_python(path)] * 2
    assert [c[:2] for c in fake_uv.commands] == [["uv", "venv"], ["uv", "pip"]]
    assert sum("Waiting for another process" in m for m in logs) == 1


HOLDER = """
import sys, time
from pathlib import Path
from ps.isolated import _file_lock
with _file_lock(Path(sys.argv[1]), timeout_s=5):
    print("held", flush=True)
    time.sleep(120)
"""


def _hold_lock(lock):
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(lock)],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(Path(isolated.__file__).resolve().parents[1])},
    )
    assert holder.stdout.readline().strip() == "held"
    return holder


def test_a_lock_held_by_a_live_process_times_out(tmp_path, fake_uv):
    holder = _hold_lock(tmp_path / "demo.lock")
    try:
        logs = []
        with pytest.raises(TimeoutError, match="demo.lock"):
            ensure_env(EnvSpec("demo", ()), tmp_path / "demo", run=fake_uv,
                       log=logs.append, lock_timeout_s=0.6)
        assert not fake_uv.commands and any("Waiting for another" in m for m in logs)
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()


@pytest.mark.skipif(os.name == "nt", reason="flock and unlinking an open file are POSIX")
def test_a_filesystem_without_locks_raises_instead_of_waiting(tmp_path, fake_uv, monkeypatch):
    import fcntl

    def no_locks(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    with pytest.raises(OSError, match="No locks"):
        _build(EnvSpec("demo", ()), tmp_path / "demo", fake_uv)
    assert not fake_uv.commands


@pytest.mark.skipif(os.name == "nt", reason="flock and unlinking an open file are POSIX")
def test_a_lock_on_a_file_that_was_deleted_is_not_taken_as_the_lock(tmp_path):
    path = tmp_path / "x.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        assert isolated._is_file_at(fd, path)
        path.unlink()
        assert not isolated._is_file_at(fd, path)
        path.touch()  # a new file at the same path is another file
        assert not isolated._is_file_at(fd, path)
    finally:
        os.close(fd)


def test_a_lock_held_by_a_killed_process_is_free_at_once(tmp_path, fake_uv):
    holder = _hold_lock(tmp_path / "demo.lock")
    holder.kill()  # no cleanup runs: the kernel drops its lock
    holder.wait()
    _build(EnvSpec("demo", ()), tmp_path / "demo", fake_uv, lock_timeout_s=5)
    assert is_env_ready(EnvSpec("demo", ()), tmp_path / "demo")


def test_a_changed_python_rebuilds_the_venv_from_scratch(tmp_path, fake_uv):
    path = tmp_path / "demo"
    _build(EnvSpec("demo", ("numpy",), python="3.11"), path, fake_uv)
    (path / "left-over").touch()
    changed = EnvSpec("demo", ("numpy",), python="3.12")
    _build(changed, path, fake_uv)
    assert [c[:2] for c in fake_uv.commands[2:]] == [["uv", "venv"], ["uv", "pip"]]
    assert "3.12" in (path / "pyvenv.cfg").read_text()
    assert not (path / "left-over").exists() and is_env_ready(changed, path)


def test_a_dropped_requirement_is_gone_after_the_rebuild(tmp_path, fake_uv):
    path = tmp_path / "demo"
    _build(EnvSpec("demo", ("numpy", "torch")), path, fake_uv)
    site = venv_python(path).parent.parent / "site"
    assert sorted(os.listdir(site)) == ["numpy", "torch"]
    _build(EnvSpec("demo", ("numpy",)), path, fake_uv)
    assert sorted(os.listdir(site)) == ["numpy"]


def test_ensure_env_refuses_to_replace_a_folder_that_is_not_a_venv(tmp_path, fake_uv):
    path = tmp_path / "precious"
    path.mkdir()
    (path / "data.txt").write_text("keep me")
    with pytest.raises(RuntimeError, match="not built by ps"):
        _build(EnvSpec("demo", ()), path, fake_uv)
    assert (path / "data.txt").read_text() == "keep me" and not fake_uv.commands


def test_ensure_env_never_deletes_a_venv_it_did_not_build(tmp_path, fake_uv):
    path = tmp_path / "hand-made"
    path.mkdir()
    (path / "pyvenv.cfg").write_text("home = /usr\n")
    (path / "my-package").touch()
    with pytest.raises(RuntimeError, match="delete it yourself"):
        _build(EnvSpec("demo", ()), path, fake_uv)
    assert (path / "my-package").exists() and not fake_uv.commands


def test_ensure_env_never_replaces_the_running_interpreters_env(
    tmp_path, fake_uv, monkeypatch
):
    path = tmp_path / "me"
    path.mkdir()
    (path / isolated.DFLT_ENV_MARKER).write_text("{}")  # even one that looks like ps's
    (path / "lib").touch()
    monkeypatch.setattr(sys, "prefix", str(path))
    with pytest.raises(RuntimeError, match="own environment"):
        _build(EnvSpec("demo", ()), path, fake_uv)
    assert (path / "lib").exists() and not fake_uv.commands


def test_a_half_built_env_is_ps_s_and_is_rebuilt(tmp_path, fake_uv):
    spec, path = EnvSpec("demo", ("numpy",)), tmp_path / "demo"
    fake_uv.fail_install = True
    with pytest.raises(subprocess.CalledProcessError):
        _build(spec, path, fake_uv)
    assert (path / isolated.DFLT_ENV_MARKER).exists() and not is_env_ready(spec, path)
    _build(spec, path, fake_uv)  # the fake asserts the venv is made in a fresh folder
    assert is_env_ready(spec, path)


def test_the_build_notice_shows_the_commands_with_the_pins_cleared(tmp_path, fake_uv):
    said = []
    ensure_env(
        EnvSpec("demo", ("numpy<2",)), tmp_path / "e", run=fake_uv, log=said.append
    )
    assert "numpy<2" in said[0] and "uv venv" in said[0]
    for var in isolated.HOST_UV_VARS:
        assert var in said[0]


def test_a_host_keeps_its_own_marker(tmp_path, fake_uv):
    spec, path = EnvSpec("demo", ("numpy",)), tmp_path / "demo"
    _build(spec, path, fake_uv, marker=".host-env.json")
    assert (path / ".host-env.json").exists()
    assert is_env_ready(spec, path, marker=".host-env.json")
    assert not is_env_ready(spec, path)


def test_a_missing_uv_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeNotInstalled, match="astral.sh/uv"):
        ensure_env(EnvSpec("demo", ()), tmp_path / "demo")


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not installed")
def test_a_real_uv_env_runs_an_adapter_in_isolation(tmp_path, monkeypatch, echo):
    """No requirements and this interpreter as the base: no download, about a second."""
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_OFFLINE", "1")
    spec, path = EnvSpec("bare", (), python=sys.executable), tmp_path / "bare"
    python = ensure_env(spec, path, log=lambda m: None)
    assert is_env_ready(spec, path)
    with Worker(python, echo, stderr=tmp_path / "w.log") as w:
        where = w.call("where")
    assert Path(where["prefix"]).resolve() == path.resolve()


# Worker ---------------------------------------------------------------------------------


def test_round_trip_survives_stdout_noise_at_import_and_call_time(echo, tmp_path):
    with _worker(echo, tmp_path, init={"a": 1}) as w:
        assert w.call("echo", b=2) == {"state": {"a": 1}, "b": 2}
    text = (tmp_path / "w.log").read_text()
    for noise in ("import-time", "noise on stdout", "original stdout", "C-level"):
        assert noise in text


def test_a_relative_adapter_path_is_resolved_against_the_hosts_directory(
    echo, tmp_path, monkeypatch
):
    """The worker runs elsewhere (an empty folder by default), so the path is made absolute."""
    monkeypatch.chdir(echo.parent.parent)
    relative = os.path.join(echo.parent.name, echo.name)
    worker = _worker(relative, tmp_path)
    assert worker.adapter == str(echo)
    with worker as w:
        assert w.call("echo", x=1) == {"state": {}, "x": 1}


def test_a_string_path_is_an_adapter_too(echo, tmp_path):
    with _worker(str(echo), tmp_path) as w:
        assert w.call("echo", x=1) == {"state": {}, "x": 1}


def test_only_none_becomes_an_empty_result(echo, tmp_path):
    with _worker(echo, tmp_path) as w:
        assert w.call("nothing") == {} and w.call("zero") == 0


def test_errors_are_reported_and_the_worker_keeps_serving(echo, tmp_path):
    with _worker(echo, tmp_path) as w:
        with pytest.raises(WorkerError, match="KeyError: 'nope'"):
            w.call("boom")
        with pytest.raises(WorkerError, match="Unknown operation '_private'"):
            w.call("_private")
        assert w.running and w.call("echo") == {"state": {}}


def test_a_worker_that_fails_to_load_raises_and_stops(tmp_path):
    adapter = tmp_path / "b_adapter.py"
    adapter.write_text("def load(**kw): raise ImportError('no torch here')\n")
    worker = _worker(adapter, tmp_path)
    with pytest.raises(WorkerError, match="no torch here"):
        worker.call("anything")
    assert not worker.running


def test_a_dying_worker_puts_its_log_tail_in_the_error(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    with pytest.raises(WorkerError, match=r"(?s)exited \(code 3\).*dying clue") as err:
        worker.call("die", pad=3 * LOG_TAIL_CHARS)
    assert len(worker.log_tail()) == LOG_TAIL_CHARS
    assert worker.log_tail().rstrip().endswith("dying clue in the log")
    assert len(str(err.value)) < 2 * LOG_TAIL_CHARS
    assert not worker.running
    assert worker.call("echo", x=1) == {"state": {}, "x": 1}, "a fresh one starts"
    worker.close()


def test_stderr_none_leaves_the_output_on_the_hosts_terminal(echo, capfd):
    worker = Worker(sys.executable, echo, stderr=None)
    assert worker.call("echo") == {"state": {}}
    with pytest.raises(WorkerError, match="stderr went to this process") as err:
        worker.call("die")
    worker.close()
    assert "dying clue" in capfd.readouterr().err
    assert "dying clue" not in str(err.value) and worker.log_path is None


def test_the_default_log_is_made_on_start_and_deleted_on_close(echo):
    worker = Worker(sys.executable, echo)
    assert worker.log_path is None
    worker.call("echo")
    log = worker.log_path
    assert "import-time noise" in log.read_text()
    worker.close()
    assert not log.exists() and worker.log_path is None


def test_an_explicit_log_is_kept(echo, tmp_path):
    with _worker(echo, tmp_path) as w:
        w.call("echo")
    assert (tmp_path / "w.log").exists()


def test_host_python_variables_do_not_reach_the_worker(echo, tmp_path, monkeypatch):
    """A leaked PYTHONHOME would not even let the worker start."""
    monkeypatch.setenv("PYTHONPATH", "/host/site-packages-that-must-not-leak")
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "no-such-home"))
    monkeypatch.setenv("VIRTUAL_ENV", "/host/venv")
    with _worker(echo, tmp_path) as w:
        assert w.call("environ") == dict.fromkeys(
            ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
        )


def test_the_path_has_the_adapters_folder_and_not_the_working_directory(echo, tmp_path):
    with _worker(echo, tmp_path) as w:
        where = w.call("where")
    assert os.listdir(where["cwd"]) == []
    assert Path(where["path"][0]) == echo.parent
    assert "" not in where["path"]
    assert str(Path(isolated.__file__).parent) not in where["path"]


def test_adapters_can_share_a_helper_module(tmp_path):
    (tmp_path / "shared_helper.py").write_text("def double(x): return 2 * x\n")
    adapter = tmp_path / "h_adapter.py"
    adapter.write_text(
        "from shared_helper import double\n"
        "def load(**kw): return None\n"
        "def twice(state, x): return double(x)\n"
    )
    with _worker(adapter, tmp_path) as w:
        assert w.call("twice", x=21) == 42


def test_close_from_another_thread_waits_for_the_call_in_flight(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    worker.call("echo")
    results = []
    caller = threading.Thread(
        target=lambda: results.append(worker.call("sleep", seconds=1))
    )
    caller.start()
    time.sleep(0.3)  # the call is in flight
    # with a short timeout, a close that did not wait would kill the call in flight
    closer = threading.Thread(target=worker.close, kwargs={"timeout": 0.2})
    closer.start()
    closer.join(0.3)
    assert closer.is_alive(), "close waits for the call"
    caller.join(10)
    closer.join(10)
    assert results == [{"slept": 1}] and not worker.running


def test_kill_does_not_wait_for_the_call_in_flight(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    worker.call("echo")
    errors = []

    def call():
        try:
            worker.call("sleep", seconds=30)
        except WorkerError as error:
            errors.append(error)

    caller = threading.Thread(target=call)
    caller.start()
    time.sleep(0.3)
    started = time.monotonic()
    worker.kill()
    caller.join(10)
    assert time.monotonic() - started < 5 and len(errors) == 1
    assert not worker.running


def test_closing_a_stuck_worker_kills_it_after_the_timeout(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    worker.call("linger")
    proc = worker._proc
    started = time.monotonic()
    worker.close(timeout=0.5)
    assert time.monotonic() - started < 5
    assert proc.poll() is not None and not worker.running


def test_a_closed_pipe_is_reported_as_the_worker_exiting(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    worker.call("echo")
    worker._proc.stdin.close()  # as a close() racing the write would leave it
    with pytest.raises(WorkerError, match="exited"):
        worker.call("echo")
    worker.close()


def test_a_request_that_cannot_be_serialised_leaves_the_worker_alive(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    worker.call("echo")
    circular = {}
    circular["self"] = circular
    with pytest.raises(ValueError, match="[Cc]ircular"):
        worker.call("echo", x=circular)
    assert worker.running
    worker.close()


_HOST_SCRIPT = """\
import sys, threading, time
from ps.isolated import Worker
worker = Worker(sys.executable, sys.argv[1])
print(worker.call("where")["pid"], flush=True)
if sys.argv[2] == "in-flight-forked":
    print(worker.call("fork")["child"], flush=True)
if sys.argv[2].startswith("in-flight"):
    threading.Thread(target=worker.call, args=("sleep",), kwargs={"seconds": 60}, daemon=True).start()
    time.sleep(0.5)
"""


@pytest.mark.parametrize(
    "state",
    [
        "idle",
        "in-flight",
        pytest.param("in-flight-forked", marks=posix_only),
    ],
)
def test_the_host_exits_and_takes_its_workers_with_it(echo, tmp_path, state):
    """At exit every worker is killed, even with a daemon thread inside call()."""
    script = tmp_path / "host.py"
    script.write_text(_HOST_SCRIPT)
    started = time.monotonic()
    out = subprocess.run(
        [sys.executable, str(script), str(echo), state],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stderr
    assert time.monotonic() - started < 10, "exit waited on the worker"
    if os.name != "nt":
        for pid in map(int, out.stdout.split()):  # the worker, and its forked child
            assert _wait_dead(pid), f"{pid} outlived its host"


@posix_only
@pytest.mark.parametrize("stop", ["close", "kill"])
def test_stopping_a_worker_kills_what_it_spawned(echo, tmp_path, stop):
    worker = _worker(echo, tmp_path)
    child = worker.call("fork")["child"]
    started = time.monotonic()
    getattr(worker, stop)()
    assert time.monotonic() - started < 5
    assert _wait_dead(child), "the worker's child survived"


@posix_only
def test_kill_returns_at_once_while_a_forked_child_holds_the_reply_pipe(echo, tmp_path):
    worker = _worker(echo, tmp_path)
    child = worker.call("fork")["child"]
    errors = []
    caller = threading.Thread(
        target=lambda: errors.append(
            pytest.raises(WorkerError, worker.call, "sleep", seconds=30)
        )
    )
    caller.start()
    time.sleep(0.3)
    started = time.monotonic()
    worker.kill()
    caller.join(10)
    assert time.monotonic() - started < 5 and not caller.is_alive() and errors
    assert _wait_dead(child)


class _FakeProc:
    """A worker process whose replies are scripted (a line, or an exception)."""

    def __init__(self, reply):
        self.stdin, self.killed = io.StringIO(), False
        self.stdout = self
        self._reply = reply

    def readline(self):
        if isinstance(self._reply, BaseException):
            raise self._reply
        return self._reply

    def poll(self):
        return 0 if self.killed else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


@pytest.mark.parametrize(
    "reply, error",
    [
        (KeyboardInterrupt(), KeyboardInterrupt),
        ("garbage\n", WorkerError),
        ("[1]\n", WorkerError),
    ],
)
def test_an_interrupted_or_garbled_exchange_kills_the_worker(reply, error, tmp_path):
    procs = []
    w = Worker(
        "python",
        "m_adapter.py",
        stderr=tmp_path / "w.log",
        spawn=lambda *a, **k: procs.append(_FakeProc(reply)) or procs[-1],
    )
    with pytest.raises(error):
        w.call("x")
    assert procs[0].killed and not w.running, "a stale reply must never be read next"


def test_spawn_gets_the_command_and_a_clean_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/host")
    seen = []

    def spawn(argv, **kwargs):
        seen.append((argv, kwargs))
        return _FakeProc('{"ok": true, "result": 7}\n')

    w = Worker(
        "py",
        "a_adapter.py",
        init={"size": "s"},
        env={"X": "1"},
        cwd=tmp_path,
        stderr=tmp_path / "w.log",
        spawn=spawn,
    )
    assert w.call("op") == 7
    argv, kwargs = seen[0]
    assert argv[:3] == ["py", "-u", "-c"]
    assert argv[-2:] == [isolated.__file__, os.path.abspath("a_adapter.py")]
    assert kwargs["cwd"] == str(tmp_path) and kwargs["env"]["X"] == "1"
    assert "PYTHONPATH" not in kwargs["env"]
    assert json.loads(w._proc.stdin.getvalue().splitlines()[0]) == {
        "op": "load",
        "size": "s",
    }


# run_process ----------------------------------------------------------------------------


def test_run_process_interleaves_output_and_cleans_the_environment(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PYTHONPATH", "/host")
    code = (
        "import os, sys\n"
        "print('out', flush=True); print('err', file=sys.stderr, flush=True)\n"
        "print(os.environ.get('PYTHONPATH'), os.environ.get('MINE'), flush=True)\n"
        "print(os.getcwd(), flush=True)\n"
        "sys.exit(2)"
    )
    returncode, output = run_process(
        [sys.executable, "-c", code], cwd=tmp_path, env={"MINE": "1"}
    )
    lines = output.splitlines()
    assert returncode == 2 and lines[:3] == ["out", "err", "None 1"]
    assert Path(lines[3]).resolve() == tmp_path.resolve()


def test_run_process_raises_timeout_expired():
    with pytest.raises(subprocess.TimeoutExpired):
        run_process([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)


@posix_only
def test_run_process_timeout_kills_the_grandchildren_too(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    code = textwrap.dedent(
        """
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        open(sys.argv[1], "w").write(str(child.pid))
        time.sleep(60)
        """
    )
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_process([sys.executable, "-c", code, pid_file], timeout=1)
    assert time.monotonic() - started < 10
    assert _wait_dead(int(pid_file.read_text())), "the grandchild survived"


def test_clean_environ_defaults_to_this_process(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/v")
    monkeypatch.setenv("PS_TEST_KEEP", "1")
    env = clean_environ()
    assert "VIRTUAL_ENV" not in env and env["PS_TEST_KEEP"] == "1"


@posix_only
def test_kill_does_not_wait_on_a_reply_pipe_held_outside_the_group(echo, tmp_path):
    """Closing the reply pipe under a blocked reader would wait for every writer."""
    worker = _worker(echo, tmp_path)
    worker.call("escape")
    caller = threading.Thread(
        target=lambda: pytest.raises(WorkerError, worker.call, "sleep", seconds=30)
    )
    caller.start()
    time.sleep(0.3)
    started = time.monotonic()
    worker.kill()
    assert time.monotonic() - started < 2
    caller.join(10)  # its reader sees EOF once the escaped child ends
    assert not caller.is_alive()


def test_a_relative_python_path_is_resolved_against_the_host_directory(tmp_path):
    w = Worker(os.path.join("envs", "x", "bin", "python"), tmp_path / "a.py")
    assert w.python == os.path.abspath(os.path.join("envs", "x", "bin", "python"))
    assert Worker("python3", tmp_path / "a.py").python == "python3"  # PATH lookup kept


# WorkerPool ---------------------------------------------------------------------------


def test_a_pool_makes_each_key_once_even_across_threads():
    import threading

    made, closed = [], []

    class Fake:
        def __init__(self, key):
            self.key = key

        def close(self):
            closed.append(self.key)

    def make(**key):
        made.append(key)
        time.sleep(0.05)  # an environment build: unguarded threads would all run it
        return Fake(key)

    pool = isolated.WorkerPool(make)
    got = []
    threads = [
        threading.Thread(target=lambda: got.append(pool.get(model="m", threads=2)))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads)
    assert len(made) == 1 and len({id(w) for w in got}) == 1
    assert pool.get(threads=2, model="m") is got[0]  # keyword order is not the key
    assert pool.get(model="m", threads=3) is not got[0]
    pool.close()
    assert len(closed) == 2
    assert pool.get(model="m", threads=2) is not got[0]  # afresh after close


def test_a_failed_make_is_not_cached_and_a_failed_close_does_not_stop_the_others():
    calls = {"n": 0}
    closed = []

    class Fake:
        def __init__(self, bad):
            self.bad = bad

        def close(self):
            closed.append(self.bad)
            if self.bad:
                raise RuntimeError("stuck")

    def make(**key):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("build failed")
        return Fake(key.get("bad", False))

    pool = isolated.WorkerPool(make)
    with pytest.raises(RuntimeError, match="build failed"):
        pool.get(a=1)
    pool.get(a=1)  # tried again
    pool.get(bad=True)
    pool.get(c=3)
    with pytest.warns(UserWarning, match="stuck"):
        pool.close()
    assert sorted(closed) == [False, False, True]


def test_a_pool_key_that_is_not_json_like_is_refused_by_name():
    pool = isolated.WorkerPool(lambda **k: object())
    from pathlib import Path as _P

    assert pool.get(path=_P("/x")) is pool.get(path=str(_P("/x")))  # a Path is its string
    with pytest.raises(ValueError, match="JSON-like"):
        pool.get(opts={1: "a", "b": 2})


def test_a_make_that_asks_its_own_pool_fails_instead_of_hanging():
    pool = isolated.WorkerPool(lambda **k: pool.get(other=1))
    with pytest.raises(RuntimeError, match="same pool"):
        pool.get(a=1)
    assert pool.get.__self__ is pool  # still usable: the lock was released
    pool._make = lambda **k: object()
    assert pool.get(a=1) is pool.get(a=1)


def test_a_pool_can_be_given_its_own_idea_of_a_key():
    pool = isolated.WorkerPool(lambda **k: object(), key=lambda k: k["model"])
    assert pool.get(model="m", threads=1) is pool.get(model="m", threads=8)
    assert pool.get(model="n") is not pool.get(model="m")


def test_a_worker_that_fails_to_close_is_a_warning():
    class Stuck:
        def close(self):
            raise RuntimeError("stuck")

    pool = isolated.WorkerPool(lambda **k: Stuck())
    pool.get(a=1)
    with pytest.warns(UserWarning, match="stuck"):
        pool.close()


def test_threads_of_one_process_exclude_each_other_on_a_lock_file(tmp_path, monkeypatch):
    """Even when the OS lock lets a second thread of the process in (NFS flock), the thread lock holds it out."""
    import threading
    import time

    monkeypatch.setattr(isolated, "_try_lock", lambda fd: True)  # an OS lock that excludes no thread
    inside, overlap = [0], []

    def work():
        with isolated._file_lock(tmp_path / "x.lock", timeout_s=10):
            inside[0] += 1
            overlap.append(inside[0])
            time.sleep(0.05)
            inside[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert overlap == [1, 1, 1, 1]


def test_a_thread_waiting_on_a_lock_file_times_out_and_tells_once(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(isolated, "_try_lock", lambda fd: True)  # only the thread lock excludes
    held, release, told = threading.Event(), threading.Event(), []

    def hold():
        with isolated._file_lock(tmp_path / "y.lock", timeout_s=5):
            held.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(TimeoutError, match="another thread"):
            with isolated._file_lock(tmp_path / "y.lock", timeout_s=0.3, on_wait=lambda: told.append(1)):
                pass
        assert told == [1]

        waiter = threading.Thread(
            target=lambda: isolated._file_lock(tmp_path / "y.lock", timeout_s=float("inf")).__enter__()
        )  # an unbounded wait must not overflow
        waiter.daemon = True
        waiter.start()
        waiter.join(0.3)
        assert waiter.is_alive()  # waiting, not crashed
    finally:
        release.set()
        t.join(10)


@pytest.mark.skipif(os.name == "nt", reason="flock belongs to the open file on POSIX")
def test_releasing_a_lock_file_frees_it_though_a_copy_of_the_descriptor_remains(tmp_path):
    """A child forked at an unlucky moment keeps such a copy."""
    path = tmp_path / "z.lock"
    with isolated._file_lock(path, timeout_s=5):
        copy = os.dup(isolated._HELD_FILES[-1][0])
    try:
        with isolated._file_lock(path, timeout_s=0.3):
            pass
    finally:
        os.close(copy)


def test_a_replaced_lock_file_leaves_no_open_descriptor(tmp_path, monkeypatch):
    path = tmp_path / "w.lock"
    opened, closed = [], []
    real_open, real_close = os.open, os.close
    answers = iter([False])  # replaced once, then the file that is there

    def spy_open(target, *args, **kwargs):
        fd = real_open(target, *args, **kwargs)
        if target == path:
            opened.append(fd)
        return fd

    def spy_close(fd):
        if fd in opened:
            closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(isolated, "_is_file_at", lambda fd, p: next(answers, True))
    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    with isolated._file_lock(path, timeout_s=5):
        pass
    assert len(opened) == 2
    assert sorted(closed) == sorted(opened)
