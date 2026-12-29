"""Tests for ps.isolated's pinned git sources: GitSource, ensure_git_source,
check_git_source and Runtime(source=). Real git on local repositories (no
network); a fake ``run`` only for races and failures git cannot be made to produce.
"""

import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from ps.isolated import (
    GitSource,
    Runtime,
    RuntimeNotInstalled,
    SourceMismatch,
    check_git_source,
    ensure_git_source,
)
from ps import isolated

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
QUIET = dict(log=lambda message: None)


def _git(*args, cwd):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd, check=True, capture_output=True,
    )


@pytest.fixture
def upstream(tmp_path):
    """A local repository with two commits; ``(url, first_sha, second_sha)``."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git("init", "--quiet", cwd=repo)
    (repo / "code.py").write_text("v = 1\n")
    _git("add", "code.py", cwd=repo)
    _git("commit", "--quiet", "-m", "one", cwd=repo)
    first = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    (repo / "code.py").write_text("v = 2\n")
    _git("commit", "--quiet", "-am", "two", cwd=repo)
    second = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return repo.as_uri(), first, second, repo


HOLDER = """
import sys, time
from pathlib import Path
from ps.isolated import _file_lock
with _file_lock(Path(sys.argv[1]), timeout_s=5):
    print("held", flush=True)
    time.sleep(120)
"""


def _hold(lock, *, code=HOLDER):
    """A process of this test's own that holds ``lock``; stop it with :func:`_end`."""
    root = str(Path(isolated.__file__).resolve().parents[1])
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(lock)],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": root},
    )
    assert holder.stdout.readline().strip() == "held"
    return holder


def _end(holder):
    holder.kill()
    holder.wait()
    holder.stdout.close()


def test_a_source_needs_a_full_sha():
    with pytest.raises(ValueError, match="full commit SHA"):
        GitSource("https://example.org/r.git", "81aeb3a")
    with pytest.raises(ValueError, match="full commit SHA"):
        GitSource("https://example.org/r.git", "A" * 40)  # git prints lowercase


@needs_git
def test_fetches_the_pinned_commit_not_the_tip(upstream, tmp_path, monkeypatch):
    url, first, second, _ = upstream
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))  # must not reach git
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "elsewhere-index"))
    path = ensure_git_source(GitSource(url, first), tmp_path / "src" / "x", **QUIET)
    assert path == tmp_path / "src" / "x"
    assert (path / "code.py").read_text() == "v = 1\n"  # the tip says v = 2
    assert not path.with_name("x.partial").exists() and not path.with_name("x.lock").exists()
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_INDEX_FILE")
    tip = ensure_git_source(GitSource(url, second), tmp_path / "y", **QUIET)
    log = subprocess.check_output(["git", "-C", str(tip), "log", "--format=%H"], text=True)
    assert log.split() == [second]  # only the commit: its parent was not fetched


@needs_git
def test_a_checkout_is_reused_and_checked(upstream, tmp_path):
    url, first, second, _ = upstream
    source = GitSource(url, first)
    path = ensure_git_source(source, tmp_path / "x", **QUIET)
    calls = []
    def counting(command, **kw):
        calls.append(next(a for a in command if a in ("init", "fetch", "rev-parse", "status")))
        return subprocess.run(command, **kw)
    (path / "venv-or-weights").mkdir()  # untracked files are fine
    assert ensure_git_source(source, path, run=counting, **QUIET) == path
    assert calls == ["rev-parse", "status"]  # no fetch


@needs_git
def test_edits_to_tracked_files_are_refused(upstream, tmp_path):
    url, first, _, _ = upstream
    source = GitSource(url, first)
    path = ensure_git_source(source, tmp_path / "x", **QUIET)
    (path / "code.py").write_text("v = 'patched'\n")
    with pytest.raises(SourceMismatch, match="edits to tracked files"):
        ensure_git_source(source, path, **QUIET)


@needs_git
def test_a_checkout_at_another_commit_is_refused_with_the_way_back(upstream, tmp_path):
    url, first, second, _ = upstream
    path = ensure_git_source(GitSource(url, second), tmp_path / "x", **QUIET)
    with pytest.raises(SourceMismatch) as error:
        check_git_source(GitSource(url, first), path)
    message = str(error.value)
    assert f"at {second[:12]}, not the pinned {first[:12]}" in message
    # the commands in the message do move it
    for line in message.split("\n\n", 1)[1].splitlines():
        subprocess.run(line, shell=True, check=True, capture_output=True)
    assert check_git_source(GitSource(url, first), path) == path
    assert (path / "code.py").read_text() == "v = 1\n"


@needs_git
def test_a_folder_that_is_not_a_checkout_is_refused(upstream, tmp_path):
    url, first, _, repo = upstream
    inside = repo / "sub"  # inside another repository: not a checkout of its own
    inside.mkdir()
    with pytest.raises(SourceMismatch, match="(?s)not a git checkout.*fetch"):
        check_git_source(GitSource(url, first), inside)
    (inside / "something").write_text("x")
    with pytest.raises(SourceMismatch, match="delete or move it"):
        check_git_source(GitSource(url, first), inside)
    assert isinstance(SourceMismatch("x"), RuntimeNotInstalled)  # hosts catch either


@needs_git
def test_runtime_with_a_source_checks_its_root(upstream, tmp_path):
    url, first, second, _ = upstream
    rt = Runtime(name="r", setup="cd {root} && make", default_dir=str(tmp_path),
                 python="bin/py", source=GitSource(url, first))
    hint = rt.hint()
    assert f"fetch --quiet --depth 1 {url} {first}" in hint
    assert hint.index("git init") < hint.index("make")
    with pytest.raises(RuntimeNotInstalled):
        rt.interpreter()
    root = ensure_git_source(GitSource(url, second), rt.root(), **QUIET)
    (root / "bin").mkdir()
    (root / "bin" / "py").write_text("")
    with pytest.raises(SourceMismatch, match="not the pinned"):
        rt.interpreter()
    with pytest.raises(SourceMismatch, match="re-run the install step:\n\ncd .* && make"):
        rt.interpreter()
    unpinned = Runtime(name="r", setup="x", default_dir=str(tmp_path), python="bin/py")
    assert unpinned.interpreter() == root / "bin" / "py"  # no source, no check


@needs_git
def test_a_runtime_sees_a_checkout_moved_after_its_first_check(upstream, tmp_path):
    url, first, second, _ = upstream
    rt = Runtime(name="r", setup="", default_dir=str(tmp_path), python="bin/py",
                 source=GitSource(url, first))
    root = ensure_git_source(GitSource(url, first), rt.root(), **QUIET)
    (root / "bin").mkdir()
    (root / "bin" / "py").write_text("")
    assert rt.interpreter() == root / "bin" / "py"
    (root / "code.py").write_text("edited after the check\n")
    with pytest.raises(SourceMismatch, match="edits"):
        rt.interpreter()
    subprocess.run(["git", "-C", str(root), "checkout", "--", "code.py"], check=True)
    for command in GitSource(url, second).fetch_commands(root)[1:2]:
        subprocess.run(command, check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "reset", "--soft", second], check=True)
    with pytest.raises(SourceMismatch, match="not the pinned"):
        rt.interpreter()


@needs_git
def test_a_runtime_named_by_its_variable_warns_instead(upstream, tmp_path, monkeypatch):
    url, first, second, _ = upstream
    root = ensure_git_source(GitSource(url, second), tmp_path / "mine", **QUIET)
    (root / "bin").mkdir()
    (root / "bin" / "py").write_text("")
    monkeypatch.setenv("PS_TEST_RT", str(root))
    rt = Runtime(name="r", setup="", default_dir=str(tmp_path / "rt"), env_var="PS_TEST_RT",
                 python="bin/py", source=GitSource(url, first))
    with pytest.warns(UserWarning, match="PS_TEST_RT names a runtime that is not the pinned one"):
        assert rt.interpreter() == root / "bin" / "py"


@needs_git
def test_an_interrupted_real_fetch_is_cleared_and_redone(upstream, tmp_path):
    url, first, second, _ = upstream
    partial = tmp_path / "x.partial"  # a real one: git's read-only objects included
    for command in GitSource(url, second).fetch_commands(partial)[:2]:
        subprocess.run(command, check=True, capture_output=True)
    path = ensure_git_source(GitSource(url, first), tmp_path / "x", **QUIET)
    assert (path / "code.py").read_text() == "v = 1\n" and not partial.exists()


class FakeGit:
    """``run`` for git: makes ``.git`` on init, answers rev-parse and status."""

    def __init__(self, head, *, edits=""):
        self.head, self.edits, self.commands = head, edits, []

    def __call__(self, command, check, capture_output, text, env):
        self.commands.append(command[1:])
        if command[1] == "init":
            Path(command[-1], ".git").mkdir(parents=True)
            return types.SimpleNamespace(stdout="")
        out = self.head + "\n" if "rev-parse" in command else self.edits if "status" in command else ""
        return types.SimpleNamespace(stdout=out)


def test_losing_the_rename_race_keeps_the_winners_copy(tmp_path):
    source = GitSource("https://example.org/r.git", "e" * 40)
    final = tmp_path / "x"

    class Racing(FakeGit):
        def __call__(self, command, **kw):
            if command[1] == "-C" and command[3] == "checkout":
                (final / ".git").mkdir(parents=True)  # another process finishes first
                (final / "theirs").write_text("x")
            return super().__call__(command, **kw)

    assert ensure_git_source(source, final, run=Racing(source.commit), **QUIET) == final
    assert (final / "theirs").exists() and not list(tmp_path.glob("x.partial*"))


def test_an_interrupted_fetch_is_started_afresh(tmp_path):
    source = GitSource("https://example.org/r.git", "c" * 40)
    partial = tmp_path / "x.partial"
    partial.mkdir()
    (partial / "half-written").write_text("x")
    path = ensure_git_source(source, tmp_path / "x", run=FakeGit(source.commit), **QUIET)
    assert not partial.exists() and not (path / "half-written").exists()


def test_a_server_refusing_a_sha_gets_a_blobless_fetch(tmp_path):
    source = GitSource("https://example.org/r.git", "b" * 40)

    class NoShaWant(FakeGit):
        def __call__(self, command, **kw):
            if "--depth" in command:
                raise subprocess.CalledProcessError(128, command, stderr="error: Server does not allow request for unadvertised object")
            return super().__call__(command, **kw)

    run = NoShaWant(source.commit)
    assert ensure_git_source(source, tmp_path / "x", run=run, **QUIET) == tmp_path / "x"
    fetches = [c for c in run.commands if "fetch" in c and "--depth" not in c]
    assert len(fetches) == 1 and "--filter=blob:none" in fetches[0]
    assert ["checkout", "--quiet", "--detach", source.commit] == [c for c in run.commands if "checkout" in c][0][2:]


def test_other_fetch_failures_are_not_retried(tmp_path):
    def run(command, **kw):
        if "fetch" in command:
            raise subprocess.CalledProcessError(128, command, stderr="fatal: repository not found")
        return FakeGit("a" * 40)(command, **kw)

    with pytest.raises(RuntimeError, match="--depth 1 .* failed: fatal: repository not found"):
        ensure_git_source(GitSource("https://example.org/r.git", "a" * 40), tmp_path / "x", run=run, **QUIET)


@needs_git
def test_a_commit_on_no_branch_says_so_after_the_fallback(upstream, tmp_path, monkeypatch):
    url, *_ = upstream
    real = subprocess.run

    def refusing(command, **kw):
        if "--depth" in command:
            raise subprocess.CalledProcessError(128, command, stderr="fatal: not our ref")
        return real(command, **kw)

    with pytest.raises(RuntimeError, match="not on any branch or tag"):
        ensure_git_source(GitSource(url, "f" * 40), tmp_path / "x", run=refusing, **QUIET)


def test_ssh_never_prompts_unless_the_caller_set_it(tmp_path, monkeypatch):
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    monkeypatch.delenv("GIT_SSH", raising=False)
    assert "BatchMode=yes" in isolated._git_environ()["GIT_SSH_COMMAND"]


def test_a_second_waiter_reuses_the_first_fetch(tmp_path):
    import threading

    source = GitSource("https://example.org/r.git", "a" * 40)
    final, run = tmp_path / "x", FakeGit("a" * 40)
    held = threading.Event()

    def first_fetches():
        with isolated._file_lock(final.with_name("x.fetch-lock"), timeout_s=5):
            held.set()
            time.sleep(0.2)
            (final / ".git").mkdir(parents=True)

    threading.Thread(target=first_fetches).start()
    assert held.wait(5)
    assert ensure_git_source(source, final, run=run, **QUIET) == final
    assert not any("fetch" in c or "init" in c for c in run.commands)  # only checked


def test_git_runs_without_location_variables_and_never_prompts(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i key")
    seen = {}

    def run(command, **kw):
        seen.update(kw["env"])
        return FakeGit("a" * 40)(command, **kw)

    ensure_git_source(GitSource("https://example.org/r.git", "a" * 40), tmp_path / "x", run=run, **QUIET)
    assert "GIT_DIR" not in seen and seen["GIT_SSH_COMMAND"] == "ssh -i key"
    assert seen["GIT_TERMINAL_PROMPT"] == "0"


def test_a_git_failure_carries_its_message(tmp_path):
    def run(command, **kw):
        if "fetch" in command:
            raise subprocess.CalledProcessError(128, command, stderr="fatal: no such commit")
        return FakeGit("f" * 40)(command, **kw)

    with pytest.raises(RuntimeError, match="git -C .* fetch .* failed: fatal: no such commit"):
        ensure_git_source(GitSource("https://example.org/r.git", "f" * 40), tmp_path / "x", run=run, **QUIET)
    assert not (tmp_path / "x").exists()  # nothing half-made in place


def test_missing_git_says_how_to_get_it(tmp_path):
    def run(command, **kw):
        raise FileNotFoundError(command[0])

    with pytest.raises(RuntimeNotInstalled, match="git-scm"):
        ensure_git_source(GitSource("https://example.org/r.git", "f" * 40), tmp_path / "x", run=run, **QUIET)


def test_a_held_lock_times_out_with_a_hint(tmp_path):
    lock, told = tmp_path / "x.fetch-lock", []
    holder = _hold(lock)
    try:
        with pytest.raises(TimeoutError, match="x.fetch-lock has been locked by another process"):
            ensure_git_source(GitSource("https://example.org/r.git", "d" * 40), tmp_path / "x",
                              run=FakeGit("d" * 40), lock_timeout_s=0, log=told.append)
        assert ["Waiting for another process" in m for m in told] == [True]
        assert holder.poll() is None and lock.exists()  # someone else's lock is left alone
    finally:
        _end(holder)


def test_the_lock_is_released_on_error(tmp_path):
    lock = tmp_path / "l.lock"
    with pytest.raises(KeyError):
        with isolated._file_lock(lock, timeout_s=0):
            raise KeyError
    with isolated._file_lock(lock, timeout_s=0):  # free again
        pass


def test_a_sha256_commit_is_accepted():
    assert GitSource("https://example.org/r.git", "c" * 64).commit == "c" * 64


KILLED = """
import sys, time
from ps.isolated import GitSource, ensure_git_source
def run(command, **kw):  # init makes the folder, then the fetch never ends
    if "init" in command:
        import pathlib
        pathlib.Path(command[-1], "half").mkdir(parents=True)
    if "fetch" in command:
        print("held", flush=True)
        time.sleep(120)
    import types
    return types.SimpleNamespace(stdout="")
ensure_git_source(GitSource("https://example.org/r.git", "a" * 40), sys.argv[1], run=run)
"""


def test_a_fetch_that_was_killed_blocks_nobody(tmp_path):
    source = GitSource("https://example.org/r.git", "a" * 40)
    _end(_hold(tmp_path / "x", code=KILLED))
    assert len(list(tmp_path.glob("x.partial-*/half"))) == 1
    path = ensure_git_source(source, tmp_path / "x", run=FakeGit("a" * 40), lock_timeout_s=2, **QUIET)
    assert (path / ".git").is_dir() and not (path / "half").exists()
    assert not list(tmp_path.glob("x.partial*"))


def test_a_fetch_shares_no_folder_with_one_that_may_still_run(tmp_path, monkeypatch):
    used = []

    class Failing(FakeGit):
        def __call__(self, command, **kw):
            if command[1] == "init":
                used.append(Path(command[-1]))
            if "fetch" in command and len(used) < 2:
                raise subprocess.CalledProcessError(128, command, stderr="fatal: hung up")
            return super().__call__(command, **kw)

    source, run = GitSource("https://example.org/r.git", "a" * 40), Failing("a" * 40)
    with pytest.raises(RuntimeError, match="hung up"):
        ensure_git_source(source, tmp_path / "x", run=run, **QUIET)
    for name in ("x.partial-notes", "x.partial-0123456789", "y.partial"):  # not a fetch's
        (tmp_path / name).mkdir()

    def still_written_to(path):
        raise OSError(39, "Directory not empty")

    monkeypatch.setattr(isolated, "_rmtree", still_written_to)
    told = []
    path = ensure_git_source(source, tmp_path / "x", run=run, log=told.append)
    assert (path / ".git").is_dir() and used[0] != used[1]
    assert [str(used[0]) in m for m in told] == [True, False]  # what is left is named
    assert {p.name for p in tmp_path.iterdir()} == {
        "x", "x.fetch-lock", used[0].name, "x.partial-notes", "x.partial-0123456789", "y.partial",
    }  # fmt: skip


@needs_git
@pytest.mark.skipif(os.name == "nt", reason="a shell script holds the server back")
def test_a_git_that_outlives_its_fetch_does_not_break_the_next(upstream, tmp_path, monkeypatch):
    url, _, second, _ = upstream
    slow = tmp_path / "slow.sh"  # the server's side of a fetch, half a second late
    slow.write_text('#!/bin/sh\nsleep 0.5\nexec "$@"\n')
    slow.chmod(0o755)
    config = tmp_path / "gitconfig"
    config.write_text(f"[uploadpack]\n\tpackObjectsHook = {slow}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    started = []

    def killed(command, **kw):  # as if killed while its git fetches: the git runs on
        if "fetch" in command:
            started.append(subprocess.Popen(command, stderr=subprocess.DEVNULL))
            time.sleep(0.25)
            raise KeyboardInterrupt
        return subprocess.run(command, **kw)

    with pytest.raises(KeyboardInterrupt):
        ensure_git_source(GitSource(url, second), tmp_path / "x", run=killed, **QUIET)
    try:
        path = ensure_git_source(GitSource(url, second), tmp_path / "x", **QUIET)
        assert (path / "code.py").read_text() == "v = 2\n"
    finally:
        started[0].wait(30)


def test_a_lock_folder_an_older_version_left_is_no_lock(tmp_path):
    (tmp_path / "x.lock").mkdir()
    source = GitSource("https://example.org/r.git", "a" * 40)
    path = ensure_git_source(source, tmp_path / "x", run=FakeGit("a" * 40), lock_timeout_s=0, **QUIET)
    assert (path / ".git").is_dir() and (tmp_path / "x.lock").is_dir()
