"""A stale environment stops reading as ready before any of it is removed."""

import os
import shutil

import pytest

from ps.isolated import (
    EnvSpec,
    _clear_env_dir,
    _write_marker,
    is_env_ready,
    venv_python,
)


def test_a_folder_being_cleared_is_not_ready(tmp_path, monkeypatch):
    spec = EnvSpec(name="e", requirements=())
    path = tmp_path / "env"
    python = venv_python(path)
    python.parent.mkdir(parents=True)
    python.touch()
    _write_marker(path, "m.json", spec, spec.digest())
    assert is_env_ready(spec, path, marker="m.json")

    seen = []
    monkeypatch.setattr(
        shutil,
        "rmtree",
        lambda p: seen.append(is_env_ready(spec, p, marker="m.json")),
    )
    _clear_env_dir(path, "m.json")
    assert seen == [False]


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="needs POSIX symlinks")
def test_a_linked_folder_is_refused_and_stays_ready(tmp_path):
    spec = EnvSpec(name="e", requirements=())
    real = tmp_path / "real"
    python = venv_python(real)
    python.parent.mkdir(parents=True)
    python.touch()
    _write_marker(real, "m.json", spec, spec.digest())
    link = tmp_path / "env"
    link.symlink_to(real)
    with pytest.raises(RuntimeError, match="symbolic link"):
        _clear_env_dir(link, "m.json")
    assert is_env_ready(spec, link, marker="m.json")
