"""A stale environment stops reading as ready before any of it is removed."""

import shutil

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
