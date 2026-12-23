"""What a ``Command`` called with a list hands to its ``run``: every item, as it is."""

import json
import os
import shlex
import subprocess
import sys

import pytest

from ps import base
from ps.base import Command
from ps.util import run, shlex_split

posix_only = pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell or rm")

ITEMS = [
    "-r",
    "my dir",
    "",
    "it's",
    'say "hi"',
    "a\\b",
    "*.txt",
    "$HOME",
    "two\nlines",
    "# not a comment",
    "accentué",
]


def _echo_argv(tmp_path, **kwargs):
    """A command that prints the arguments it received, as JSON."""
    script = tmp_path / "echo_argv.py"
    script.write_text("import json, sys; print(json.dumps(sys.argv[1:]))")
    return Command(
        f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}", **kwargs
    )


def test_the_items_of_a_list_reach_the_command_as_they_are(tmp_path):
    assert json.loads(_echo_argv(tmp_path)(ITEMS)) == ITEMS


def test_any_iterable_of_items_does(tmp_path):
    assert json.loads(_echo_argv(tmp_path)(x for x in ("a b", "c"))) == ["a b", "c"]


def test_a_string_is_still_split_and_still_honours_its_quotes(tmp_path):
    assert json.loads(_echo_argv(tmp_path)("-l 'my dir' x")) == ["-l", "my dir", "x"]


@posix_only
def test_a_list_reaches_a_shell_run_as_it_is_too(tmp_path):
    def shell(instruction):
        return subprocess.run(instruction, shell=True, capture_output=True).stdout

    assert json.loads(_echo_argv(tmp_path, run=shell)(ITEMS)) == ITEMS


@posix_only
def test_rm_removes_the_named_folder_and_not_its_words(tmp_path):
    for name in ("my dir", "my", "dir"):
        (tmp_path / name).mkdir()
    Command("rm", cwd=tmp_path)(["-r", "my dir"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dir", "my"]


def test_plain_words_are_not_quoted():
    assert Command("ls").instruction_str(["-la", "/tmp/x"]) == "ls -la /tmp/x"


@pytest.mark.parametrize("item", [3, 0, None, False, b"", b"x"])
def test_an_item_that_is_not_a_string_is_refused(item):
    with pytest.raises(TypeError):
        Command("ls").instruction_str(["-n", item])


@pytest.mark.parametrize("item", [*ITEMS, "C:\\my dir\\x", "C:\\my dir\\", "\\\\srv\\x"])
def test_the_default_run_reads_back_the_windows_form(item):
    assert shlex_split(base._quote_item(item, windows=True)) == [item]


def test_the_windows_form_is_one_that_cmd_reads_too():
    """``cmd.exe`` does not know single quotes."""
    assert base._quote_item("C:\\my dir\\x", windows=True) == '"C:\\my dir\\x"'


def test_run_splits_each_of_its_parts():
    echo = "cmd /c echo" if os.name == "nt" else "echo"
    assert run(f"{echo} a", "b c") == b"a b c"
