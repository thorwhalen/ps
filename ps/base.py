"""Base objects for ps.

The supported ways to change *how* a command is run are ``Command(run=...)`` and
``Commands(factory=...)``. The module-level ``run`` name here is an implementation
detail: rebinding it is not a supported extension point.
"""

import os
from functools import partial, wraps
from shlex import quote as shlex_quote
from subprocess import DEVNULL
from typing import Optional, Union
from warnings import warn
from collections.abc import Iterable, Callable

# Note: because typing.Mapping made Commands have signature (*args, **kwargs):
from collections.abc import Mapping
from ps.util import (
    run,
    str_if_bytes,
    local_identifier_command_dict,
    IdentifierCommandDict,
    IdentifiedCommands,
    ProcessTimeout,
)

from dataclasses import dataclass


def mk_raw_command_func(command: str):
    def run_command(command_args_str: str = ""):
        return run_command(command_args_str + " " + command)

    return run_command


def _quote_item(item: str, *, windows: bool | None = None) -> str:
    """``item`` quoted, so that whatever splits the instruction reads it back whole.

    The default ``run`` splits as a POSIX shell does, on every platform. ``cmd.exe``,
    which a custom ``run`` may use on Windows, knows only double quotes: they are used
    there for the items both read alike. Not protected from ``cmd.exe``: a ``%VAR%``,
    and an item with a ``"``, a double backslash or a final one.

    >>> _quote_item("-la"), _quote_item("my dir", windows=False)
    ('-la', "'my dir'")
    >>> _quote_item("my dir", windows=True)
    '"my dir"'
    """
    if not isinstance(item, str):  # shlex.quote makes an empty argument of None and 0
        raise TypeError(f"the items of a list are strings, not {item!r}")
    windows = os.name == "nt" if windows is None else windows
    quoted = shlex_quote(item)
    if windows and quoted != item:
        read_alike = not ('"' in item or "\\\\" in item or item.endswith("\\"))
        if read_alike:
            return f'"{item}"'
    return quoted


# TODO: Figure out the standard CLI language: command, instruction, argument, parameter


def first_valid_result(
    funcs, *args, _is_valid=bool, _ignore_exceptions=(Exception,), **kwargs
):
    for func in funcs:
        try:
            result = func(*args, **kwargs)
            if _is_valid(result):
                return result
        except _ignore_exceptions:
            pass


# Doc probes run an arbitrary executable just to read its documentation, so they
# get a default bound. Trivial commands answer in well under a tenth of a second,
# but a heavy CLI (a cloud SDK, a JVM-backed tool) can legitimately take a second
# or three, so the bound is loose enough to let those through and tight enough
# that a command which is never going to answer does not become a hang.
# It is read at *call* time, so raising or lowering it at runtime takes effect;
# every probe also takes an explicit ``timeout``, and so does ``find_doc``.
# Worst case for one probe is DFLT_DOC_TIMEOUT + ps.util._REAP_TIMEOUT, and the
# default ``find_doc`` runs two probes.
DFLT_DOC_TIMEOUT = 5.0


def _doc_probe(instruction, *, timeout, stdin):
    """Run a documentation-producing ``instruction``, bounded, and return its text.

    ``timeout=None`` means ``DFLT_DOC_TIMEOUT`` (read now, not at import time).
    """
    if timeout is None:
        timeout = DFLT_DOC_TIMEOUT
    return str_if_bytes(run(instruction, timeout=timeout, stdin=stdin))


def man_1_page_str(command, *, timeout=None, stdin=DEVNULL):
    """The ``man 1 <command>`` page, as a string.

    :param timeout: Seconds to allow the probe. ``None`` means ``DFLT_DOC_TIMEOUT``.
    :param stdin: What the probe's stdin should be. Closed by default: a command
    that waits on input must not hang the caller. ``None`` inherits ours.
    """
    return _doc_probe(f"man 1 {command}", timeout=timeout, stdin=stdin)


def dash_dash_help_str(command, *, timeout=None, stdin=DEVNULL):
    """The ``<command> --help`` output, as a string.

    :param timeout: Seconds to allow the probe. ``None`` means ``DFLT_DOC_TIMEOUT``.
    Plenty of tools (GUI launchers especially) ignore ``--help`` and never return.
    :param stdin: What the probe's stdin should be. Closed by default. ``None``
    inherits ours -- which some CLIs use to size the help text they print.
    """
    return _doc_probe(f"{command} --help", timeout=timeout, stdin=stdin)


get_doc_options = {
    "man_1_page_str": man_1_page_str,
    "dash_dash_help_str": dash_dash_help_str,
}


def _warn_if_timed_out(doc_finder):
    """``doc_finder``, wrapped to report a timeout before it is swallowed.

    ``find_doc`` degrades to the next finder when one raises, which is what keeps
    ``__doc__`` from hanging -- but it would also make a doc that vanished to a
    timeout indistinguishable from a genuinely undocumented command.
    """

    @wraps(doc_finder)
    def finder(command, **kwargs):
        try:
            return doc_finder(command, **kwargs)
        except ProcessTimeout as timed_out:
            warn(f"Gave up documenting {command!r}: {timed_out}")
            raise

    return finder


def find_doc(
    command, *, doc_finders=(man_1_page_str, dash_dash_help_str), timeout=None
):
    """The first non-empty documentation string any of ``doc_finders`` can produce.

    Because ``first_valid_result`` swallows exceptions, a probe that times out
    simply falls through to the next finder (warning as it goes, so the loss is
    attributable), and a command that no finder can document ends up with an
    empty doc rather than a hang. Note that a single explicitly-passed
    ``get_doc`` (see ``Command.help_str``) has no such fallback, so its
    ``ps.util.ProcessTimeout`` propagates to the caller.

    :param doc_finders: The probes to try, in order.
    :param timeout: Seconds to allow each probe. ``None`` (the default) leaves
    each finder to its own default, and is the only value that is safe with
    ``doc_finders`` that don't take a ``timeout``.
    """
    finder_kwargs = {} if timeout is None else {"timeout": timeout}
    finders = map(_warn_if_timed_out, doc_finders)
    return first_valid_result(finders, command, **finder_kwargs)


_dflt_run = run  # to use when context overwrites "run" name


class _ClassOrInstanceDoc:
    """A ``__doc__`` that is ``class_doc`` on the class and ``help_str()`` on an instance.

    A plain ``property`` would hide the class docstring: on the class it is the
    property object itself, so ``doctest`` and ``help`` find no docstring.
    """

    def __init__(self, class_doc: str):
        self.class_doc = class_doc

    def __get__(self, instance, owner=None):
        if instance is None:
            return self.class_doc
        return instance.help_str()


class Command:
    """
    A ``Command`` runs a specific shell script for you in a specific manner.
    The ``run`` function is the general function to do that, and we saw
    that you can curry `run` to specify what and how to run.
    ``Command`` just wraps such a curried ``run`` function
    (or any compliant run function you provide),
    and specifies what executable (the ``command`` argument) to actually run.

    So not much over a curried ``run``.

    But what it does do as well is set up the ability to do other things
    that may be specific to the executable you're running, such as
    giving your (callable) command instance a signature, some docs, or
    a help method.

    >>> import os
    >>> pwd = Command('pwd')
    >>> os.path.isdir(pwd())
    True
    >>> assert pwd.__doc__  # docs exist (and are non-empty)!
    >>> # To print the docs:
    >>> pwd.help()  # doctest: +SKIP
    PWD(1)                    BSD General Commands Manual                   PWD(1)

    NAME
         pwd -- return working directory name

    SYNOPSIS
         pwd [-L | -P]
    ...


    """

    def __init__(
        self,
        command: str,
        run: Callable | None = None,
        get_doc: Callable[[str], str] = find_doc,
        **run_kwargs,
    ):
        self.command = command
        run = run or _dflt_run
        if run_kwargs:
            run = partial(run, **run_kwargs)
        self.run = run
        self.get_doc = get_doc

    def __call__(self, args: Iterable = ""):
        """Run the command with ``args``: a string, split as a shell would, or a list
        (any iterable of strings), whose items reach the command as they are."""
        return self.raw_call(args)

    def raw_call(self, args: Iterable = ""):
        return self.run(self.instruction_str(args))

    def instruction_str(self, args: Iterable):
        """The one string given to ``run``; the items of a list are quoted in it.

        >>> Command("rm").instruction_str("-r my dir")
        'rm -r my dir'
        >>> import shlex
        >>> shlex.split(Command("rm").instruction_str(["-r", "my dir"]))
        ['rm', '-r', 'my dir']
        """
        if isinstance(args, str):
            args_str = args
        else:
            args_str = " ".join(map(_quote_item, args))
        return f"{self.command} {args_str}"

    # The class docstring stays reachable on the class (for doctest and ``help``),
    # while an instance's ``__doc__`` is its command's help (thorwhalen/ps#6).
    __doc__ = _ClassOrInstanceDoc(__doc__)

    # TODO: Include 'intelligence' to find the appropriate help string
    def help_str(self, get_doc=None):
        get_doc = get_doc or self.get_doc
        if isinstance(get_doc, str):
            if get_doc not in get_doc_options:
                raise ValueError(
                    f"get_doc not found. Specify a function or one of {get_doc_options}"
                )
            get_doc = get_doc_options[get_doc]
        return get_doc(self.command) or ""

    def help(self, get_doc=None):
        return print(self.help_str(get_doc))


def _ensure_identifier_keyed_dict(
    commands: IdentifiedCommands,
) -> IdentifierCommandDict:
    if callable(commands):
        commands = commands()
    if isinstance(commands, Mapping):
        d = dict(commands)
    else:
        d = {x: x for x in commands}
    non_identifier_keys = list(filter(lambda x: not x.isidentifier(), d))
    if non_identifier_keys:
        raise ValueError(f"These were not identifiers: {non_identifier_keys}")
    return d


class Commands(Mapping):
    r"""
    A collection of commands.

    The general usage is that you can specify a mapping between valid python identifiers
    (alphanumerical strings (and underscores) that don't start with a number) and
    functions. If instead of functions you specify a string, a ``factory`` comes
    in play to make a function based on your string.
    By default, it will consider it as a console command and give you a function that
    runs it.

    >>> import os
    >>>
    >>> c = Commands({
    ...     'current_dir': 'pwd',
    ...     'sys_listdir': 'ls -l',
    ...     'listdir': os.listdir,
    ...     'echo': Command('echo', egress=lambda x: print(x.decode().strip())),
    ... })
    >>>
    >>> list(c)
    ['current_dir', 'sys_listdir', 'listdir', 'echo']
    >>> current_folder = c.current_dir()
    >>> os.path.isdir(current_folder)
    True
    >>> b = c.sys_listdir()
    >>> b[:40]  # doctest: +SKIP
    b'total 56\n-rw-r--r--@ 1 Thor.Whalen  staf'
    >>> a_list_of_filenames = c.listdir()
    >>> isinstance(a_list_of_filenames, list)
    True
    >>> c.echo('hello world')
    hello world

    If you don't specify any commands, it will gather all executable names it can find in
    your local system (according to your ``PATH`` environment variable),
    map those to valid python identifiers if needed, and use that.

    Important: Note that finding executable in the ``PATH`` doesn't mean that it will
    work, or is safe -- so use with care!

    >>> c = Commands()
    >>> assert len(c) > 0
    >>> 'ls' in c
    True

    You can access the 'ls' command as a key or an attribute

    >>> assert c['ls'] == c.ls

    You can print the ``.help()`` (docs) of any command, or just get the help string:

    >>> man_page = c.ls.help_str()

    Let's see if these docs have a few things we expect it to have for ``ls``:

    >>> assert 'BSD General Commands Manual' in man_page  # doctest: +SKIP
    >>> assert 'list directory contents' in man_page.lower()  # uutils: 'List directory...'

    Let's see what the output of ``ls`` gives us:

    >>> output = c.ls('-la').decode()  # execute "ls -la"
    >>> assert 'total' in output  # "ls -l" output usually starts with "total"
    >>> assert '..' in output  # the "-a" flag includes '..' as a file

    Note that we needed to decode the output here.
    That's because by default the output of a command will be captured in bytes.
    If you want to apply a decoder to (attempt to) convert all outputs into strings,
    you can specify a ``factory`` that will do this for you automatically.

    The default ``factory`` is ``Command``, which  has a ``run``
    argument that defines how an instruction should be run.
    The default of ``run`` is ``run_command``, which conveniently has an ``egress``
    argument where you can specify a function to call on the output.

    So one solution to define a ``Commands`` instance that will (attempt to) output
    strings systematically is to do this:

    >>> from functools import partial
    >>> from ps.util import run
    >>> run_and_cast_to_str = partial(run, egress=bytes.decode)
    >>> factory = partial(Command, run=run_and_cast_to_str)
    >>> cc = Commands(factory=factory)

    So now we have:

    >>> output = cc.ls('-la')
    >>> isinstance(output, str)  # it's already decoded for us!
    True

    """

    def __init__(
        self,
        commands: IdentifiedCommands = local_identifier_command_dict,
        factory: Callable[[str], Callable] = Command,
    ):
        self._commands = _ensure_identifier_keyed_dict(commands)
        for name, command in self._commands.items():
            if callable(command):
                # if command value is already a callable we just take it as is:
                runner = command
            else:
                runner = factory(command)
            setattr(self, name, runner)
        self._factory = factory

    def __getitem__(self, command):
        try:
            return getattr(self, command)
        except AttributeError:
            raise KeyError(f"This command was not found: '{command}'")

    def __iter__(self):
        yield from self._commands

    def __len__(self):
        return len(self._commands)

    def __contains__(self, command):
        return command in self._commands
