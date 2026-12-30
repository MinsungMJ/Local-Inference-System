"""Shared checks on the files that LIS Verify reads and creates.

This module decides whether a file can be trusted. The callers decide which
checks apply to their input and which of their own errors to report.
"""

from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
import os
from pathlib import Path
import stat
from typing import Iterator, Mapping


class Rejection(str, Enum):
    MISSING = "missing"
    UNREADABLE = "unreadable"
    SYMLINK = "symlink"
    NOT_REGULAR = "not_regular"
    NOT_PRIVATE = "not_private"
    WRONG_OWNER = "wrong_owner"
    CHANGED = "changed"
    TOO_LARGE = "too_large"


class FileRejected(Exception):
    """A file failed one check. Callers translate this to their own error."""

    def __init__(self, reason: Rejection) -> None:
        super().__init__(reason.value)
        self.reason = reason

    def explain(self, messages: Mapping[Rejection, str], default: str) -> str:
        return messages.get(self.reason, default)


def owned_by_current_user(info: os.stat_result) -> bool:
    return not hasattr(os, "getuid") or info.st_uid == os.getuid()


def require_no_symlink(path: Path) -> Path:
    """Return the absolute path if it exists and no component is a symlink."""
    absolute = Path(path).absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            info = current.lstat()
        except OSError as exc:
            raise FileRejected(Rejection.MISSING) from exc
        if stat.S_ISLNK(info.st_mode):
            raise FileRejected(Rejection.SYMLINK)
    return absolute


@contextmanager
def open_regular_file(
    path: Path, *, any_owner: bool = False, private: bool = False
) -> Iterator[tuple[int, os.stat_result]]:
    """Open a regular file and yield its descriptor and state.

    ``private`` requires mode 0600. The last path component must not be a
    symlink; use ``require_no_symlink`` to check the whole path.
    """
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    # A FIFO in place of an artifact must not block open before the type check.
    flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError as exc:
        raise FileRejected(Rejection.MISSING) from exc
    except OSError as exc:
        raise FileRejected(Rejection.UNREADABLE) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise FileRejected(Rejection.NOT_REGULAR)
        if private and stat.S_IMODE(info.st_mode) != 0o600:
            raise FileRejected(Rejection.NOT_PRIVATE)
        if not any_owner and not owned_by_current_user(info):
            raise FileRejected(Rejection.WRONG_OWNER)
        yield fd, info
    finally:
        os.close(fd)


def require_unchanged(fd: int, before: os.stat_result) -> None:
    after = os.fstat(fd)
    for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns"):
        if getattr(before, field) != getattr(after, field):
            raise FileRejected(Rejection.CHANGED)


def read_regular_file(
    path: Path,
    maximum: int,
    *,
    any_owner: bool = False,
    private: bool = False,
    stable: bool = True,
) -> bytes:
    """Read at most ``maximum`` bytes; ``stable`` rejects a concurrent change."""
    with open_regular_file(path, any_owner=any_owner, private=private) as (fd, before):
        data = bytearray()
        while len(data) <= maximum:
            chunk = os.read(fd, min(65_536, maximum + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if stable:
            require_unchanged(fd, before)
        if len(data) > maximum:
            raise FileRejected(Rejection.TOO_LARGE)
        return bytes(data)


def create_private_file(path: Path, *, append: bool = False) -> int:
    """Create a new mode-0600 file. An existing path is an OSError."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    if append:
        flags |= os.O_APPEND
    fd = os.open(path, flags, 0o600)
    try:
        # The umask can only remove bits from the mode given to open.
        os.fchmod(fd, 0o600)
    except OSError:
        os.close(fd)
        raise
    return fd


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("file write made no progress")
        view = view[written:]
