"""Durable files for her saved state (E1, planning session 2026-10-19; shapes nothing in her).

A rename is atomic against a crashed PROCESS, not against an OS crash or power loss: the rename
can survive while the new file's data never reached the disk, leaving her one save unreadable.
So a save is written to a temporary file, flushed and fsynced, and only then put in place — and
the save it replaces is kept, durably, as a backup. Reading falls back to that backup when the
main save cannot be read, and says so loudly: a silent fallback would hide that her last
moments were lost, which is the very thing the backup exists to make visible.

A non-finite number is refused in both directions: JSON can carry NaN and Infinity, and a save
holding one is not a save of her, it is a record of a fault.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path

LOG = logging.getLogger("nyrel.persistence")


def backup_path(path: Path) -> Path:
    return path.with_name(path.name + ".bak")


def _fsync_file(path: Path) -> None:
    with open(path, "rb+") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Make the rename itself durable where the OS allows a directory to be synced (POSIX).
    Windows offers no directory handle to sync; there NTFS's own journal covers the rename."""
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_durably(path: Path, text: str, *, keep_backup: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    if keep_backup and path.exists():
        backup = backup_path(path)
        staging = backup.with_name(backup.name + ".tmp")
        shutil.copyfile(path, staging)
        _fsync_file(staging)
        os.replace(staging, backup)
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _refuse_non_finite(token: str):
    raise ValueError(f"the save holds a non-finite number ({token}); a save of her has none")


def loads_finite(text: str):
    """`json.loads`, refusing NaN and Infinity rather than reading them in."""
    return json.loads(text, parse_constant=_refuse_non_finite)


def dumps_finite(payload) -> str:
    """`json.dumps`, refusing a non-finite number rather than writing it."""
    try:
        return json.dumps(payload, allow_nan=False)
    except ValueError as error:
        raise ValueError(f"a non-finite value is in her state; refused rather than saved ({error})") from None


def report(message: str, *, level: int = logging.WARNING) -> None:
    """Loud: logged AND printed, so it is seen whether or not anyone configured logging."""
    LOG.log(level, message)
    print(f"[nyrel] {message}", file=sys.stderr, flush=True)


def read_save(path: Path) -> tuple[dict, str | None]:
    """Her save, as a dict, and None — or the backup's, and the reason the main one was not used.

    The main save is used if it can be read and parsed. If it is missing, cut short, not JSON or
    holds a non-finite number, the backup is used instead and the reason returned (the caller
    reports it). With neither readable: a missing main save and no backup is FileNotFoundError
    (whoever builds her decides what that means); anything else is refused as unreadable.
    """
    path = Path(path)
    try:
        return loads_finite(path.read_text(encoding="utf-8")), None
    except FileNotFoundError as missing:
        reason, original = "the main save is missing", missing
    except (OSError, UnicodeDecodeError, ValueError) as error:   # JSONDecodeError is a ValueError
        reason, original = f"the main save is unreadable ({type(error).__name__}: {error})", error
    backup = backup_path(path)
    if not backup.exists():
        if isinstance(original, FileNotFoundError):
            raise original
        raise ValueError(f"her save {path} is unreadable and there is no backup; refused "
                         f"rather than started afresh: {reason}") from original
    try:
        return loads_finite(backup.read_text(encoding="utf-8")), f"{reason}; restored from the backup {backup}"
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"her save {path} is unreadable ({reason}) and so is its backup "
                         f"({type(error).__name__}: {error}); refused") from error
