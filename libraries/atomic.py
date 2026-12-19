"""Small POSIX filesystem primitives for writers and job transfers."""

import ctypes
import fcntl
import json
import os
import secrets
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

_LOCKS = threading.local()


def load_json(path):
    try:
        value = json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(f"missing or invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("x") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def operation_lock(root, *, exclusive=True):
    """Serialise writers, including collection of remote results."""
    root = Path(root).resolve()
    held = getattr(_LOCKS, "held", None)
    if held is None:
        held = _LOCKS.held = set()
    if root in held:
        yield
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".write.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        held.add(root)
        try:
            yield
        finally:
            held.remove(root)


def _publish(candidate, target):
    """Exchange populated directories atomically on macOS and Linux."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        candidate.rename(target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(candidate), os.fsencode(target)
    if sys.platform == "darwin":
        status = libc.renamex_np(a, b, 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, a, -100, b, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError("atomic directory exchange unavailable")
    if status:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


@contextmanager
def replacement(target):
    """Build beside target, then swap only on normal exit. Never truncate target."""
    with operation_lock(target.parent):
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise ValueError(f"Unsafe target {target}")
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp) / "new"
            path.mkdir()
            yield path
            if not any(path.iterdir()):
                raise ValueError(f"Empty replacement for {target}")
            _publish(path, target)
