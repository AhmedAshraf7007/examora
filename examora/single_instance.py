"""
single_instance.py
==================
An operating-system file lock that lets only ONE Examora camera program run on
this computer at a time (Program 1 or Program 2, never both, never twice).
The lock belongs to the process: if the program crashes, Windows releases it,
so there is no stale lock to clean up.
"""

import os
from pathlib import Path
from typing import Optional


class SingleInstance:
    def __init__(self, name: str, directory: Path):
        self.path = Path(directory) / f".{name}.lock"
        self._file = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._file = handle
        return True

    def release(self) -> None:
        handle: Optional[object] = self._file
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()
        self._file = None
