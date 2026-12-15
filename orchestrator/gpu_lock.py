from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class GPULockTimeoutError(TimeoutError):
    pass


class GPULock:
    """Lock exclusivo interproceso para serializar todo uso local de GPU.

    En Windows usa ``msvcrt.locking`` y en POSIX ``fcntl``. El pipeline lo
    mantiene durante las fases de imagen y TTS para impedir que dos procesos
    generen imágenes y audios simultáneamente en la misma GPU.
    """

    def __init__(self, lock_file: str | Path, timeout_sec: float = 0, poll_sec: float = 0.5):
        self.lock_file = Path(lock_file)
        self.timeout_sec = timeout_sec
        self.poll_sec = poll_sec
        self._fh = None

    def acquire(self) -> None:
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_file, "a+b")
        self._fh.seek(0, os.SEEK_END)
        if self._fh.tell() == 0:
            self._fh.write(b"\0")
            self._fh.flush()
        self._fh.seek(0)

        started = time.monotonic()
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError as exc:
                if self.timeout_sec and time.monotonic() - started >= self.timeout_sec:
                    self._fh.close()
                    self._fh = None
                    raise GPULockTimeoutError(f"No se pudo adquirir el lock de GPU en {self.lock_file}") from exc
                time.sleep(self.poll_sec)

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "GPULock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@contextmanager
def exclusive_gpu_lock(lock_file: str | Path, timeout_sec: float = 0) -> Iterator[None]:
    lock = GPULock(lock_file, timeout_sec=timeout_sec)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
