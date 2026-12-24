"""Small helpers for publishing artifacts from independent worker processes."""

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import tempfile
import time


@contextmanager
def atomic_open(path, mode='w'):
    """Write a unique temporary file beside the destination, then replace it."""
    path = Path(path)
    stream = tempfile.NamedTemporaryFile(mode=mode, encoding=None if 'b' in mode else 'utf-8',
                                         dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


@contextmanager
def file_lock(path):
    """Hold an exclusive process lock. Keep the lock file in place between uses."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt

            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
