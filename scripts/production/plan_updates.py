from contextlib import contextmanager
import fcntl


@contextmanager
def locked_plan(path):
    lock_path = path.with_suffix('.json.lock')
    with lock_path.open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
