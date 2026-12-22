import os
import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def source_context(source_dir):
    source_dir = Path(source_dir).resolve()
    previous_cwd = Path.cwd()
    previous_path = sys.path.copy()
    sys.path.insert(0, str(source_dir))
    os.chdir(source_dir)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_path
