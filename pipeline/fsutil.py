"""Atomic cache writes: parallel workers read a cache file while another thread writes it."""
import os
import threading
import time
from pathlib import Path


def atomic_write(path: Path, text: str, encoding: str = "utf-8") -> None:
    tmp = Path(f"{path}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding=encoding)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows refuses to replace a file another thread has open. Cache files hold the
            # same content whichever worker wrote first, so an existing file is good enough.
            if attempt == 4 and Path(path).exists():
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.05 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"could not write {path}")
