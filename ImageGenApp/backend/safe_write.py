"""
safe_write.py: write a small file so that a crash or a power cut leaves the old one or the new one, never half of it.

Settings, favourites, API keys and the Studio Loop's state go through here: they used to be written in place, and a PC that resets during the
write left an empty file (a lost list of favourites reads as "no favourites").
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path


def write_text(path, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())          # on the disk before the old file goes
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:        # Windows: another program is reading the old file right now
                if attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)
