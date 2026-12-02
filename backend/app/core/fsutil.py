"""Small filesystem helpers (Windows-safe atomic replace)."""
from __future__ import annotations

import os
import time


def replace_with_retry(src: str, dst: str, attempts: int = 5) -> None:
    """`os.replace` that retries briefly on PermissionError (Windows: file briefly locked by
    an antivirus scanner or search indexer)."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1 * (attempt + 1))
