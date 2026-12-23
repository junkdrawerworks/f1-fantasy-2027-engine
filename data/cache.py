"""A small parquet cache: one file per key, optional expiry."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

DEFAULT_ROOT = Path(os.environ.get("F1E_CACHE_DIR", Path(__file__).parent / "cache"))


class ParquetCache:
    def __init__(self, root: Path | str = DEFAULT_ROOT):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.=/-]+", "_", key).replace("..", "_").strip("/")
        return self.root / f"{safe}.parquet"

    def get(
        self,
        key: str,
        fetch: Callable[[], pd.DataFrame],
        *,
        max_age_s: float | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """The cached frame, or ``fetch()`` stored and returned. Empty frames are not stored,
        so a session that has not been published yet is asked for again next time."""
        path = self.path(key)
        if path.exists() and not refresh:
            fresh = max_age_s is None or time.time() - path.stat().st_mtime < max_age_s
            if fresh:
                return pd.read_parquet(path)
        frame = fetch().reset_index(drop=True)
        if len(frame):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(path)
        return frame
