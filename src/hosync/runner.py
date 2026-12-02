"""Resumable CSV bookkeeping shared by the long sweeps."""

from __future__ import annotations

import csv
import os
from pathlib import Path


def load_keys(path: Path, fields: tuple[str, ...], types: tuple[type, ...]) -> set[tuple]:
    """Task keys already present in a CSV, typed by ``types``."""
    if not path.exists():
        return set()
    with path.open() as f:
        return {
            tuple(t(r[k]) for k, t in zip(fields, types, strict=True)) for r in csv.DictReader(f)
        }


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows under a fixed header, refusing rows with columns the header lacks; fsync."""
    if not rows:
        return
    if path.exists():
        with path.open() as f:
            header = next(csv.reader(f))
        missing = sorted({k for r in rows for k in r} - set(header))
        if missing:
            raise SystemExit(
                f"{path} was written by an older version and lacks columns {missing[:6]}; "
                "use a fresh --out directory"
            )
    else:
        header = list(rows[0].keys())
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="raise", restval="")
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
