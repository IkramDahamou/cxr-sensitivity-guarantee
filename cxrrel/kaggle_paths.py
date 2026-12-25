"""Locate attached Kaggle inputs WITHOUT a recursive search.

A recursive search (``Path('/kaggle/input').rglob(...)``) walks every image
folder of every attached dataset; on Kaggle each such walk took about 3 hours
(run of 2026-12-23).  Here only the first levels of ``/kaggle/input`` are
listed (competitions/<slug>, datasets/<owner>/<slug>, or the older
/kaggle/input/<slug>), and any folder with many entries (an image folder) is
never listed.  Expected files are then checked at a fixed relative path.
"""
from __future__ import annotations

import os
from pathlib import Path

INPUT = Path("/kaggle/input")


def candidate_dirs(root: str | Path = INPUT, max_depth: int = 4,
                   max_entries: int = 500) -> list[Path]:
    """Folders at depth 1..max_depth under root. A folder with more than
    `max_entries` entries is kept as a candidate but never listed."""
    out: list[Path] = []
    frontier = [Path(root)]
    for _ in range(max_depth):
        nxt: list[Path] = []
        for d in frontier:
            ents = []
            try:
                with os.scandir(d) as it:
                    for i, e in enumerate(it):
                        if i >= max_entries:
                            ents = None
                            break
                        ents.append(e)
            except OSError:
                continue
            if ents is None:
                continue
            for e in ents:
                try:
                    if e.is_dir():
                        nxt.append(Path(e.path))
                except OSError:
                    pass
        out += nxt
        frontier = nxt
    return out


def find_all(rel: str, root: str | Path = INPUT, max_depth: int = 4) -> list[Path]:
    """Every existing `<dir>/<rel>` with <dir> = root or a candidate folder."""
    dirs = [Path(root)] + candidate_dirs(root, max_depth)
    return sorted({d / rel for d in dirs if (d / rel).exists()})


def find_one(rel: str, what: str, root: str | Path = INPUT) -> Path:
    hits = find_all(rel, root)
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one {rel} ({what}) under {root}, "
                         f"found {len(hits)}: {[str(h) for h in hits]}")
    return hits[0]


def find_glob(pattern: str, root: str | Path = INPUT, max_depth: int = 4,
              max_entries: int = 500) -> list[Path]:
    """Files matching `pattern` (one name, wildcards allowed) directly inside
    root or a candidate folder; folders with many entries are not listed."""
    import fnmatch
    hits = []
    for d in [Path(root)] + candidate_dirs(root, max_depth, max_entries):
        try:
            with os.scandir(d) as it:
                for i, e in enumerate(it):
                    if i >= max_entries:
                        break
                    if fnmatch.fnmatch(e.name, pattern) and e.is_file():
                        hits.append(Path(e.path))
        except OSError:
            pass
    return sorted(set(hits))
