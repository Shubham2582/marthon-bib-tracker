"""Writes bib-organised output folders.

    <out>/bibs/<BIB>/<photo>            one entry per photo a bib appears in
    <out>/bibs/_unidentified/<photo>    photos where no bib could be read
    <out>/crops/<BIB>/<photo>_<n>.jpg   (optional) runner/bib crops
    <out>/photos.csv, bibs.csv          index files

All writes are idempotent so an interrupted job can be resumed safely.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import re
import shutil
import threading
from collections.abc import Iterable
from pathlib import Path

log = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str, max_len: int = 120) -> str:
    base = _SAFE.sub("_", name).strip("._") or "file"
    return base[:max_len]


_BIB_OK = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,31}$")


def safe_bib(bib: str) -> str:
    """Bib -> folder name. Only [A-Z0-9-] starting alphanumeric: never '.', '..'
    or anything that could escape the output folder."""
    s = (bib or "").upper()
    if not _BIB_OK.fullmatch(s):
        raise ValueError(f"unsafe bib folder name: {bib!r}")
    return s


def unique_name(rel: str) -> str:
    """Flat, collision-free file name for a path relative to the input root."""
    p = Path(rel)
    if len(p.parts) <= 1:
        return safe_name(p.name)
    h = hashlib.sha1(str(p.parent).encode()).hexdigest()[:6]
    return f"{safe_name(p.stem)}_{h}{p.suffix.lower()}"


def place_file(src: Path, dst: Path, mode: str) -> None:
    """Hardlink/symlink/copy ``src`` to ``dst`` (idempotent, atomic copy)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if dst.stat().st_size == src.stat().st_size:
                return
        except OSError:
            pass
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # cross-device or unsupported FS -> copy
    elif mode == "symlink":
        try:
            dst.symlink_to(src.resolve())
            return
        except OSError:
            pass
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def write_bytes_atomic(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, dst)


class BibFolderWriter:
    def __init__(self, out_dir: Path, mode: str = "hardlink", unknown_folder: str = "_unidentified") -> None:
        self.out = Path(out_dir)
        self.bibs_dir = self.out / "bibs"
        self.crops_dir = self.out / "crops"
        self.mode = mode
        self.unknown = unknown_folder
        self._lock = threading.Lock()
        self.bibs_dir.mkdir(parents=True, exist_ok=True)

    def add_photo(self, src: Path, rel: str, bibs: Iterable[str]) -> list[str]:
        name = unique_name(rel)
        bibs = list(dict.fromkeys(bibs))
        placed = []
        for b in bibs:
            try:
                folder = safe_bib(b)
            except ValueError:
                log.warning("skipping unsafe bib %r", b)
                continue
            place_file(src, self.bibs_dir / folder / name, self.mode)
            placed.append(folder)
        if not placed:
            place_file(src, self.bibs_dir / self.unknown / name, self.mode)
        return placed

    def add_crop(self, bib: str | None, rel: str, index: int, jpeg: bytes) -> Path:
        folder = safe_bib(bib) if bib else self.unknown
        stem = Path(unique_name(rel)).stem
        dst = self.crops_dir / folder / f"{stem}_{index}.jpg"
        write_bytes_atomic(dst, jpeg)
        return dst

    def add_snapshot(self, bib: str | None, name: str, jpeg: bytes) -> Path:
        folder = safe_bib(bib) if bib else self.unknown
        dst = self.bibs_dir / folder / safe_name(name)
        write_bytes_atomic(dst, jpeg)
        return dst


def write_csv(path: Path, header: list[str], rows: Iterable[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)
