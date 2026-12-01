"""Reading a project's files, at HEAD or at any point in its git history.

Historical snapshots are materialized with `git archive` into a temp directory.
The working tree is never checked out, modified, or otherwise touched.
"""
from __future__ import annotations

import fnmatch
import subprocess
import tarfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


@dataclass
class Snapshot:
    rev: str
    when: datetime

    @property
    def label(self) -> str:
        return f"{self.when:%Y-%m-%d} {self.rev[:9]}"


def git(root: Path, *args: str) -> str:
    done = subprocess.run(("git", "-C", str(root)) + args,
                          capture_output=True, text=True, check=True)
    return done.stdout


def is_excluded(rel: str, exclude_dirs: tuple[str, ...], exclude_globs: tuple[str, ...]) -> bool:
    if any(part in exclude_dirs for part in rel.split("/")[:-1]):
        return True
    return any(fnmatch.fnmatch(rel, pattern) for pattern in exclude_globs)


def list_files(root: Path, extensions: tuple[str, ...], exclude_dirs: tuple[str, ...],
               exclude_globs: tuple[str, ...], include_tests: bool = True) -> list[str]:
    """Tracked source files, filtered to first-party code."""
    try:
        listing = git(root, "ls-files").splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        listing = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]

    keep = []
    for rel in listing:
        parts = rel.split("/")
        is_test = any(p in ("tests", "test") or p.startswith("test_") for p in parts)
        if not rel.endswith(extensions) or is_excluded(rel, exclude_dirs, exclude_globs):
            continue
        if is_test and not include_tests:
            continue
        keep.append(rel)
    return sorted(keep)


def list_snapshots(root: Path, since: str | None = None, every_days: int = 30,
                   limit: int | None = None) -> list[Snapshot]:
    """One commit per interval: the last commit on or before each boundary.

    Sampling the newest commit in each window (rather than the first) means each
    frame shows the state the project actually reached by that date.
    """
    args = ["log", "--first-parent", "--format=%H %cI", "--reverse"]
    if since:
        args.append(f"--since={since}")
    rows = [line.split(" ", 1) for line in git(root, *args).splitlines() if " " in line]
    commits = [(rev, datetime.fromisoformat(stamp)) for rev, stamp in rows]
    if not commits:
        return []

    picked: list[Snapshot] = []
    boundary = commits[0][1]
    step = timedelta(days=every_days)
    current: Snapshot | None = None
    for rev, when in commits:
        if when > boundary + step and current:
            picked.append(current)
            # Skip empty windows so a quiet month does not emit duplicate frames.
            while when > boundary + step:
                boundary += step
        current = Snapshot(rev=rev, when=when)
    if current:
        picked.append(current)
    return picked[-limit:] if limit else picked


def materialize(root: Path, rev: str, dest: Path) -> Path:
    """Extract one revision into dest. Read-only with respect to the repo."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "_snapshot.tar"
    with archive.open("wb") as handle:
        subprocess.run(("git", "-C", str(root), "archive", rev),
                       stdout=handle, check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    archive.unlink()
    return dest
