"""Open log and guard for every script of the LUMIERE build (the LUMIERE analysis script does not use it).

``install(tag)`` adds a ``sys.addaudithook`` hook that
  * logs every file opened under the LUMIERE data directories (unpacked tree and download directory) to
    ``logs/opened_files.txt`` (one line: date, tag, mode, path);
  * REFUSES, before the operating system opens it, any path that is an automated segmentation, a measured-volume
    file, a brain mask or one of the three tables (completeness, rating, demographics), or the archive itself
    (the archive is opened only by unpack_images.py, for image members only).
Images may be opened (header-level engineering, cache building, inference on the cache).

Exemption: the files that the build itself writes under its cache directory are not LUMIERE source files, so no path
under ``<ROOTS[0]>/cache_kfam/`` is 'forbidden' (the K-family cache index ``index.csv`` of ``build_cache.finalize``
lies there). The exemption is the directory ``cache_kfam`` directly under the unpacked-tree root ROOTS[0] only, and
only while that directory is a real directory (its realpath is ``realpath(ROOTS[0])/cache_kfam``; if it is a symlink
there is no exemption). Every opened path is resolved with realpath before the test, so '..' and symlinks that lead
out of cache_kfam do not widen it. Every other path under both roots is tested against the same pattern. Exempted
opens are logged like every other open.

The hook cannot be removed once installed (Python audit hooks are permanent for the process).
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "logs", "opened_files.txt")
# resolved once, because every opened path is compared after realpath (e.g. /tmp -> /private/tmp on macOS)
WORK = os.path.realpath(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))
ROOTS = (os.path.join(WORK, "public_data/lumiere"),
         os.path.join(WORK, "public_data/lumiere_download"))
FORBIDDEN = re.compile(r"(seg_mask|segmentation[^/]*\.nii|measured_volumes|brain_mask|datacompleteness|ExpertRating|"
                       r"Demographics|\.csv$|\.zip$|\.tfm$|\.mat$)", re.IGNORECASE)
CACHE_DIRNAME = "cache_kfam"   # the build's own cache directory, directly under ROOTS[0]
_STATE = {"tag": None, "n": 0, "refused": 0}


class LumiereAccessError(PermissionError):
    pass


def _norm(p) -> str:
    try:
        return os.path.realpath(os.fspath(p))
    except TypeError:
        return ""


def under_roots(path: str) -> bool:
    return any(path == r or path.startswith(r + "/") for r in ROOTS)


def cache_dir() -> str:
    """The exempt directory: realpath(ROOTS[0])/cache_kfam if that is a real directory (not a symlink, nothing on
    the way resolving elsewhere); '' otherwise (no exemption)."""
    root = os.path.realpath(ROOTS[0])
    d = os.path.join(root, CACHE_DIRNAME)
    return d if os.path.realpath(d) == d else ""


def in_cache_dir(path: str) -> bool:
    """``path`` (already resolved with realpath) lies strictly inside the build's own cache directory."""
    d = cache_dir()
    return bool(d) and path.startswith(d + "/")


def forbidden(path: str) -> bool:
    """A path under the LUMIERE roots that this build may never open (the directory part of a tool folder is fine).
    Paths inside the build's own cache directory (``cache_dir()``) are not forbidden."""
    return under_roots(path) and not in_cache_dir(path) and bool(FORBIDDEN.search(os.path.basename(path)))


def _write(line: str) -> None:
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)  # LOG is not under the roots
    try:
        os.write(fd, (line + "\n").encode())
    finally:
        os.close(fd)


def _hook(event, args):
    if event != "open" or not args:
        return
    p = args[0]
    if isinstance(p, int) or p is None:
        return
    path = _norm(p)
    if not path or not under_roots(path):
        return
    mode = args[1] if len(args) > 1 else None
    if forbidden(path):
        _STATE["refused"] += 1
        _write(f"{_dt.datetime.now().isoformat(timespec='seconds')}\t{_STATE['tag']}\tREFUSED\t{path}")
        raise LumiereAccessError(f"LUMIERE guard: {path} may not be opened by the build")
    _STATE["n"] += 1
    if os.path.isdir(path):
        return  # directory listings (names only) are not logged as file opens
    _write(f"{_dt.datetime.now().isoformat(timespec='seconds')}\t{_STATE['tag']}\t{mode}\t{path}")


def install(tag: str) -> None:
    if _STATE["tag"] is not None:
        _STATE["tag"] = tag
        return
    _STATE["tag"] = tag
    sys.addaudithook(_hook)


def counts() -> dict:
    return dict(_STATE)
