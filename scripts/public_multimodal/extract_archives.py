"""Verify and safely extract a downloaded public-data archive (untrusted data) into a fresh directory.

    python -I scripts/public_multimodal/extract_archives.py ARCHIVE [--dest DIR] [--expect-sha256 HEX|FILE]
        [--expect-md5 HEX] [--log results/analysis/public_data/inventory/<name>_extract.json] [--only-prefix P]

* sha256 (and md5) of the archive are computed and compared with ``--expect-sha256`` (a hex digest or a
  ``sha256sum`` file); a mismatch aborts.
* Members are checked before anything is written: no absolute paths, no ``..``, no links / devices / FIFOs, total
  uncompressed size reported. tar members are extracted with ``tarfile``'s ``data`` filter; zip members are written
  one by one after the path check. AppleDouble (``._*``) members are skipped.
* ``--dest`` (default ``<archive dir>/extracted``) must not exist or be empty.
Nothing inside the archive is executed; run this from the project tree with ``python -I``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import time
import zipfile
from pathlib import Path, PurePosixPath


def digests(path: Path, chunk: int = 1 << 24) -> dict:
    h256, h5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h256.update(b)
            h5.update(b)
    return {"sha256": h256.hexdigest(), "md5": h5.hexdigest()}


def _safe_name(name: str) -> bool:
    p = PurePosixPath(name)
    return not (p.is_absolute() or ".." in p.parts or name.startswith("/") or "\\" in name or ":" in p.parts[0])


def _skip(name: str) -> bool:
    base = PurePosixPath(name).name
    return base.startswith("._") or "__MACOSX" in PurePosixPath(name).parts


def extract_tar(arc: Path, dest: Path, only_prefix: str | None) -> dict:
    n = skipped = 0
    total = 0
    with tarfile.open(arc, "r:*") as tf:
        members = []
        for m in tf:
            if not _safe_name(m.name):
                raise RuntimeError(f"unsafe member path: {m.name!r}")
            if m.issym() or m.islnk() or m.ischr() or m.isblk() or m.isfifo():
                raise RuntimeError(f"link/device member refused: {m.name!r}")
            if _skip(m.name) or (only_prefix and not m.name.startswith(only_prefix)):
                skipped += 1
                continue
            members.append(m)
            total += m.size if m.isfile() else 0
        for m in members:
            tf.extract(m, dest, filter="data")
            n += 1
    return {"members_extracted": n, "members_skipped": skipped, "bytes": total}


def extract_zip(arc: Path, dest: Path, only_prefix: str | None) -> dict:
    n = skipped = 0
    total = 0
    with zipfile.ZipFile(arc) as zf:
        infos = zf.infolist()
        for zi in infos:
            if not _safe_name(zi.filename):
                raise RuntimeError(f"unsafe member path: {zi.filename!r}")
            mode = (zi.external_attr >> 16) & 0xFFFF
            if mode and stat.S_ISLNK(mode):
                raise RuntimeError(f"symlink member refused: {zi.filename!r}")
        for zi in infos:
            if _skip(zi.filename) or (only_prefix and not zi.filename.startswith(only_prefix)):
                skipped += 1
                continue
            target = (dest / zi.filename).resolve()
            if not str(target).startswith(str(dest.resolve()) + os.sep) and target != dest.resolve():
                raise RuntimeError(f"member escapes destination: {zi.filename!r}")
            if zi.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(zi) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            os.chmod(target, 0o644)  # data only, never executable
            total += zi.file_size
            n += 1
    return {"members_extracted": n, "members_skipped": skipped, "bytes": total}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--dest")
    ap.add_argument("--expect-sha256")
    ap.add_argument("--expect-md5")
    ap.add_argument("--log")
    ap.add_argument("--only-prefix")
    ap.add_argument("--no-extract", action="store_true", help="only verify digests and members")
    a = ap.parse_args(argv)
    arc = Path(a.archive).resolve()
    dest = Path(a.dest).resolve() if a.dest else arc.parent / "extracted"
    t0 = time.time()
    rec = {"archive": str(arc), "size_bytes": arc.stat().st_size, "dest": str(dest), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec.update(digests(arc))
    exp = a.expect_sha256
    if exp and Path(exp).is_file():
        exp = Path(exp).read_text().split()[0]
    rec["expected_sha256"] = exp
    rec["sha256_ok"] = None if not exp else (exp.lower() == rec["sha256"])
    rec["expected_md5"] = a.expect_md5
    rec["md5_ok"] = None if not a.expect_md5 else (a.expect_md5.lower() == rec["md5"])
    print(json.dumps({k: rec[k] for k in ("sha256", "sha256_ok", "md5", "md5_ok")}), flush=True)
    if rec["sha256_ok"] is False or rec["md5_ok"] is False:
        print("digest mismatch: not extracting", file=sys.stderr)
        return 2
    if not a.no_extract:
        if dest.exists() and any(dest.iterdir()):
            print(f"destination {dest} exists and is not empty", file=sys.stderr)
            return 3
        dest.mkdir(parents=True, exist_ok=True)
        if zipfile.is_zipfile(arc):
            rec.update(kind="zip", **extract_zip(arc, dest, a.only_prefix))
        elif tarfile.is_tarfile(arc):
            rec.update(kind="tar", **extract_tar(arc, dest, a.only_prefix))
        else:
            print("unknown archive type", file=sys.stderr)
            return 4
    rec["seconds"] = round(time.time() - t0, 1)
    if a.log:
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        Path(a.log).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
