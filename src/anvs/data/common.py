"""Shared constants, paths, cohort names, cache I/O and grid geometry for the anvs data layer.

Voxel/array conventions used everywhere in ``anvs.data``:

* A cached volume is a numpy array ``arr[z, y, x]`` (``[Z, H, W]``); torch tensors add a channel dim ``[1, Z, H, W]``.
* ``affine`` (4x4, float64) maps the homogeneous voxel index ``(x, y, z, 1)`` -- i.e. ``(W index, H index, Z index)``,
  the same ordering as ``torch.nn.functional.grid_sample``'s last grid dim -- to RAS world coordinates in mm.
* ``spacing`` = ``(sx, sy, sz)`` mm = column norms of ``affine[:3, :3]``.
* ``z_mm[k]`` = position (mm) of slice ``k`` along the unit slice normal ``n`` (``n`` = normalised cross product of the
  two in-plane axis directions, oriented so that it points along increasing ``k``).
* ``aux_to_ref`` (4x4) maps an aux voxel ``(x, y, z, 1)`` to a ref voxel ``(x, y, z, 1)``.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("ANVS_ROOT", Path(__file__).resolve().parents[3]))
CACHE_ROOT = Path(os.environ.get("ANVS_CACHE", PROJECT_ROOT / "data" / "cache"))
SPLITS_ROOT = Path(os.environ.get("ANVS_SPLITS", PROJECT_ROOT / "data" / "splits"))
PROC_ROOT = Path(os.environ.get("ANVS_PROC", Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work")) / "proc"))
EVENTS = PROJECT_ROOT / "state" / "events.jsonl"

# --------------------------------------------------------------------------------------------------------------------
# Cohorts and sequences
# --------------------------------------------------------------------------------------------------------------------
#: short cohort id (used in cache dirs, split files and sample['cohort']) -> directory name under PROC_ROOT
PUBLIC_COHORTS: Dict[str, str] = {
    "vsseg": "Vestibular-Schwannoma-SEG",
    "mcrc": "Vestibular-Schwannoma-MC-RC",
    "mcrc2": "MC-RC2",
    "ucsd": "UCSD-VS-Longitudinal",
}
_ALIASES = {v.lower(): k for k, v in PUBLIC_COHORTS.items()}
_ALIASES.update({k: k for k in PUBLIC_COHORTS})
_ALIASES.update({"vs-seg": "vsseg", "mc-rc": "mcrc", "mc-rc2": "mcrc2",
                 "ucsd-vs-longitudinal": "ucsd"})


def cohort_id(name: str) -> str:
    """Normalise a cohort name (directory name, alias or short id) to its short id."""
    key = name.strip().lower()
    if key not in _ALIASES:
        raise KeyError(f"unknown cohort '{name}'. Known: {', '.join(PUBLIC_COHORTS)} (or their dir names)")
    return _ALIASES[key]


#: sequence families used by ``VSDataset(sequences=...)``; first available member wins (priority order)
SEQ_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "T1": ("T1w_IR", "T1c", "T1c_IAC", "T1"),
    "T2": ("T2", "hrT2", "T2_IAC"),
}

INPLANE_MM = 0.7          # working in-plane resolution
CROP_MARGIN_MM = 10.0     # head bounding-box margin
THIN_Z_MM = 1.5           # slice spacing at or below which a volume counts as "thin"


# --------------------------------------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_event(typ: str, level: str, msg_zh: str, msg_en: str, actor: str = "data") -> None:
    """Append one event line to ``state/events.jsonl`` (``msg_zh`` is kept as a second message slot)."""
    rec = {"ts": utc_now(), "type": typ, "level": level, "actor": actor, "msg_zh": msg_zh, "msg_en": msg_en}
    try:
        EVENTS.parent.mkdir(parents=True, exist_ok=True)
        with open(EVENTS, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


def write_json_atomic(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def single_thread_env() -> None:
    """Force single-threaded BLAS/OpenMP/ITK in this process and in processes it spawns (keeps the process count low)."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"


def worker_init_single_thread(*_: Any) -> None:
    """Pool / DataLoader worker initialiser: single-threaded numpy, torch and SimpleITK."""
    import sys

    single_thread_env()
    if "torch" in sys.modules:  # do not pull torch into pure-numpy pool workers
        sys.modules["torch"].set_num_threads(1)
    if "SimpleITK" in sys.modules:
        sys.modules["SimpleITK"].ProcessObject.SetGlobalDefaultNumberOfThreads(1)


# --------------------------------------------------------------------------------------------------------------------
# Cache paths and npz I/O
# --------------------------------------------------------------------------------------------------------------------
def case_dir(cohort: str, case_id: str) -> Path:
    return CACHE_ROOT / cohort_id(cohort) / case_id


def seq_path(cohort: str, case_id: str, seq_file: str) -> Path:
    return case_dir(cohort, case_id) / f"{seq_file}.npz"


def save_npz_atomic(path: Path, arrays: Mapping[str, Any]) -> None:
    """Uncompressed npz (so members can be memory-mapped), written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _member_offset(fh, info: zipfile.ZipInfo) -> int:
    fh.seek(info.header_offset)
    hdr = fh.read(30)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError("bad local zip header")
    n_name, n_extra = struct.unpack("<HH", hdr[26:30])
    return info.header_offset + 30 + n_name + n_extra


def load_npz(path: Path | str, mmap: bool = False, keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load a cache ``.npz`` as a dict of numpy arrays.

    ``mmap=True`` memory-maps the large uncompressed members (image/mask/head) read-only instead of reading them; the
    small metadata members are always read. 0-d string arrays are returned as python ``str``.
    """
    path = Path(path)
    out: Dict[str, Any] = {}
    want = None if keys is None else set(keys)
    with zipfile.ZipFile(path) as zf, open(path, "rb") as fh:
        for info in zf.infolist():
            name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            if want is not None and name not in want:
                continue
            if mmap and info.compress_type == zipfile.ZIP_STORED and info.file_size > (1 << 16):
                off = _member_offset(fh, info)
                fh.seek(off)
                version = np.lib.format.read_magic(fh)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
                else:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
                arr = np.memmap(path, dtype=dtype, mode="r", shape=shape, order="F" if fortran else "C",
                                offset=fh.tell())
            else:
                with zf.open(info) as m:
                    arr = np.lib.format.read_array(m, allow_pickle=False)
            if arr.dtype.kind == "U" and arr.ndim == 0:
                arr = str(arr)
            out[name] = arr
    return out


def read_qc(npz: Mapping[str, Any]) -> Dict[str, Any]:
    q = npz.get("qc")
    return json.loads(q) if isinstance(q, str) else {}


# --------------------------------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------------------------------
def spacing_from_affine(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(affine, dtype=np.float64)[:3, :3] ** 2).sum(axis=0))


def slice_normal(affine: np.ndarray) -> np.ndarray:
    a = np.asarray(affine, dtype=np.float64)
    n = np.cross(a[:3, 0], a[:3, 1])
    n /= np.linalg.norm(n)
    if float(n @ a[:3, 2]) < 0:
        n = -n
    return n


def z_positions(affine: np.ndarray, n_slices: int) -> np.ndarray:
    """Physical slice positions (mm) along the slice normal for slices k = 0..n_slices-1 (see module docstring)."""
    a = np.asarray(affine, dtype=np.float64)
    n = slice_normal(a)
    k = np.arange(n_slices, dtype=np.float64)
    return float(a[:3, 3] @ n) + k * float(a[:3, 2] @ n)


def voxel_shift(dx: float, dy: float, dz: float) -> np.ndarray:
    """4x4 translation in voxel space: maps new voxel v to old voxel v + (dx, dy, dz) (crop helper)."""
    t = np.eye(4)
    t[:3, 3] = (dx, dy, dz)
    return t


def affine_only_aux_to_ref(aux_affine: np.ndarray, ref_affine: np.ndarray) -> np.ndarray:
    """voxel(aux) -> voxel(ref) from the stored world affines alone (no registration)."""
    return np.linalg.inv(np.asarray(ref_affine, np.float64)) @ np.asarray(aux_affine, np.float64)


def laterality_to_side(lat: Any) -> int:
    """'L' -> 1, 'R' -> 2, anything else -> 0 (unknown); matches anvs.contracts SIDE_*."""
    s = str(lat).strip().upper() if lat is not None else ""
    return {"L": 1, "LEFT": 1, "R": 2, "RIGHT": 2}.get(s, 0)


def list_cached_cases(cohort: str) -> List[str]:
    root = CACHE_ROOT / cohort_id(cohort)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.npz")))
