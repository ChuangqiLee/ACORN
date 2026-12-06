"""LUMIERE cache builder in the K-family cache format.

Every study date is written as one K-family cache case by the UNCHANGED K-family function
``anvs.data.public_multimodal.cache.build_case`` (src/anvs/data/public_multimodal/cache.py), so reorientation
(``reorient_zyx``: exact closest-RAS reorientation, slice axis last), working spacing (``to_working_spacing``: per axis
max(native, 1 mm) with Gaussian anti-alias, non-reference grids only), crop (``bbox_zyx`` + ``CROP_MARGIN_VOX`` = 8
voxels on the reference grid; other grids: own non-zero box + 8 voxels intersected with the reference box + 20 mm,
``FOV_MARGIN_MM``) and intensity scaling (``zscore_nonzero``: z-score over non-zero voxels, background 0, float16) are
exactly those of the BraTS K-family cache. This file only prepares the inputs build_case expects:

  * the case record: families (sequence mapping: CT1 -> t1c, T1 -> t1n, T2 -> t2w, FLAIR -> t2f), file paths
    relative to the data root, group_id = the patient;
  * the dataset name 'brats2024_gli' (the systems' training dataset: families t1n t1c t2w t2f, regions WT TC ET);
    the cache root is a LUMIERE-only directory, so nothing is mixed with the BraTS cache;
  * NO LABEL IS READ: the automated segmentations are never opened here. build_case needs a label on the reference
    grid, so an ALL-ZERO placeholder NIfTI is written on that grid (header geometry of the reference image only);
    meta.json carries ``lumiere.label_placeholder = true`` and targets 0;
  * protocol 'coreg' (primary): the DeepBraTumIA atlas skull-stripped images
    (<date>/DeepBraTumIA-segmentation/atlas/skull_strip/{t1,ct1,t2,flair}_skull_strip.nii.gz), which share one grid
    with each other and with that tool's atlas segmentation (header_probe.json: one 182 x 218 x 182, 1 mm grid);
    every family is on the reference grid, identity maps, nothing resampled (the BraTS coreg path);
  * protocol 'as_stored' (sensitivity): the native images <date>/{T1,CT1,T2,FLAIR}.nii.gz with their header geometry.
    Families on another grid than the reference get build_case's off-grid path (sources on their own grid) with a
    registration file whose maps are the identity in world coordinates (``world_rigid`` None, ``selected``
    'affine_only'): the voxel map to the reference grid comes from the two headers alone, no registration. The common-grid systems resample them
    onto the reference grid at load time (KFamDataset kfam_resampled), the native-grid system reads them directly;
  * reference family: t1c; if t1c is absent at a date, the first available of t1n, t2f, t2w. build_case then
    runs with that reference (``cache.REF_FAMILY`` is set for that one call in this process and restored; the source
    file is not changed), and a placeholder t1c.npz (all zero, the reference grid) is added so the systems, whose
    reference family is t1c, get their canvas; meta.json marks ``lumiere.t1c_placeholder`` and the true families in
    ``lumiere.real_available``. The inference wrapper never evaluates a subset that contains the placeholder, and t1c
    is withheld in such samples (test_infer: a withheld t1c is not read);
  * protocol 'coreg_hdg' (optional, not used in the analysis; needs --allow-not-prespecified): the HD-GLIO-AUTO
    registered skull-stripped images <date>/HD-GLIO-AUTO-segmentation/registered/{T1,CT1,T2,FLAIR}_r2s_bet_reg.nii.gz.

Layout: <cache_root>/<protocol>/brats2024_gli/<case_id>/{t1n,t1c,t2w,t2f}.npz, label.npz (all zero), src_to_ref.json,
meta.json; <cache_root>/<protocol>/brats2024_gli/_registration/<case_id>.json (as_stored); placeholder label NIfTIs
under <data_root>/placeholder_labels/<protocol>/. case_id = LUMIERE_<patient>_<date>.

Every LUMIERE file opened is logged by lumiere_guard (segmentations, tables and masks are refused before opening).

  python build_cache.py --protocol coreg --plan-only               # header-level plan (no voxel read)
  python build_cache.py --protocol coreg --workers 16 [--shard i/n] # build (CPU job; see jobs/)
  python build_cache.py --protocol coreg --finalize                 # index.csv + manifest.json of the LUMIERE cache
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lumiere_guard  # noqa: E402

PROJ = HERE.parents[3]
if str(PROJ / "src") not in sys.path:
    sys.path.insert(0, str(PROJ / "src"))

import numpy as np  # noqa: E402

from anvs.data.common import save_npz_atomic  # noqa: E402
from anvs.data.public_multimodal import cache as KC  # noqa: E402
from anvs.data.public_multimodal.dataset import _nib  # noqa: E402

DATA_ROOT = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work")) / "public_data/lumiere"
CACHE_ROOT = DATA_ROOT / "cache_kfam"
DS = "brats2024_gli"
FAMILIES = ("t1n", "t1c", "t2w", "t2f")
REF_ORDER = ("t1c", "t1n", "t2f", "t2w")   # t1c, else the first available of t1n, t2f, t2w
FILES = {
    "as_stored": {"t1n": "T1.nii.gz", "t1c": "CT1.nii.gz", "t2w": "T2.nii.gz", "t2f": "FLAIR.nii.gz"},
    "coreg": {"t1n": "DeepBraTumIA-segmentation/atlas/skull_strip/t1_skull_strip.nii.gz",
              "t1c": "DeepBraTumIA-segmentation/atlas/skull_strip/ct1_skull_strip.nii.gz",
              "t2w": "DeepBraTumIA-segmentation/atlas/skull_strip/t2_skull_strip.nii.gz",
              "t2f": "DeepBraTumIA-segmentation/atlas/skull_strip/flair_skull_strip.nii.gz"},
    "coreg_hdg": {"t1n": "HD-GLIO-AUTO-segmentation/registered/T1_r2s_bet_reg.nii.gz",
                  "t1c": "HD-GLIO-AUTO-segmentation/registered/CT1_r2s_bet_reg.nii.gz",
                  "t2w": "HD-GLIO-AUTO-segmentation/registered/T2_r2s_bet_reg.nii.gz",
                  "t2f": "HD-GLIO-AUTO-segmentation/registered/FLAIR_r2s_bet_reg.nii.gz"},
}
PROTOCOLS = tuple(FILES)
PRESPECIFIED = ("coreg", "as_stored")   # the two protocols of the analysis


def date_stamp() -> str:
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def case_id(patient: str, date: str) -> str:
    return f"LUMIERE_{patient}_{date}"


def inventory(path: Path = HERE / "inventory_by_name.csv") -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def date_record(row: Dict[str, str], protocol: str, data_root: Path = DATA_ROOT) -> Optional[Dict[str, Any]]:
    """Case record of one date under ``protocol`` (None when the protocol has no image at that date)."""
    rel_dir = Path("Imaging") / row["patient"] / row["date"]
    files = {f: str(rel_dir / FILES[protocol][f]) for f in FAMILIES if (data_root / rel_dir / FILES[protocol][f]).exists()}
    if not files:
        return None
    ref = next(f for f in REF_ORDER if f in files)
    cid = case_id(row["patient"], row["date"])
    return {"case_id": cid, "group_id": row["patient"], "files": files, "channel": {},
            "label": str(Path("placeholder_labels") / protocol / f"{cid}_label0.nii.gz"), "ref_family": ref,
            "patient": row["patient"], "date": row["date"], "week": int(row["week"]), "suffix": int(row["suffix"]),
            "order": int(row["order"]), "first_date": int(row["first_date"])}


# ---------------------------------------------------------------------------------------------------- header level
def header_grid(path: Path):
    img = _nib().load(str(path))
    return tuple(int(v) for v in img.shape), np.asarray(img.affine, np.float64), img


def same_grid(a, b) -> bool:
    """build_case's own test (shape equal, affine allclose atol 1e-3), on header geometry."""
    return a[0] == b[0] and np.allclose(a[1], b[1], atol=1e-3)


def plan_date(rec: Dict[str, Any], data_root: Path = DATA_ROOT) -> Dict[str, Any]:
    """Header-level plan of one date: reference, which families share its grid, reorientation of the reference."""
    g = {f: header_grid(data_root / p)[:2] for f, p in rec["files"].items()}
    ref = rec["ref_family"]
    shape_zyx = tuple(reversed(g[ref][0]))
    info = KC.reorient_zyx(np.zeros(shape_zyx, np.uint8), g[ref][1])[2]
    sp = [float(v) for v in KC.spacing(g[ref][1])]
    return {"case_id": rec["case_id"], "ref_family": ref, "families": sorted(rec["files"]),
            "same_grid_as_ref": {f: same_grid(g[f], g[ref]) for f in rec["files"]},
            "ref_shape_xyz": list(g[ref][0]), "ref_spacing_xyz": [round(v, 4) for v in sp],
            "ref_reorient": info, "voxels": {f: int(np.prod(g[f][0])) for f in g}}


# ---------------------------------------------------------------------------------------------------- build
def write_placeholder_label(ref_path: Path, out: Path) -> None:
    """All-zero uint8 label on the reference image's grid (header geometry only; no segmentation is read)."""
    nib = _nib()
    shp, aff, img = header_grid(ref_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lab = nib.Nifti1Image(np.zeros(shp, np.uint8), aff)
    lab.set_qform(aff, code=1)
    lab.set_sform(aff, code=1)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}.nii.gz")
    nib.save(lab, str(tmp))
    os.replace(tmp, out)


def write_registration(root_p: Path, rec: Dict[str, Any], data_root: Path) -> List[str]:
    """Registration file for the families that are not on the reference grid: identity in world coordinates
    (the scanner / header geometry), i.e. no registration (protocol 'as stored'). Returns those families."""
    g = {f: header_grid(data_root / p)[:2] for f, p in rec["files"].items()}
    ref = rec["ref_family"]
    off = [f for f in rec["files"] if f != ref and not same_grid(g[f], g[ref])]
    if not off:
        return []
    rp = KC.registration_path(root_p, DS, rec["case_id"])
    rp.parent.mkdir(parents=True, exist_ok=True)
    body = {"case_id": rec["case_id"], "note": "LUMIERE as stored: header geometry only, no registration",
            "families": {f: {"world_rigid": None, "rigid": None, "selected": "affine_only", "metric": None}
                         for f in off}}
    tmp = rp.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1))
    os.replace(tmp, rp)
    return off


def add_t1c_placeholder(cdir: Path, ref: str) -> None:
    """Zero t1c.npz on the reference grid of ``ref`` (dates without t1c)."""
    from anvs.data.common import load_npz

    c = load_npz(cdir / f"{ref}.npz", mmap=False)
    d = {k: np.asarray(c[k]) for k in c}
    d["image"] = np.zeros_like(d["image"], dtype=np.float16)
    d["norm"] = np.array([0.0, 1.0, 0.0])
    d["family"] = np.array("t1c")
    d["is_ref"] = np.array(True)
    d["placeholder"] = np.array(True)
    save_npz_atomic(cdir / "t1c.npz", d)


def build_date(rec: Dict[str, Any], protocol: str, cache_root: Path = CACHE_ROOT, data_root: Path = DATA_ROOT,
               force: bool = False) -> Dict[str, Any]:
    root_p = cache_root / protocol
    cdir = root_p / DS / rec["case_id"]
    meta_p = cdir / "meta.json"
    if meta_p.exists() and not force:
        m = json.loads(meta_p.read_text())
        if m.get("status") == "ok" and (m.get("lumiere") or {}).get("complete"):
            return m
    ref = rec["ref_family"]
    write_placeholder_label(data_root / rec["files"][ref], data_root / rec["label"])
    off = write_registration(root_p, rec, data_root)
    kc_rec = {k: rec[k] for k in ("case_id", "group_id", "files", "channel", "label")}
    old = KC.REF_FAMILY[DS]
    try:
        KC.REF_FAMILY[DS] = ref           # this process only, this call only (reference-family rule above)
        m = KC.build_case(DS, kc_rec, data_root, root=root_p, force=True, inventory=None,
                          split_of={rec["case_id"]: "lumiere"})
    finally:
        KC.REF_FAMILY[DS] = old
    real = [f for f in FAMILIES if f in rec["files"]]
    if ref != "t1c":
        add_t1c_placeholder(cdir, ref)
        s2r = json.loads((cdir / "src_to_ref.json").read_text())
        s2r["t1c"] = {"affine_only": np.eye(4).tolist(), "rigid": None, "world_rigid": None, "metric": None,
                      "selected": "identity", "same_grid_as_ref": True, "placeholder": True}
        tmp = cdir / "src_to_ref.tmp.json"
        tmp.write_text(json.dumps(s2r, indent=1))
        os.replace(tmp, cdir / "src_to_ref.json")
        m["available"] = [f for f in FAMILIES if f in real or f == "t1c"]
    m["lumiere"] = {"protocol": protocol, "patient": rec["patient"], "date": rec["date"], "week": rec["week"],
                    "suffix": rec["suffix"], "order": rec["order"], "first_date": rec["first_date"],
                    "real_available": real, "grid_family": ref, "t1c_placeholder": ref != "t1c",
                    "label_placeholder": True,
                    "label_note": "all-zero placeholder on the reference grid; the automated segmentations are not "
                                  "read by the cache builder",
                    "header_geometry_maps": off, "files": rec["files"], "complete": True,
                    "builder_sha256": KC.sha256_file(Path(__file__))}
    tmp = cdir / "meta.tmp.json"
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, meta_p)
    return m


def _worker_init(log_path: str) -> None:
    from anvs.data.common import worker_init_single_thread

    worker_init_single_thread()
    lumiere_guard.LOG = log_path
    lumiere_guard.install("build_cache.py worker")


def _star(args):
    rec, protocol, cache_root, data_root, force = args
    try:
        return build_date(rec, protocol, Path(cache_root), Path(data_root), force)
    except Exception as e:  # noqa: BLE001 -- reported per date
        return {"status": "error", "case_id": rec["case_id"], "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-2000:]}


def finalize(protocol: str, cache_root: Path = CACHE_ROOT) -> Dict[str, Any]:
    droot = cache_root / protocol / DS
    rows, n_ok, issues, size = [], 0, {}, 0
    for cdir in sorted(p for p in droot.iterdir() if p.is_dir() and not p.name.startswith("_")):
        mp = cdir / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        n_ok += int(m.get("status") == "ok" and (m.get("lumiere") or {}).get("complete", False))
        for i in m["qc"]["issues"]:
            issues[i] = issues.get(i, 0) + 1
        for f, fm in m["families_meta"].items():
            rows.append({"case_id": m["case_id"], "patient": m["group_id"], "date": m["lumiere"]["date"], "family": f,
                         "Z": fm["shape"][0], "H": fm["shape"][1], "W": fm["shape"][2], "sx": fm["spacing"][0],
                         "sy": fm["spacing"][1], "sz": fm["spacing"][2], "resampled": fm["resampled"],
                         "same_grid_as_ref": fm["same_grid_as_ref"], "input": fm["file"],
                         "input_sha256": m["inputs_sha256"].get(fm["file"], "")})
        size += sum(f.stat().st_size for f in cdir.iterdir() if f.is_file())
    with open(droot / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rec = {"protocol": protocol, "created": date_stamp(), "n_dates_ok": n_ok, "qc_issues": issues,
           "size_bytes": size, "index_sha256": KC.sha256_file(droot / "index.csv"),
           "builder_sha256": KC.sha256_file(Path(__file__)), "cache_py_sha256": KC.sha256_file(Path(KC.__file__)),
           "label": "all-zero placeholders (no segmentation read)"}
    (droot / "manifest_lumiere.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=PROTOCOLS)
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--data-root", default=str(DATA_ROOT))
    ap.add_argument("--inventory", default=str(HERE / "inventory_by_name.csv"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", nargs="*", default=())
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--allow-not-prespecified", action="store_true")
    ap.add_argument("--open-log", default=str(lumiere_guard.LOG))
    a = ap.parse_args(argv)
    if a.protocol not in PRESPECIFIED and not a.allow_not_prespecified:
        raise SystemExit(f"protocol {a.protocol} is not one of the analysis protocols {PRESPECIFIED}; "
                         "needs --allow-not-prespecified")
    lumiere_guard.LOG = a.open_log
    lumiere_guard.install(f"build_cache.py {a.protocol}")
    data_root, cache_root = Path(a.data_root), Path(a.cache_root)
    if a.finalize:
        print(json.dumps(finalize(a.protocol, cache_root), indent=1))
        return 0
    recs = [r for r in (date_record(row, a.protocol, data_root) for row in inventory(Path(a.inventory))) if r]
    if a.only:
        recs = [r for r in recs if r["case_id"] in set(a.only)]
    i, n = (int(v) for v in a.shard.split("/"))
    recs = recs[i::n]
    t0 = time.time()
    if a.plan_only:
        plans = [plan_date(r, data_root) for r in recs]
        out = HERE / "logs" / f"cache_plan_{a.protocol}.json"
        summ = {"date_stamp": date_stamp(), "protocol": a.protocol, "n_dates": len(plans),
                "ref_family": {f: sum(p["ref_family"] == f for p in plans) for f in FAMILIES},
                "dates_all_on_ref_grid": sum(all(p["same_grid_as_ref"].values()) for p in plans),
                "families_off_ref_grid": sum(sum(not v for v in p["same_grid_as_ref"].values()) for p in plans),
                "ref_voxels_total": int(sum(p["voxels"][p["ref_family"]] for p in plans)),
                "all_voxels_total": int(sum(sum(p["voxels"].values()) for p in plans)),
                "ref_slice_axis_moved": sum(p["ref_reorient"]["slice_axis_rascan"] != 2 for p in plans),
                "seconds": round(time.time() - t0, 1)}
        out.write_text(json.dumps({"summary": summ, "plans": plans}, indent=1))
        print(json.dumps(summ, indent=1))
        return 0
    jobs = [(r, a.protocol, str(cache_root), str(data_root), a.force) for r in recs]
    res = []
    if a.workers <= 1:
        res = [_star(j) for j in jobs]
    else:
        from multiprocessing import get_context

        with get_context("spawn").Pool(a.workers, initializer=_worker_init, initargs=(a.open_log,),
                                       maxtasksperchild=25) as pool:
            for k, m in enumerate(pool.imap_unordered(_star, jobs, chunksize=1)):
                res.append(m)
                if m.get("status") != "ok":
                    print(f"[lumiere-cache] ERROR {m.get('case_id')}: {m.get('error')}", flush=True)
                if (k + 1) % 25 == 0:
                    print(f"[lumiere-cache] {k + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    bad = [m for m in res if m.get("status") != "ok"]
    log = {"date_stamp": date_stamp(), "protocol": a.protocol, "shard": a.shard, "n": len(res), "n_error": len(bad),
           "errors": bad[:20], "seconds": round(time.time() - t0, 1),
           "seconds_per_date": [m.get("seconds") for m in res if m.get("status") == "ok"]}
    tag = a.shard.replace("/", "of")
    (HERE / "logs" / f"cache_build_{a.protocol}_{tag}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "seconds_per_date"}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
