"""Tests of the cache-directory exemption of lumiere_guard and of the parity criterion of infer_lumiere:

    python -I results/analysis/change_fusion/lumiere/tests/test_guard_parity.py

No LUMIERE file is opened and the real LUMIERE roots are never used: the guard part runs in a child process whose
``lumiere_guard.ROOTS`` are replaced by two fake roots in a fresh temporary directory (and whose open log lies in that
directory); the parity part uses synthetic tables only.

G   lumiere_guard on fake roots (child process; the audit hook is installed after the fixture is created):
    G1  index.csv under <root0>/cache_kfam/<protocol>/brats2024_gli/ can be written and read back (as
        build_cache.finalize writes it); manifest_lumiere.json and meta.json there too;
    G2  still refused elsewhere under the roots: a .csv (Imaging, placeholder_labels, the root itself, the download
        root, a table name), a segmentation-like name (seg_mask, segmentation.nii.gz), a brain mask, a .tfm, a .mat,
        a .zip, measured_volumes, also when they do not exist (refused before the operating system opens them);
    G3  narrow: a sibling 'cache_kfam_x/', a 'cache_kfam' deeper in the tree, 'cache_kfam' under the download root,
        a '..' path that leaves cache_kfam, a file symlink and a directory symlink inside cache_kfam that lead out of
        it, a root whose 'cache_kfam' is itself a symlink (to Imaging and to another directory): all refused;
    G4  the open log records every open under the roots (the exempted index.csv opens for writing and reading, with
        their modes) and one REFUSED line per refusal; the guard counts agree;
    G5  the exempted directory is exactly realpath(root0)/cache_kfam; files under it with other names are opened.
P   infer_lumiere.parity_criterion on synthetic tables, 2 cases x 15 subsets x 3
    regions (and a dedicated-network shape, 2 x 8 x 3):
    P1  equal tables pass (90 bit-identical);
    P2  a one-ulp difference passes (and is counted as not bit-identical);
    P3  a difference of exactly 0.0005 mL fails (above and below);
    P4  a difference of one voxel (0.001 mL) fails;
    P5  a pred_empty mismatch fails;
    P6  a missing key fails; an extra key fails; a wrong number of keys fails;
    P7  the record's 'criterion' text states the half-voxel bound and pred_empty; main() exits 3 when the parity
        check fails and 0 when it passes (parity() replaced by a stub; no model, no file).
Writes logs/test_guard_parity.json.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PY = sys.executable
# temporary directories for the fake roots: outside both LUMIERE roots, beside the other test data of this build
TMP_BASE = os.environ.get("LUMIERE_TEST_TMP",
                          os.path.join(os.environ.get("ACORN_WORK", "/tmp/acorn_work"), "lumiere_build_tests"))
RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(cond)


# ============================================================================================== G (child process)
def child_guard(tmp: str) -> int:
    sys.path.insert(0, str(HERE))
    import lumiere_guard as G

    tmp = os.path.realpath(tmp)
    r0, r1, r2 = (os.path.join(tmp, n) for n in ("lumiere", "lumiere_dl", "lumiere_symcache"))
    r3 = os.path.join(tmp, "lumiere_symcache2")
    # ---- fixture (before the hook)
    for d in (r0 + "/cache_kfam/coreg/brats2024_gli/LUMIERE_P-001_week-000", r0 + "/cache_kfam/as_stored/brats2024_gli",
              r0 + "/Imaging/Patient-001/week-000",
              r0 + "/placeholder_labels/coreg", r0 + "/cache_kfam_x", r0 + "/Imaging/sub/cache_kfam", r1 + "/cache_kfam",
              r2 + "/Imaging", r3 + "/othercache", tmp + "/outside"):
        os.makedirs(d, exist_ok=True)
    with open(r0 + "/Imaging/Patient-001/week-000/real_table.csv", "w") as fh:
        fh.write("secret\n")
    with open(r0 + "/Imaging/Patient-001/week-000/seg_mask.nii.gz", "w") as fh:
        fh.write("x")
    with open(r2 + "/Imaging/index.csv", "w") as fh:
        fh.write("x")
    with open(tmp + "/outside/plain.txt", "w") as fh:
        fh.write("x")
    cdir = r0 + "/cache_kfam/coreg/brats2024_gli"
    os.symlink(r0 + "/Imaging/Patient-001/week-000/real_table.csv", cdir + "/link_out.csv")
    os.symlink(r0 + "/Imaging/Patient-001/week-000/seg_mask.nii.gz", cdir + "/link_seg.nii.gz")
    os.symlink(r0 + "/Imaging", r0 + "/cache_kfam/dirlink")
    os.symlink(r2 + "/Imaging", r2 + "/cache_kfam")          # cache_kfam itself a symlink into Imaging
    os.symlink(r3 + "/othercache", r3 + "/cache_kfam")       # cache_kfam itself a symlink to another directory
    log = os.path.join(tmp, "opened_files_test.txt")
    G.ROOTS = (r0, r1)
    G.LOG = log
    G.install("tests/test_guard_parity.py child")
    out = {}

    def try_open(p, mode="r"):
        try:
            with open(p, mode) as fh:
                if "w" in mode:
                    fh.write("case_id,family\nLUMIERE_P-001_week-000,t1c\n")
                    return "written"
                return "read:" + fh.read()
        except G.LumiereAccessError:
            return "REFUSED"
        except FileNotFoundError:
            return "ENOENT"
        except OSError as e:
            return f"OSError:{type(e).__name__}"

    # G5 / G1
    out["cache_dir"] = G.cache_dir()
    out["cache_dir_expected"] = r0 + "/cache_kfam"
    idx = cdir + "/index.csv"
    out["G1_index_write"] = try_open(idx, "w")
    out["G1_index_read"] = try_open(idx, "r")
    out["G1_manifest_write"] = try_open(cdir + "/manifest_lumiere.json", "w")
    out["G1_meta_write"] = try_open(cdir + "/LUMIERE_P-001_week-000/meta.json", "w")
    out["G1_as_stored_index_write"] = try_open(r0 + "/cache_kfam/as_stored/brats2024_gli/index.csv", "w")
    # G2: still refused (existing and non-existing paths)
    refuse = {
        "csv_imaging_existing": r0 + "/Imaging/Patient-001/week-000/real_table.csv",
        "csv_imaging_absent": r0 + "/Imaging/Patient-001/week-000/other.csv",
        "csv_placeholder_labels": r0 + "/placeholder_labels/coreg/index.csv",
        "csv_root0": r0 + "/index.csv",
        "csv_root1_table": r1 + "/LUMIERE-ExpertRating-v202211.csv",
        "csv_root1_demographics": r1 + "/LUMIERE-Demographics_Pathology.csv",
        "csv_root1_completeness": r1 + "/LUMIERE-datacompleteness.csv",
        "seg_mask_existing": r0 + "/Imaging/Patient-001/week-000/seg_mask.nii.gz",
        "segmentation_nii": r0 + "/Imaging/Patient-001/week-000/HD-GLIO-AUTO-segmentation/registered/segmentation.nii.gz",
        "brain_mask": r0 + "/Imaging/Patient-001/week-000/DeepBraTumIA-segmentation/atlas/skull_strip/brain_mask.nii.gz",
        "tfm": r0 + "/Imaging/Patient-001/week-000/DeepBraTumIA-segmentation/native/transform.tfm",
        "mat": r0 + "/Imaging/Patient-001/week-000/HD-GLIO-AUTO-segmentation/registered/T1_reg.mat",
        "zip": r1 + "/Imaging-v202211.zip",
        "measured_volumes": r0 + "/Imaging/Patient-001/week-000/DeepBraTumIA-segmentation/measured_volumes_in_mm3.json",
        # G3: narrowness
        "sibling_cache_kfam_x": r0 + "/cache_kfam_x/index.csv",
        "deeper_cache_kfam": r0 + "/Imaging/sub/cache_kfam/index.csv",
        "cache_kfam_under_download_root": r1 + "/cache_kfam/index.csv",
        "dotdot_escape": cdir + "/../../../Imaging/Patient-001/week-000/real_table.csv",
        "dotdot_escape_absent": r0 + "/cache_kfam/../Imaging/x.csv",
        "file_symlink_out_csv": cdir + "/link_out.csv",
        "file_symlink_out_seg": cdir + "/link_seg.nii.gz",
        "dir_symlink_out": r0 + "/cache_kfam/dirlink/Patient-001/week-000/real_table.csv",
        "dir_symlink_out_seg": r0 + "/cache_kfam/dirlink/Patient-001/week-000/seg_mask.nii.gz",
    }
    out["G2"] = {k: try_open(p, "r") for k, p in refuse.items()}
    out["G2_write"] = {k: try_open(refuse[k], "w") for k in ("csv_imaging_absent", "csv_root0", "sibling_cache_kfam_x",
                                                             "dotdot_escape_absent")}
    # G3: a root whose cache_kfam is a symlink (into Imaging; to another directory): no exemption
    G.ROOTS = (r2, r1)
    out["symlinked_cache_dir"] = G.cache_dir()
    out["G3_symlinked_cache_into_imaging"] = try_open(r2 + "/cache_kfam/index.csv", "r")
    out["G3_symlinked_cache_into_imaging_direct"] = try_open(r2 + "/Imaging/index.csv", "r")
    G.ROOTS = (r3, r1)
    out["symlinked_cache_dir2"] = G.cache_dir()
    out["G3_symlinked_cache_other_dir"] = try_open(r3 + "/cache_kfam/index.csv", "w")
    G.ROOTS = (r0, r1)
    out["outside_roots_plain"] = try_open(tmp + "/outside/plain.txt", "r")
    out["counts"] = G.counts()
    G.LOG = os.path.join(tmp, "unused.txt")   # stop appending before reading the log (the log is outside the roots)
    with open(log) as fh:
        out["log_lines"] = [ln.rstrip("\n").split("\t") for ln in fh]
    out["refuse_paths"] = {k: os.path.realpath(p) for k, p in refuse.items()}
    out["roots"] = [r0, r1, r2, r3]
    print("CHILD_JSON " + json.dumps(out))
    return 0


def test_guard() -> bool:
    ok = True
    with tempfile.TemporaryDirectory(prefix="guard_test_", dir=TMP_BASE) as tmp:
        p = subprocess.run([PY, "-I", __file__, "--child-guard", tmp], capture_output=True, text=True, timeout=300)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("CHILD_JSON ")]
        if p.returncode != 0 or not line:
            return check("G child process ran", False, (p.stdout[-1500:] + p.stderr[-1500:]))
        o = json.loads(line[0][len("CHILD_JSON "):])
    r0, r1, r2, r3 = o["roots"]
    cdir = r0 + "/cache_kfam/coreg/brats2024_gli"
    ok &= check("G5 exempt directory = realpath(root0)/cache_kfam", o["cache_dir"] == o["cache_dir_expected"],
                o["cache_dir"])
    ok &= check("G1 index.csv under cache_kfam/<protocol>/<dataset>/ written and read back",
                o["G1_index_write"] == "written" and o["G1_index_read"].startswith("read:case_id,family"),
                f"{o['G1_index_write']} / {o['G1_index_read'][:30]}")
    ok &= check("G1 manifest_lumiere.json, meta.json and the as_stored index.csv under cache_kfam written",
                o["G1_manifest_write"] == "written" and o["G1_meta_write"] == "written" and
                o["G1_as_stored_index_write"] == "written",
                f"{o['G1_manifest_write']}, {o['G1_meta_write']}, {o['G1_as_stored_index_write']}")
    g2 = ("csv_imaging_existing", "csv_imaging_absent", "csv_placeholder_labels", "csv_root0", "csv_root1_table",
          "csv_root1_demographics", "csv_root1_completeness", "seg_mask_existing", "segmentation_nii", "brain_mask",
          "tfm", "mat", "zip", "measured_volumes")
    ok &= check("G2 a .csv, segmentation names, a brain mask, a .tfm, a .mat, a .zip, measured volumes elsewhere "
                "under the roots are refused (read)", all(o["G2"][k] == "REFUSED" for k in g2),
                {k: o["G2"][k] for k in g2})
    ok &= check("G2 the same refusals for writing", all(v == "REFUSED" for v in o["G2_write"].values()), o["G2_write"])
    g3 = ("sibling_cache_kfam_x", "deeper_cache_kfam", "cache_kfam_under_download_root", "dotdot_escape",
          "dotdot_escape_absent", "file_symlink_out_csv", "file_symlink_out_seg", "dir_symlink_out",
          "dir_symlink_out_seg")
    ok &= check("G3 narrow: sibling, deeper, download-root cache_kfam, '..' escapes, file and directory symlinks "
                "out of cache_kfam are refused", all(o["G2"][k] == "REFUSED" for k in g3), {k: o["G2"][k] for k in g3})
    ok &= check("G3 a root whose cache_kfam is a symlink (into Imaging / to another directory) has no exemption",
                o["symlinked_cache_dir"] == "" and o["symlinked_cache_dir2"] == "" and
                o["G3_symlinked_cache_into_imaging"] == "REFUSED" and
                o["G3_symlinked_cache_into_imaging_direct"] == "REFUSED" and
                o["G3_symlinked_cache_other_dir"] == "REFUSED",
                f"{o['symlinked_cache_dir']!r} {o['symlinked_cache_dir2']!r} {o['G3_symlinked_cache_into_imaging']} "
                f"{o['G3_symlinked_cache_into_imaging_direct']} {o['G3_symlinked_cache_other_dir']}")
    ok &= check("G outside the roots: not affected", o["outside_roots_plain"] == "read:x", o["outside_roots_plain"])
    log = o["log_lines"]
    idx_lines = [ln for ln in log if len(ln) == 4 and ln[3] == cdir + "/index.csv"]
    modes = sorted(ln[2] for ln in idx_lines)
    refused = [ln for ln in log if len(ln) == 4 and ln[2] == "REFUSED"]
    n_refused_expected = len(g2) + len(g3) + len(o["G2_write"]) + 3
    ok &= check("G4 the open log records the index.csv opens (write and read, with modes) under the tag",
                len(idx_lines) == 2 and any("w" in m for m in modes) and any("r" in m for m in modes) and
                all(ln[1] == "tests/test_guard_parity.py child" for ln in idx_lines), str(idx_lines))
    ok &= check("G4 one REFUSED line per refusal; counts agree; every refused resolved path is logged",
                len(refused) == n_refused_expected == o["counts"]["refused"] and
                all(any(ln[3] == o["refuse_paths"][k] for ln in refused) for k in g2 + g3),
                f"refused lines {len(refused)}, expected {n_refused_expected}, counts {o['counts']}")
    ok &= check("G4 the exempted opens are logged like every other open (5 file opens under cache_kfam)",
                sum(1 for ln in log if len(ln) == 4 and ln[2] != "REFUSED" and ln[3].startswith(r0 + "/cache_kfam/"))
                == 5, str([ln for ln in log if ln[2] != "REFUSED"]))
    return ok


# ============================================================================================== P
def synth(n_cases=2, n_subsets=15):
    cases = ("BraTS-GLI-00060-100", "BraTS-GLI-00060-101")[:n_cases]
    st = {}
    k = 0
    for c in cases:
        for s in range(n_subsets):
            for reg in ("WT", "TC", "ET"):
                n = 9000 + 1307 * k if (k % 7) else 0   # some empty rows
                st[(c, f"subset{s}", reg)] = (float(n) * 0.001, float(n == 0))
                k += 1
    return st


def test_parity() -> bool:
    sys.path.insert(0, str(HERE))
    import infer_lumiere as IL

    ok = True
    for n_sub in (15, 8):
        st = synth(2, n_sub)
        keys = sorted(st)
        nz = [k for k in keys if st[k][0] > 0]
        k0 = nz[3]
        r = IL.parity_criterion(dict(st), st, n_sub)
        ok &= check(f"P1 ({n_sub} subsets) equal tables pass, all bit-identical",
                    r["pass"] and r["vol_pred_ml_equal"] == len(keys) == 2 * n_sub * 3, str(r))
        m = dict(st)
        m[k0] = (math.nextafter(st[k0][0], math.inf), st[k0][1])
        r = IL.parity_criterion(m, st, n_sub)
        ok &= check(f"P2 ({n_sub} subsets) a one-ulp difference passes (counted as not bit-identical)",
                    r["pass"] and r["vol_pred_ml_equal"] == len(keys) - 1 and m[k0][0] != st[k0][0], str(r))
        m = dict(st)
        m[k0] = (math.nextafter(st[k0][0], -math.inf), st[k0][1])
        ok &= check(f"P2 ({n_sub} subsets) a one-ulp difference downwards passes",
                    IL.parity_criterion(m, st, n_sub)["pass"])
        # exactly 0.0005 mL: a stored value s with (s + 0.0005) - s == 0.0005 exactly in binary floating point
        # (in double precision this holds for 1, 2, 3 voxels upwards and 1-4 voxels downwards; the stored row k0 is
        # set to such a value on both sides)
        cand = [n * 0.001 for n in range(1, 200000)]
        s_up = [s for s in cand if (s + 0.0005) - s == 0.0005]
        s_dn = [s for s in cand if s - (s - 0.0005) == 0.0005]
        hits, hits_dn = s_up, s_dn
        st_u = dict(st)
        st_u[k0] = (s_up[-1], 0.0)
        m = dict(st_u)
        m[k0] = (s_up[-1] + 0.0005, 0.0)
        st_d = dict(st)
        st_d[k0] = (s_dn[-1], 0.0)
        md = dict(st_d)
        md[k0] = (s_dn[-1] - 0.0005, 0.0)
        assert abs(m[k0][0] - st_u[k0][0]) == 0.0005 and abs(md[k0][0] - st_d[k0][0]) == 0.0005
        z = dict(st)
        kz = [k for k in keys if st[k][0] == 0][0]
        z[kz] = (0.0005, st[kz][1])
        ok &= check(f"P3 ({n_sub} subsets) a difference of exactly 0.0005 mL fails (above, below, from 0)",
                    bool(hits) and bool(hits_dn) and not IL.parity_criterion(m, st_u, n_sub)["pass"] and
                    not IL.parity_criterion(md, st_d, n_sub)["pass"] and
                    not IL.parity_criterion(z, st, n_sub)["pass"] and
                    IL.parity_criterion(dict(st_u), st_u, n_sub)["pass"] and
                    IL.parity_criterion(dict(st_d), st_d, n_sub)["pass"],
                    f"stored {s_up[-1]} -> {m[k0][0]}; stored {s_dn[-1]} -> {md[k0][0]}; 0 -> 0.0005")
        # just below half a voxel passes (the bound is strict, at 0.0005)
        m = dict(st)
        m[k0] = (st[k0][0] + 0.00049, st[k0][1])
        ok &= check(f"P3 ({n_sub} subsets) a difference of 0.00049 mL (below half a voxel) passes",
                    IL.parity_criterion(m, st, n_sub)["pass"])
        m = dict(st)
        m[k0] = (st[k0][0] + 0.001, st[k0][1])
        m2 = dict(st)
        m2[k0] = (st[k0][0] - 0.001, st[k0][1])
        r = IL.parity_criterion(m, st, n_sub)
        ok &= check(f"P4 ({n_sub} subsets) a difference of one voxel (0.001 mL) fails (up and down)",
                    not r["pass"] and r["vol_pred_ml_within_half_voxel"] == len(keys) - 1 and
                    not IL.parity_criterion(m2, st, n_sub)["pass"], str(r))
        m = dict(st)
        m[k0] = (st[k0][0], 1.0 - st[k0][1])
        r = IL.parity_criterion(m, st, n_sub)
        ok &= check(f"P5 ({n_sub} subsets) a pred_empty mismatch fails", not r["pass"] and
                    r["pred_empty_equal"] == len(keys) - 1, str(r))
        m = dict(st)
        m.pop(k0)
        r1 = IL.parity_criterion(m, st, n_sub)
        m = dict(st)
        m[("BraTS-GLI-00060-100", "not-a-subset", "WT")] = (0.0, 1.0)
        r2 = IL.parity_criterion(m, st, n_sub)
        st_short = dict(st)
        st_short.pop(k0)
        r3 = IL.parity_criterion(dict(st_short), st_short, n_sub)
        r4 = IL.parity_criterion(dict(st), st, n_sub + 1)
        ok &= check(f"P6 ({n_sub} subsets) a missing key, an extra key, a wrong number of keys fail",
                    not r1["pass"] and r1["n_missing"] == 1 and not r2["pass"] and r2["n_extra"] == 1 and
                    not r3["pass"] and not r4["pass"], f"{r1['n_missing']} {r2['n_extra']} {r3['n_keys']} "
                                                       f"{r4['n_keys_expected']}")
    ok &= check("P7 the criterion text states the half-voxel bound",
                "half a voxel" in IL.PARITY_CRITERION and "0.0005 mL" in IL.PARITY_CRITERION and
                "pred_empty" in IL.PARITY_CRITERION and IL.PARITY_TOL_ML == 0.0005, IL.PARITY_CRITERION)
    return ok


def child_exit(tmp: str) -> int:
    """main() with parity() replaced: exit 3 on a failed parity check, 0 on a passed one (no model, no file)."""
    sys.path.insert(0, str(HERE))
    import infer_lumiere as IL
    import lumiere_guard as G

    G.ROOTS = (os.path.join(tmp, "r0"), os.path.join(tmp, "r1"))
    codes = []
    for verdict in (False, True):
        IL.parity = lambda *a, _v=verdict, **k: {"pass": _v}
        codes.append(IL.main(["--run", "runs/K_brats2024_gli_unet_k", "--parity", "--parity-out",
                              os.path.join(tmp, "par"), "--open-log", os.path.join(tmp, "log.txt")]))
    print("CHILD_EXIT " + json.dumps(codes))
    return 0


def test_exit() -> bool:
    with tempfile.TemporaryDirectory(prefix="exit_test_", dir=TMP_BASE) as tmp:
        p = subprocess.run([PY, "-I", __file__, "--child-exit", tmp], capture_output=True, text=True, timeout=600)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("CHILD_EXIT ")]
    if not line:
        return check("P7 main() exit codes (child)", False, p.stdout[-1000:] + p.stderr[-1500:])
    codes = json.loads(line[0][len("CHILD_EXIT "):])
    return check("P7 main(): exit 3 when the parity check fails, 0 when it passes", codes == [3, 0], str(codes))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child-guard":
        return child_guard(sys.argv[2])
    if len(sys.argv) > 2 and sys.argv[1] == "--child-exit":
        return child_exit(sys.argv[2])
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    res = {}
    for name, fn in (("guard", test_guard), ("parity", test_parity), ("exit", test_exit)):
        try:
            res[name] = fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            res[name] = False
            RESULTS[f"{name} crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
    out = {"date_stamp": stamp, "all_pass": all(res.values()) and all(v["pass"] for v in RESULTS.values()),
           "n_checks": len(RESULTS), "n_fail": sum(not v["pass"] for v in RESULTS.values()), "checks": RESULTS}
    (HERE / "logs" / "test_guard_parity.json").write_text(json.dumps(out, indent=1, default=str))
    print("ALL PASS" if out["all_pass"] else f"FAILURES: {out['n_fail']}")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
