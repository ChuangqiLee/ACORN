"""Checks C-a, C-b and C-c of the figure of visual examples (Fig. 7 of the ACORN paper).

    python -I -B examples_selfcheck_v6.py --stage pre      # after the prediction job, before the rendering
    python -I -B examples_selfcheck_v6.py --stage final    # after the rendering (C-c then covers the figure too)

C-a  For each of the six examinations and the two configurations, the volumes of WT, TC and ET computed from the saved
     segmentation (voxel count x the evaluator's voxel volume, src/anvs/evaluate_kfam.py) equal vol_pred_ml
     of the stored per-case table of the run K_brats2024_gli_acorn_k (same examination, configuration, region; output
     fused) within 0.001 mL (a difference of exactly one voxel of 1 mm^3 passes; floating slack 1e-9 mL). Also: the
     masks lie on the cached reference grid, the job's own volumes agree, and the reference volumes of the table equal
     meta.json.
C-b  The code that computes the five change values (examples_common_v6.change_values) reproduces the BraTS analysis:
     over all 168 pairs and the two ACORN-K runs, the MSE of the complete-source, as-acquired, common-subset and ACORN
     changes for the setting (acorn_k, ET, t1n+t2w+t2f, full_first) equal mse_ff, mse_naive, mse_meet, mse_W of that row
     of confirmatory/cells_coreg_cube.csv to a relative difference of 1e-9 (the runs and the weight are those of the
     row). The volumes and change values of the three pairs (run of seed 2026) are then written to checks/readings.json
     (private) for the rendering.
C-c  No identifier, date or site in the file names of the private folder, in the logs (every file under logs/, the
     Slurm job log included) and, at stage final, in the figure (its texts, the PDF information and the PNG text chunks).
     The identifiers of BraTS 2024 GLI carry no date and no site; the scan looks for the identifier patterns, the six
     chosen identifiers and their patient keys, and date patterns. The logs to scan must exist: at least one Slurm job
     log logs/predict-<job>.log, SELECT_SUMMARY.txt and PREDICT_SUMMARY.txt, and at stage final RENDER_SUMMARY.txt
     (each a regular, non-empty file); C-c fails if one is missing.
Exit 0 only when every check passes; exit 2 otherwise, naming the failed checks (no identifier, no per-pair value).
Reads the per-case test-role tables of the two ACORN-K runs; prints aggregates only.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

import examples_common_v6 as C  # noqa: E402

SUBSETS14 = ["+".join(c) for k in (1, 2, 3) for c in itertools.combinations(C.FAMS, k)]   # order of confirm_rule_c.py
CELL_LABEL = "RULE C TEST READING"                         # label written by confirm_rule_c.py (compared verbatim)


# ==================================================================================================================
# C-a
# ==================================================================================================================
def check_a(roots: C.Roots, sel: Dict[str, Any]) -> Tuple[bool, List[str]]:
    idx = C.read_private_json(roots, roots.pred_index)
    files = idx.get("files") or {}
    n_sha_bad = 0
    for slot in C.SLOTS:
        for visit in C.VISITS:
            for config, _ in C.CONFIGS:
                p = roots.pred_file(slot, visit, config)
                if p.is_symlink() or not p.is_file() or files.get(p.name) != C.sha256_file(p):
                    n_sha_bad += 1
    if n_sha_bad:
        return False, [f"C-a: FAIL ({n_sha_bad} of 12 mask files missing or changed since the job)"]
    tab = C.load_table(roots.table(C.RUN_MAIN))
    if set(tab["seed"].unique()) != {C.SEED_MAIN}:
        return False, ["C-a: FAIL (the table of the run shown is not of seed 2026)"]
    pv = C.read_private_json(roots, roots.pred_vols)
    n, n_bad, n_grid, n_job, n_ref, dmax = 0, 0, 0, 0, 0, 0.0
    for c in sel["pairs"]:
        slot = int(c["slot"])
        for visit in C.VISITS:
            exam = c[f"visit{visit}"]
            lab = C.load_npz_keys(roots.exam_dir(exam) / "label.npz", ("class_map", "affine"))
            meta = C.read_meta(roots, exam)
            for config, mode in C.CONFIGS:
                z = C.load_npz_keys(roots.pred_file(slot, visit, config),
                                    ("WT", "TC", "ET", "affine", "spacing", "voxel_ml"))
                vv = C.voxel_ml_of(z["spacing"])
                # every tolerance test is written 'not (|a - b| <= tol)', so that a NaN fails it
                if not abs(vv - float(z["voxel_ml"])) <= 1e-15 * max(1.0, vv):
                    n_grid += 1
                if any(z[r].shape != lab["class_map"].shape for r in C.REGIONS) or \
                        not np.allclose(z["affine"], lab["affine"], atol=1e-3):
                    n_grid += 1
                g = tab[(tab["case_id"] == exam) & (tab["input_mode"] == mode)]
                for r in C.REGIONS:
                    n += 1
                    row = g[g["region"] == r]
                    if len(row) != 1:
                        n_bad += 1
                        continue
                    v_mask = float(np.count_nonzero(z[r])) * vv
                    v_tab = float(row["vol_pred_ml"].iloc[0])
                    d = abs(v_mask - v_tab)
                    dmax = max(dmax, d)
                    if not d <= C.TOL_CA_ML + C.TOL_FLOAT:
                        n_bad += 1
                    pj = pv[f"pair{slot}_visit{visit}"][config][r]
                    if not abs(float(pj["vol_pred_ml"]) - v_tab) <= C.TOL_CA_ML + C.TOL_FLOAT:
                        n_job += 1
                    gt = float(row["vol_gt_ml"].iloc[0])
                    if not (abs(gt - float(meta["targets_ml"][r])) <= 1e-9 and
                            abs(gt - float(pj["vol_gt_ml"])) <= 1e-9):
                        n_ref += 1
    ok = n == 36 and n_bad == 0 and n_grid == 0 and n_job == 0 and n_ref == 0
    if ok:
        return True, [f"C-a: pass ({n} volumes from the saved masks against the stored table; largest difference "
                      f"{dmax:.3g} mL; tolerance 0.001 mL; masks on the reference grid; job volumes and reference "
                      f"volumes agree)"]
    return False, [f"C-a: FAIL ({n_bad} of {n} volumes differ by more than 0.001 mL or lack a row; grid problems "
                   f"{n_grid}; job volumes disagreeing {n_job}; reference volumes disagreeing {n_ref})"]


# ==================================================================================================================
# C-b and the change values of the three pairs
# ==================================================================================================================
def run_matrices(d, cases: List[str]):
    """V (cases x subsets) and Y of ET for one run (as in confirm_rule_c.py); None if incomplete."""
    g = d[d["region"] == C.REGION]
    V = g.pivot_table(index="case_id", columns="input_mode", values="V", aggfunc="first").reindex(cases)
    need = [C.FULL] + SUBSETS14
    if any(c not in V for c in need) or V[need].isna().any().any():
        return None
    gy = g[g["input_mode"] == C.FULL].set_index("case_id")["vol_gt_ml"].reindex(cases).to_numpy(float)
    if np.isnan(gy).any():
        return None
    return V, gy


def check_b(roots: C.Roots, sel: Dict[str, Any]) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    import pandas as pd

    runs = C.acorn_runs(roots)
    if not runs:
        return False, ["C-b: FAIL (no usable coreg test-role table of ACORN-K)"], None
    tabs = {r: C.load_table(roots.table(r)) for r in runs}
    seeds = {}
    for r, t in tabs.items():
        s = sorted(t["seed"].unique())
        if len(s) != 1:
            return False, ["C-b: FAIL (a table holds more than one seed)"], None
        seeds[r] = int(s[0])
    if len(set(seeds.values())) != len(seeds):
        return False, ["C-b: FAIL (two runs share a seed)"], None
    # pairs as confirm_rule_c.py forms them from the loaded examinations
    allc = pd.concat([t[["case_id", "group_id"]] for t in tabs.values()]).drop_duplicates("case_id")
    group = dict(zip(allc["case_id"], allc["group_id"]))
    cases = sorted(group, key=lambda c: (group[c], C.time_point(c)))
    pairs_t = C.form_pairs(cases, group)
    ids_m, group_m, pairs_m = C.test_pairs(roots)
    if set(cases) != set(ids_m) or [(a, b) for a, b, _ in pairs_t] != [(a, b) for a, b, _ in pairs_m] or \
            any(group[c] != group_m[c] for c in cases):
        return False, ["C-b: FAIL (the tables' examinations or pairs differ from the manifest's test role)"], None
    n_pat = len({g for _, _, g in pairs_t})
    pos = {c: i for i, c in enumerate(cases)}
    i1 = np.array([pos[a] for a, _, _ in pairs_t])
    i2 = np.array([pos[b] for _, b, _ in pairs_t])
    beta = C.frozen_beta(roots)
    cells = pd.read_csv(roots.cells)
    row = cells[(cells["method"] == C.METHOD) & (cells["region"] == C.REGION) & (cells["subset"] == C.REDUCED)
                & (cells["direction"] == C.DIRECTION)]
    if len(row) != 1:
        return False, ["C-b: FAIL (the per-setting table does not hold exactly one row of the setting)"], None
    row = row.iloc[0]
    msgs = []
    ok = True
    if str(row.get("label")) != CELL_LABEL or str(row.get("role")) != "test":
        ok = False
        msgs.append("C-b: FAIL (the per-setting table is not the test-set result)")
    mats, used = {}, []
    for r in runs:
        m = run_matrices(tabs[r], cases)
        if m is not None:
            mats[r] = m
            used.append(seeds[r])
    want_runs = " ".join(map(str, sorted(used)))
    if int(row["n_pairs"]) != len(pairs_t) or int(row["n_patients"]) != n_pat or \
            str(row["runs"]).strip() != want_runs or int(row["n_runs"]) != len(used):
        ok = False
        msgs.append("C-b: FAIL (pairs, patients or runs of the setting differ from the recomputation)")
    if not abs(float(row["beta_W"]) - beta) <= 1e-12 * max(1.0, abs(beta)):          # NaN fails
        ok = False
        msgs.append("C-b: FAIL (ACORN's weight differs from the setting's beta_W)")
    per_run = {k: [] for k in C.ESTIMATOR_CELL}
    for r in runs:
        if r not in mats:
            continue
        V, Y = mats[r]
        vt = V[C.FULL].to_numpy(float)
        vc = V[C.REDUCED].to_numpy(float)
        cv = C.change_values(Y[i1], Y[i2], vt[i1], vt[i2], vc[i1], vc[i2], beta)
        D = cv["reference"]
        for k in C.ESTIMATOR_CELL:
            per_run[k].append(float(np.mean((cv[k] - D) ** 2)))
    rel = 0.0
    for k, col in C.ESTIMATOR_CELL.items():
        mine = float(np.mean(per_run[k])) if per_run[k] else float("nan")
        ref = float(row[col])
        dd = abs(mine - ref) / max(abs(ref), 1e-300)
        rel = max(rel, dd) if np.isfinite(dd) else float("inf")
    if not rel <= C.REL_TOL_CB:
        ok = False
        msgs.append("C-b: FAIL (an MSE of the setting differs from the analysis output by more than 1e-9 relative)")
    if ok:
        msgs.append(f"C-b: pass (setting acorn_k, ET, t1n+t2w+t2f, visit with every source first: MSE of the "
                    f"complete-source, as-acquired, common-subset and ACORN changes over {len(pairs_t)} pairs of "
                    f"{n_pat} patients and {len(used)} runs equal the per-setting table; largest relative difference "
                    f"{rel:.2g})")
    # ---- volumes and change values of the three pairs (run of seed 2026; the run whose segmentations are drawn)
    readings = None
    if ok:
        if C.RUN_MAIN not in mats:
            return False, msgs + ["C-b: FAIL (the run shown has no complete volumes)"], None
        V, Y = mats[C.RUN_MAIN]
        vt = V[C.FULL].to_numpy(float)
        vc = V[C.REDUCED].to_numpy(float)
        pool = {(x, y) for x, y, _ in pairs_t}
        out = {}
        for c in sel["pairs"]:
            if (c["visit1"], c["visit2"]) not in pool:
                return False, msgs + ["C-b: FAIL (a chosen pair is not a pair of the pool)"], None
            a, b = pos[c["visit1"]], pos[c["visit2"]]
            cv = C.change_values(Y[a], Y[b], vt[a], vt[b], vc[a], vc[b], beta)
            out[str(c["slot"])] = {"ref_ml": [float(Y[a]), float(Y[b])], "full_ml": [float(vt[a]), float(vt[b])],
                                   "reduced_ml": [float(vc[a]), float(vc[b])],
                                   "change": {k: float(v) for k, v in cv.items()}}
        readings = {"run": C.RUN_MAIN, "seed": C.SEED_MAIN, "beta": beta, "region": C.REGION,
                    "direction": C.DIRECTION, "scale": "cube root (mL^(1/3))", "pairs": out}
    return ok, msgs, readings


# ==================================================================================================================
# C-c
# ==================================================================================================================
def missing_logs(roots: C.Roots, final: bool) -> List[str]:
    """Fixed labels of the logs C-c must scan but cannot find (present = a regular, non-empty file, not a symbolic
    link): at least one Slurm job log logs/predict-<job>.log (the one place the evaluator's stderr could leak
    something), SELECT_SUMMARY.txt and PREDICT_SUMMARY.txt; at stage final also RENDER_SUMMARY.txt."""
    def present(p: Path) -> bool:
        return not p.is_symlink() and p.is_file() and p.stat().st_size > 0

    out = []
    if not any(present(p) for p in roots.logs_dir.glob("predict-*.log")):
        out.append("the Slurm job log predict-<job>.log")
    for name in ("SELECT", "PREDICT") + (("RENDER",) if final else ()):
        if not present(roots.summary(name)):
            out.append(f"{name}_SUMMARY.txt")
    return out


def check_c(roots: C.Roots, final: bool) -> Tuple[bool, List[str]]:
    missing = missing_logs(roots, final)
    n_names = n_bad_names = 0
    for p in roots.private.rglob("*"):
        n_names += 1
        if C.find_identifier(p.name) or C.find_date(p.name):
            n_bad_names += 1
    n_logs = n_lines = n_id = n_date = 0
    for p in sorted(roots.logs_dir.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        txt = p.read_bytes().decode("utf-8", "replace")
        n_logs += 1
        n_lines += len(txt.splitlines())
        a, b = C.scan_text(txt)
        n_id += a
        n_date += b
    fig_id = fig_date = 0
    n_texts = 0
    if final:
        for p in (roots.fig_pdf, roots.fig_png, roots.fig_texts):
            if p.is_symlink() or not p.is_file():
                return False, ["C-c: FAIL (the figure files of the rendering are missing)"]
        texts = C.read_private_json(roots, roots.fig_texts).get("texts") or []
        n_texts = len(texts)
        meta = C.pdf_info_strings(roots.fig_pdf) + C.png_text_chunks(roots.fig_png)
        raw = roots.fig_pdf.read_bytes().decode("latin-1")
        for t in list(texts) + meta + [raw]:
            a, b = C.scan_text(str(t))
            fig_id += a
            fig_date += b
    ok = not missing and n_bad_names == 0 and n_id == 0 and n_date == 0 and fig_id == 0 and fig_date == 0
    if ok:
        msg = (f"C-c: pass (file names {n_names}; log files {n_logs} with {n_lines} lines, "
               + "among them the Slurm job log "
               + ("and the summaries of the selection, the prediction and the rendering" if final else
                  "and the summaries of the selection and the prediction")
               + (f"; figure texts {n_texts}, PDF information and PNG text chunks" if final else "; figure not yet drawn")
               + ": no identifier, no date)")
    else:
        msg = (f"C-c: FAIL (logs missing or empty: {len(missing)}"
               + (" (" + ", ".join(missing) + ")" if missing else "")
               + f"; file names with an identifier or a date: {n_bad_names}; log lines with an identifier: "
               f"{n_id}, with a date: {n_date}; figure lines with an identifier: {fig_id}, with a date: {fig_date})")
    return ok, [msg]


# ==================================================================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Checks C-a, C-b, C-c of the figure of visual examples.")
    C.add_root_args(ap)
    ap.add_argument("--stage", choices=("pre", "final"), required=True)
    a = ap.parse_args(argv)
    roots = C.roots_from(a)
    C.set_process_limits()
    C.check_private(roots, create=False)
    sel = C.read_private_json(roots, roots.selection_json)
    C.register_forbidden(sel["exams"])
    C.reset_log()
    final = a.stage == "final"
    C.emit("== self-check, stage {s}", s=a.stage)
    res: Dict[str, bool] = {}
    for name, fn in (("C-a", lambda: check_a(roots, sel)), ("C-b", lambda: check_b(roots, sel))):
        try:
            out = fn()
        except C.Stop as s:
            out = (False, [f"{name}: FAIL ({s.label})"], None)
        except Exception as e:  # noqa: BLE001 - a check that cannot run fails; type only
            out = (False, [f"{name}: FAIL (error {C.safe_type_name(e)})"], None)
        res[name] = out[0]
        for m in out[1]:
            C.emit("{m}", m=C.Lit(m))
        if name == "C-b" and out[0] and len(out) > 2 and out[2] is not None:
            js = json.dumps(out[2], indent=1)
            if final:
                if not roots.readings.is_file() or roots.readings.read_text(encoding="utf-8") != js:
                    res[name] = False
                    C.emit("C-b: FAIL (the volumes differ from those the figure was drawn from)")
            else:
                C.write_private(roots, roots.readings, js)
    ok_c, mc = check_c(roots, final)
    res["C-c"] = ok_c
    for m in mc:
        C.emit("{m}", m=C.Lit(m))
    passed = all(res.values())
    stamp = {"stage": a.stage, "passed": passed, "checks": res,
             "sha256": {p.name: C.sha256_file(p) for p in (roots.selection_json, roots.pred_index, roots.readings)
                        if p.is_file()}}
    if final and passed:
        stamp["sha256"].update({p.name: C.sha256_file(p) for p in (roots.fig_pdf, roots.fig_png)})
    if passed:
        C.emit("all checks at stage {s}: PASS", s=a.stage)
    else:
        C.emit("checks failed at stage {s}: {f}", s=a.stage, f=", ".join(k for k, v in res.items() if not v))
    C.write_private(roots, roots.checks_stamp(a.stage), json.dumps(stamp, indent=1))
    C.write_summary(roots, f"CHECK_{a.stage.upper()}")
    if not passed:
        raise C.Stop("a check failed (named above); the figure is not used")
    return 0


if __name__ == "__main__":
    sys.exit(C.run_main(main, sys.argv[1:]))
