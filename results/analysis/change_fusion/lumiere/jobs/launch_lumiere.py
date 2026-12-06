"""Launcher of the LUMIERE build jobs (Slurm). Nothing is submitted with --dry.

    python -I results/analysis/change_fusion/lumiere/jobs/launch_lumiere.py --dry
    python -I results/analysis/change_fusion/lumiere/jobs/launch_lumiere.py      # submits

Job graph (job names an-lum-*; logs under results/analysis/change_fusion/lumiere/logs/):
  (a) cache_lumiere.sbatch coreg, cache_lumiere.sbatch as_stored        CPU partition, 16 CPUs, 96 GB, 6 h
  (b) parity_lumiere.sbatch <run>, eleven runs + sixteen further runs   GPU, 1 h; exit 3 = parity failed
  (c) infer_lumiere.sbatch <run> <protocol> <i>/<n>                     GPU, 12 h, afterok (a) + (b)
  (d) merge_lumiere.sbatch <run> <protocol> (when n > 1)                CPU, afterok all shards of (c)
Runs: the eleven runs of the six any-subset systems under both protocols; the sixteen runs of the dedicated networks
and the full-set-only control (unet_k_full and the 15 ded_<subset> networks) under protocol coreg only.
Shards: n = ceil(upper estimate of the run x protocol / 6 h), so a shard needs at most half of the 12 h limit.

GPU estimate per run and protocol: seconds per BraTS validation case of the run's stored K-family evaluation
(runs/<run>/eval_kfam/brats2024_gli_val_coreg_summary.json: wall_s / n_items; P100, fp16, all 15 subsets, SSN 16,
distance metrics; the LUMIERE wrapper computes neither SSN nor distance metrics, so these are upper bounds per voxel)
x number of dates x a voxel factor (header-level, logs/cache_plan_<protocol>.json): coreg 0.75-1.0 (atlas grid
182 x 218 x 182 = 7.22 M voxels before the crop against the BraTS cache's 5.06 M after it), as_stored 1.5-2.5 (mean
reference grid 12.8 M voxels before the crop).
"""
import argparse
import csv
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

L = Path(__file__).resolve().parents[1]
H = L.parents[3]
J = L / "jobs"
LOG = L / "logs"
RUNS = ("acorn_k", "acorn_k_s2", "rfnet_k", "rfnet_k_s2", "mmformer_k", "mmformer_k_s2", "hemis_k", "hemis_k_s2",
        "unet_k", "unet_k_s2", "dynunet_k")
FAMS = ("t1n", "t1c", "t2w", "t2f")
RUNS_L7 = ("unet_k_full",) + tuple("ded_" + "-".join(c) for k in (1, 2, 3, 4) for c in itertools.combinations(FAMS, k))
L7_PROTOCOLS = ("coreg",)
FACTOR = {"coreg": (0.75, 1.0), "as_stored": (1.5, 2.5)}
SHARD_H = 6.0


def per_case_s(run):
    s = json.loads((H / "runs" / f"K_brats2024_gli_{run}" / "eval_kfam" / "brats2024_gli_val_coreg_summary.json"
                    ).read_text())
    return s["wall_s"] / s["n_items"], s.get("gpu"), s.get("amp")


def n_dates(protocol):
    p = json.loads((LOG / f"cache_plan_{protocol}.json").read_text())
    return p["summary"]["n_dates"]


def sbatch(args, dry):
    cmd = ["sbatch", "--parsable"] + args
    if dry:
        return "DRY", " ".join(cmd)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return out.split(";")[0], " ".join(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--protocols", nargs="*", default=["coreg", "as_stored"])
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--l7-runs", nargs="*", default=list(RUNS_L7),
                    help="dedicated-network and full-set-only runs (protocol coreg only); none: --l7-runs")
    ap.add_argument("--nice", type=int, default=50)
    a = ap.parse_args()
    plan = [(r, P) for P in a.protocols for r in a.runs] + [(r, P) for P in a.protocols if P in L7_PROTOCOLS
                                                              for r in a.l7_runs]
    runs_all = list(a.runs) + [r for r in a.l7_runs if r not in a.runs]
    rows, est = [], {}
    cache = {}
    for P in a.protocols:
        jid, cmd = sbatch([f"--nice={a.nice}", f"--job-name=an-lum-cache-{P}", f"--output={LOG}/cache_{P}-%j.log",
                           str(J / "cache_lumiere.sbatch"), P], a.dry)
        cache[P] = jid
        rows.append({"job": f"cache {P}", "jobid": jid, "partition": "cpu", "est_h_lo": "", "est_h_hi": "",
                     "command": cmd})
    par = {}
    for r in runs_all:
        jid, cmd = sbatch([f"--nice={a.nice}", f"--job-name=an-lum-par-{r}", f"--output={LOG}/parity_{r}-%j.log",
                           str(J / "parity_lumiere.sbatch"), r], a.dry)
        par[r] = jid
        s, _, _ = per_case_s(r)
        rows.append({"job": f"parity {r}", "jobid": jid, "partition": "gpu", "est_h_lo": round(2 * s / 3600, 3),
                     "est_h_hi": round(2 * s / 3600 + 0.1, 3), "command": cmd})
    tot = {"lo": 0.0, "hi": 0.0}
    for P in a.protocols:
        nd = n_dates(P)
        for r in [r for (r, q) in plan if q == P]:
            s, gpu, amp = per_case_s(r)
            lo, hi = s * nd * FACTOR[P][0] / 3600, s * nd * FACTOR[P][1] / 3600
            tot["lo"] += lo
            tot["hi"] += hi
            n = max(1, math.ceil(hi / SHARD_H))
            est[(r, P)] = {"s_per_brats_case": round(s, 1), "n_dates": nd, "est_h": [round(lo, 2), round(hi, 2)],
                           "shards": n}
            ids = []
            for i in range(n):
                dep = f"--dependency=afterok:{cache[P]}:{par[r]}"
                jid, cmd = sbatch([f"--nice={a.nice}", dep, f"--job-name=an-lum-inf-{r}-{P}-{i}",
                                   f"--output={LOG}/infer_{r}_{P}_{i}of{n}-%j.log", str(J / "infer_lumiere.sbatch"),
                                   r, P, f"{i}/{n}" if n > 1 else "0/1"], a.dry)
                ids.append(jid)
                rows.append({"job": f"infer {r} {P} {i}/{n}", "jobid": jid, "partition": "gpu",
                             "est_h_lo": round(lo / n, 2), "est_h_hi": round(hi / n, 2), "command": cmd})
            if n > 1:
                jid, cmd = sbatch([f"--nice={a.nice}", "--dependency=afterok:" + ":".join(ids),
                                   f"--job-name=an-lum-mrg-{r}-{P}", f"--output={LOG}/merge_{r}_{P}-%j.log",
                                   str(J / "merge_lumiere.sbatch"), r, P], a.dry)
                rows.append({"job": f"merge {r} {P}", "jobid": jid, "partition": "cpu", "est_h_lo": "",
                             "est_h_hi": "", "command": cmd})
    for row in rows:
        print(f"{row['job']:<34} {row['jobid']:<10} {row['partition']:<12} {row['est_h_lo']!s:>6}-{row['est_h_hi']!s:<6}"
              f"  {row['command']}")
    summ = {"p100_hours_inference_total": [round(tot["lo"], 1), round(tot["hi"], 1)],
            "p100_hours_parity_total": round(sum(per_case_s(r)[0] * 2 for r in runs_all) / 3600, 2),
            "runs_L4": list(a.runs), "runs_L7_coreg_only": list(a.l7_runs),
            "per_run_protocol": {f"{r}|{P}": v for (r, P), v in est.items()},
            "n_jobs": len(rows)}
    print(json.dumps(summ, indent=1))
    out = LOG / ("launch_lumiere_dry.tsv" if a.dry else "launch_lumiere.tsv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (LOG / ("launch_lumiere_dry_estimate.json" if a.dry else "launch_lumiere_estimate.json")).write_text(
        json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
