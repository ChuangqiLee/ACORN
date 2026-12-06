#!/usr/bin/env python3
"""Submit the test-role evaluations that the BraTS test-set analysis reads (spine_eval/; Python 3.6+).

One job per run and protocol for the twelve runs that evaluate every subset (the six any-subset systems with their
seeds, and unet_k_full); one job with both protocols for each dedicated network. Order of submission and `nice`:
coreg of the six systems first (the files the analysis cannot do without), then their unaligned protocol, then the runs
reported without a test. A job whose table exists does nothing (inner_eval_spine.sh), so a second call of this
launcher repeats no evaluation; it refuses all the same when its own list of submitted jobs exists, unless --again.

usage: python3 launch_spine.py            # prints the sbatch commands, submits nothing
       python3 launch_spine.py --submit   # submits and writes logs/launch_spine.tsv (job id, run, protocols)
       options: --long RUN[,RUN...]  runs that get a 24 h time limit instead of 12 h (on the partition named by
                                     $ACORN_LONG_PARTITION when it is set; adapt to your cluster)
                --only RUN[,RUN...]  restrict to these runs;  --again  submit although logs/launch_spine.tsv exists
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SBATCH = HERE / "eval_spine_p100.sbatch"
LOGS = HERE / "logs"
TSV = LOGS / "launch_spine.tsv"
PREFIX = "K_brats2024_gli_"
LONG_PARTITION = os.environ.get("ACORN_LONG_PARTITION", "")   # partition for --long runs (empty: the sbatch default)


def runs():
    out = []
    for line in (HERE / "spine_runs.yaml").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, tier = line.split(":")
        out.append((name.strip(), int(tier)))
    return out


def plan(only):
    jobs = []           # (nice, run, protocols)
    rr = [(r, t) for r, t in runs() if not only or r in only]
    for r, t in rr:
        if t == 1:
            jobs.append((0, r, ("coreg",)))
    for r, t in rr:
        if t == 1:
            jobs.append((200, r, ("unaligned",)))
    for r, t in rr:
        if t == 2 and "_ded_" not in r:
            jobs.append((400, r, ("coreg",)))
            jobs.append((400, r, ("unaligned",)))
    for r, t in rr:
        if t == 2 and "_ded_" in r:
            jobs.append((400, r, ("coreg", "unaligned")))
    return jobs


def job_name(run, protos):
    return "an-spine-%s-%s" % (run[len(PREFIX):], "".join(p[0] for p in protos))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--long", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    known = {r for r, _ in runs()}
    long_runs = {x for x in a.long.split(",") if x}
    only = {x for x in a.only.split(",") if x}
    bad = (long_runs | only) - known
    if bad:
        print("refused: not in spine_runs.yaml: %s" % sorted(bad))
        return 2
    if len(known) != 27:
        print("refused: spine_runs.yaml lists %d runs, expected 27" % len(known))
        return 2
    if a.submit and TSV.exists() and not a.again:
        print("refused: %s exists (jobs were submitted before); --again submits all the same" % TSV)
        return 2
    jobs = plan(only)
    code = ""
    if a.submit:
        LOGS.mkdir(exist_ok=True)
        c = subprocess.run(["bash", str(HERE / "spine_code_sha.sh")], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        code = c.stdout.strip()
        if c.returncode != 0 or len(code) != 64:
            print("refused: no code fingerprint (spine_code_sha.sh): %s" % c.stderr.strip())
            return 2
        print("code fingerprint of this submission: %s" % code)
        q = subprocess.run(["squeue", "-h", "-u", __import__("getpass").getuser(), "-o", "%j"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        if q.returncode != 0:
            print("refused: the queue cannot be read: %s" % q.stderr.strip())
            return 2
        queued = set(q.stdout.split())
        dup = sorted(n for n in (job_name(r, protos) for _, r, protos in jobs) if n in queued)
        if dup:
            print("refused: these job names are in the queue already: %s" % ", ".join(dup))
            return 2
    n_sub = 0
    for nice, r, protos in jobs:
        cmd = ["sbatch", "--parsable", "--nice=%d" % nice, "--job-name=%s" % job_name(r, protos),
               "--output=%s/spine_%s_%s-%%j.log" % (LOGS, r, "+".join(protos))]
        if code:
            cmd.append("--export=ALL,SPINE_CODE=%s" % code)
        if r in long_runs:
            cmd += (["--partition=%s" % LONG_PARTITION] if LONG_PARTITION else []) + ["--time=24:00:00"]
        cmd += [str(SBATCH), r] + list(protos)
        if not a.submit:
            print(" ".join(cmd))
            continue
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        out = p.stdout.strip().splitlines()
        jid = out[-1].split(";")[0] if out else ""
        if p.returncode != 0 or not jid.isdigit():
            print("stopped: sbatch failed for %s %s (rc %d): %s" % (r, "+".join(protos), p.returncode, p.stderr.strip()))
            print("the %d jobs listed so far stay submitted" % n_sub)
            break
        with open(str(TSV), "a") as f:                     # written job by job: a broken connection loses no line
            f.write("%s\t%s\t%s\t%d\t%s\t%s\n" % (jid, r, "+".join(protos), nice, "long" if r in long_runs else "12h", code))
        n_sub += 1
        print("%s\t%s\t%s" % (jid, r, "+".join(protos)))
    if a.submit:
        print("%d jobs submitted; list: %s" % (n_sub, TSV))
    else:
        print("# %d jobs (nothing submitted; add --submit)" % len(jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
