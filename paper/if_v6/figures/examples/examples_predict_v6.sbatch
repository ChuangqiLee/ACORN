#!/bin/bash
#SBATCH --job-name=acorn-examples
#SBATCH --partition=gpu  # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
# Figure of visual examples (Fig. 7 of the ACORN paper): ACORN-K (runs/K_brats2024_gli_acorn_k, seed 2026, ckpt_best) on
# the six examinations that examples_select_v6.py chose, with the settings of the test-set evaluations
# (results/analysis/change_fusion/spine_eval/eval_spine_p100.sbatch and inner_eval_spine.sh: fp16 autocast, SSN 16, all
# subsets, protocol coreg, test role with the guard; PYTHONPATH=$ACORN_REPO/src, AN_ROOT=$ACORN_REPO).
# Environment: ACORN_REPO (repository, a git checkout), ACORN_WORK (work root: private folder and cache), ACORN_CONTAINER
# (Singularity image), ACORN_VENV (Python environment with torch inside the container), optional SINGULARITY (binary)
# and ACORN_LD_LIBRARY_PATH (appended to LD_LIBRARY_PATH inside the container).
# The job log must go to the private folder (examples_selfcheck_v6.py scans it); submit with
#   sbatch --output="$ACORN_WORK/ws/if_fig_examples/logs/predict-%j.log" paper/if_v6/figures/examples/examples_predict_v6.sbatch
# Slurm needs logs/ of the private folder at submission; examples_select_v6.py creates it.
# No date is printed (check C-c scans the logs); durations only.
set -u
umask 077

# ---------------------------------------------------------------- paths
P="${ACORN_REPO:?set ACORN_REPO}"
SCR="${ACORN_WORK:?set ACORN_WORK}"
SIF="${ACORN_CONTAINER:?set ACORN_CONTAINER}"
V="${ACORN_VENV:?set ACORN_VENV}"
SING="${SINGULARITY:-singularity}"
LDL=""
[ -n "${ACORN_LD_LIBRARY_PATH:-}" ] && LDL="export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}$ACORN_LD_LIBRARY_PATH;"
# ---------------------------------------------------------------- end of paths
PRIV=$SCR/ws/if_fig_examples
CACHE=$SCR/public_data/cache_kfam
REL=paper/if_v6/figures/examples
RUN=$P/runs/K_brats2024_gli_acorn_k
SUM=$PRIV/logs/PREDICT_SUMMARY.txt

say() { echo "[if6-examples/host] $*"; }
stop() { say "STOP: $*"; [ -d "$PRIV/logs" ] && [ ! -L "$PRIV/logs" ] && echo "STOP (host): $*" >> "$SUM"; exit 2; }
mode_of() { stat -c %a "$1" 2>/dev/null || stat -f %Lp "$1" 2>/dev/null; }

[ -n "${SLURM_JOB_ID:-}" ] || { say "STOP: not running under Slurm (submit with sbatch)"; exit 2; }
[ -d "$PRIV" ] && [ ! -L "$PRIV" ] || { say "STOP: private folder missing or a symbolic link"; exit 2; }
[ "$(mode_of "$PRIV")" = 700 ] || { say "STOP: private folder mode is not 700"; exit 2; }
[ -d "$PRIV/logs" ] && [ ! -L "$PRIV/logs" ] || { say "STOP: logs folder missing in the private folder"; exit 2; }
say "job $SLURM_JOB_ID on $(hostname -s)"
command -v "$SING" >/dev/null 2>&1 || stop "Singularity not found"
[ -f "$SIF" ] || stop "container image not found"
[ -d "$RUN" ] || stop "run folder of ACORN-K (seed 2026) not found"
command -v git >/dev/null 2>&1 || stop "git not available: the committed state of the scripts cannot be checked"
# the git calls run in a subshell inside the project (no -C option needed, old git versions work too)
FILES="$REL/examples_predict_v6.py $REL/examples_common_v6.py $REL/examples_predict_v6.sbatch"
( cd "$P" && git ls-files --error-unmatch -- $FILES >/dev/null 2>&1 ) || stop "the job scripts are not tracked in the project"
( cd "$P" && git diff --quiet HEAD -- $FILES ) || stop "the job scripts differ from the committed version"
say "project commit $(cd "$P" && git rev-parse --short HEAD); job scripts committed and unchanged"

# code fingerprint of the evaluator, the data classes and the evaluation scripts (spine_code_sha.sh), against the one
# stored in the evaluation record of ACORN-K, coreg (informative; check C-a of examples_selfcheck_v6.py is the test)
FP=$(SPINE_ROOT=$P bash "$P/results/analysis/change_fusion/spine_eval/spine_code_sha.sh" 2>/dev/null)
REC=$P/results/analysis/change_fusion/spine_eval/records/K_brats2024_gli_acorn_k__coreg.json
RFP=$(python3 -c 'import json, sys
try:
    print(json.load(open(sys.argv[1])).get("code_sha256") or "")
except Exception:
    print("")' "$REC" 2>/dev/null)
if [ -z "$FP" ] || [ -z "$RFP" ]; then MATCH=unavailable; elif [ "$FP" = "$RFP" ]; then MATCH=yes; else MATCH=no; fi
say "code fingerprint equal to the evaluation record: $MATCH"

STAMP=$PRIV/logs/.stamp_$SLURM_JOB_ID
: > "$STAMP" || stop "cannot write the stamp for the scan of outside writes"
sleep 1   # a write after the stamp gets a later mtime even with 1-second time stamps
T0=$(date +%s)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /tmp || stop "cannot change to /tmp"
$SING exec --nv --bind "$SCR" --bind "$P" --bind "$V" "$SIF" bash -c "
  H=$P; $LDL
  export PYTHONPATH=\$H/src AN_ROOT=\$H PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PATH=$V/bin:\$PATH
  export EX_CODE_FP_MATCH=$MATCH
  cd \$H && python -u -B \$H/$REL/examples_predict_v6.py --root \$H --private $PRIV --cache $CACHE"
rc=$?
W=$(( $(date +%s) - T0 ))
# files modified during the job in the run folder or the data set's cache (counts only; names are never printed)
NOUT=$(set -o pipefail; find "$RUN" "$CACHE/brats2024_gli" -newer "$STAMP" ! -type d -print 2>/dev/null | wc -l | tr -d ' ')
SCAN_RC=$?
rm -f "$STAMP"
echo "host: python exit $rc; container wall $W s; files modified in the run folder or the cache during the job: $NOUT (scan rc $SCAN_RC)" >> "$SUM"
say "python exit $rc; wall $W s; files modified in the run folder or the cache: $NOUT (scan rc $SCAN_RC)"
[ "$rc" = 0 ] || exit "$rc"
[ "$SCAN_RC" = 0 ] && [ "$NOUT" = 0 ] || { echo "STOP (host): a file was written outside the private folder, or the scan failed" >> "$SUM"; exit 10; }
echo "host: PASS" >> "$SUM"
exit 0
