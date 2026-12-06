# Evaluation of one BraTS K run on the test role. The calibration recipe of kfam/jobs/inner_eval_calib.sh with the split
# changed and nothing else: ckpt_best, SSN 16, fp16 autocast, workers 2, metric workers 4, all subsets, one evaluator
# call per protocol. Protocols: coreg, unaligned (what frozen/confirm_rule_c.py reads). No thick5, no c1.
# Once only. A call is CLAIMED before it starts (claims/<run>__<protocol>, an atomic mkdir); a claimed call is never
# started again by any job, whatever became of the first attempt. A call that has written its table is never repeated
# (the SSN draws are not seeded): an existing summary or table is left as it is, nothing is moved or deleted. To retry a
# call that ended WITHOUT a table, rename its claim directory (e.g. to <run>__<protocol>.attempt1) and submit the job
# again.
# This script opens no evaluation table itself. spine_record.py counts the rows and the key columns of the table a call
# wrote and stores the counts beside this script (records/); it prints no value of any result.
# usage (inside a Slurm job only): inner_eval_spine.sh <exp_id> <protocol> [<protocol>]
E=${1:?exp id}; shift
[ $# -ge 1 ] || { echo "[eval-spine] no protocol given"; exit 2; }
H="${ACORN_REPO:?set ACORN_REPO}"
S=$H/results/analysis/change_fusion/spine_eval
R=$H/runs/$E; O=$R/eval_kfam; SPLIT=test; DS=brats2024_gli; AMP=fp16
[ -n "${SLURM_JOB_ID:-}" ] || { echo "[eval-spine] not inside a Slurm job: refused"; exit 2; }
grep -q -E "^${E}: [12]\$" $S/spine_runs.yaml || { echo "[eval-spine] $E is not in spine_runs.yaml: refused"; exit 2; }
for P in "$@"; do
  case $P in coreg|unaligned) ;; *) echo "[eval-spine] protocol '$P' is not read by the change-fusion analysis: refused"; exit 2;; esac
done
# one fingerprint of the code this call runs (evaluator, data classes, this recipe); stored in every structure record
CODE=$(bash $S/spine_code_sha.sh) || { echo "[eval-spine] code fingerprint failed"; exit 2; }
echo "[eval-spine] code fingerprint $CODE"
if [ -n "${SPINE_CODE:-}" ] && [ "$SPINE_CODE" != "$CODE" ]; then
  echo "[eval-spine] the code changed since the submission (fingerprint at submission $SPINE_CODE): nothing is run"; exit 2
fi
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch,sys,anvs; print('python', sys.version.split()[0], 'torch', torch.__version__, 'anvs', anvs.__file__)" \
  || { echo "[eval-spine] the evaluation environment does not import: nothing is claimed or run"; exit 3; }
[ -f $R/ckpt_best.pt ] || { echo "[eval-spine] no ckpt_best.pt for $E"; echo "[eval-spine] finished $E FAIL=1"; exit 1; }
echo "[eval-spine] $E dataset=$DS split=$SPLIT protocols='$*' amp=$AMP cpus=${SLURM_CPUS_PER_TASK:-?} job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
mkdir -p $S/records $S/claims
FAIL=0
for P in "$@"; do
  TAG=${DS}_${SPLIT}_${P}; REC=$S/records/${E}__${P}.json; C=$S/claims/${E}__${P}
  if [ -e "$O/${TAG}_summary.json" ]; then
    echo "[eval-spine] $E $TAG: the summary exists; the call is complete and is not repeated"
    [ -f "$REC" ] || python -I -B $S/spine_record.py "$O/${TAG}_cases.csv" "$REC" "$E" "$P" summary_present NA "$CODE" || FAIL=$((FAIL + 1))
    continue
  fi
  if [ -e "$O/${TAG}_cases.csv" ]; then
    echo "[eval-spine] $E $TAG: a table without a summary exists (the table is written whole, by one rename); nothing is repeated or moved"
    [ -f "$REC" ] || python -I -B $S/spine_record.py "$O/${TAG}_cases.csv" "$REC" "$E" "$P" table_without_summary NA "$CODE" || FAIL=$((FAIL + 1))
    continue
  fi
  if mkdir "$C" 2>/dev/null; then
    echo "$SLURM_JOB_ID ${SLURM_RESTART_COUNT:-0} $(hostname) $(date -u +%FT%TZ)" > "$C/job"
  else
    echo "[eval-spine] $E $TAG: claimed before (job $(cut -d' ' -f1 "$C/job" 2>/dev/null)); nothing is run; rename the claim directory to retry"
    FAIL=$((FAIL + 1)); continue
  fi
  t0=$(date +%s); echo "[eval-spine] $(date -u +%FT%TZ) start $E $TAG"
  python -u -m anvs.evaluate_kfam --run $R --split $SPLIT --allow-test --ssn-k 16 --workers 2 --metric-workers 4 \
    --device cuda --amp $AMP --subsets all --protocol $P
  rc=$?
  w=$(( $(date +%s) - t0 ))
  [ $rc = 0 ] && [ ! -f "$O/${TAG}_summary.json" ] && rc=no_summary
  [ "$rc" = 0 ] || FAIL=$((FAIL + 1))
  python -I -B $S/spine_record.py "$O/${TAG}_cases.csv" "$REC" "$E" "$P" "$rc" "$w" "$CODE" \
    || { echo "[eval-spine] $E $TAG: the structure record failed"; FAIL=$((FAIL + 1)); }
  echo "[eval-spine] $(date -u +%FT%TZ) $E $TAG rc=$rc wall=$w s"
done
echo "[eval-spine] finished $E FAIL=$FAIL"
[ $FAIL = 0 ]
