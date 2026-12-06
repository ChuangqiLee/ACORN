# CALIBRATION-role evaluation of one K run: ckpt_best, SSN 16, fp16 autocast (the validation-evaluation path). Never
# the test role.
#   BraTS : coreg (primary), thick5, unaligned (all subsets), then c1 per degradation level (per-case list
#           data/splits/public_multimodal/<ds>_c1_degradations_v2.json): primary seed 2026 only; only the subsets
#           containing a family the level degrades; not for dedicated networks without t1c / t2f; BraTS on one time
#           point per patient (results/analysis/kfam/c1_onetimepoint_brats_calib.json, 43 cases)
#           -> <ds>_calib_c1_c<level>_{cases.csv,summary.json}; plan from jobs/c1_plan.py
#   The other datasets the code supports have their own protocol lists below.
# Idempotent: a protocol / level is skipped when its summary exists AND matches this plan (amp, subsets, BraTS c1 case
# list); a summary that does not match is moved with its CSV to eval_kfam/superseded/ (not read by analysis_k.py) and
# re-evaluated.
# Runs inside the container (eval_calib_p100.sbatch); ACORN_REPO = repository root.
# usage: inner_eval_calib.sh <exp_id> [amp: fp16 (default) | off | config]
E=${1:?exp id}
AMP=${2:-fp16}
H="${ACORN_REPO:?set ACORN_REPO}"
J=$H/results/analysis/kfam/jobs
R=$H/runs/$E; O=$R/eval_kfam; SPLIT=calib
CL=$H/results/analysis/kfam/c1_onetimepoint_brats_calib.json
case $E in
  K_brats2024_gli_*) DS=brats2024_gli; PROTOS="coreg thick5 unaligned c1";;
  K_msd_task01_*)    DS=msd_task01;    PROTOS="coreg thick5 unaligned c1";;
  K_isles2022_*)     DS=isles2022;     PROTOS="native flair5";;
  *) echo "[eval-calib] unknown dataset for $E"; exit 2;;
esac
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch,sys,anvs; print('python', sys.version.split()[0], 'torch', torch.__version__, 'anvs', anvs.__file__)"
[ -f $R/ckpt_best.pt ] || { echo "[eval-calib] no ckpt_best.pt for $E"; echo "[eval-calib] finished $E FAIL=1"; exit 1; }
echo "[eval-calib] $E dataset=$DS split=$SPLIT protocols='$PROTOS' amp=$AMP cpus=${SLURM_CPUS_PER_TASK:-?}"
FAIL=0
matches() {  # matches <tag> <subsets spec> <case list or ''>: 0 when the summary exists and was made with this plan
  python - "$O/${1}_summary.json" "$AMP" "$2" "$3" <<'PY'
import json, sys, hashlib
p, amp, sub, cl = sys.argv[1:5]
try:
    d = json.load(open(p))
except FileNotFoundError:
    sys.exit(2)
ok = d.get("amp") == amp and d.get("subsets") == sub and d.get("split") == "calib"
if cl:
    ok = ok and (d.get("case_list") or {}).get("file_sha256") == hashlib.sha256(open(cl, "rb").read()).hexdigest()
else:
    ok = ok and not d.get("case_list")
sys.exit(0 if ok else 1)
PY
}
run() {  # run <tag> <subsets spec> <case list or ''> [evaluator args...]
  local TAG=$1 SUB=$2 LIST=$3; shift 3
  matches "$TAG" "$SUB" "$LIST"; local m=$?
  if [ $m = 0 ]; then echo "[eval-calib] skip $TAG (summary exists, same plan)"; return 0; fi
  if [ $m = 1 ]; then
    mkdir -p $O/superseded; mv -f $O/${TAG}_summary.json $O/${TAG}_cases.csv $O/superseded/ 2>/dev/null
    echo "[eval-calib] $TAG: existing summary made with another plan (amp/subsets/case list) -> moved to eval_kfam/superseded/"
  fi
  local t0=$(date +%s); echo "[eval-calib] $(date -u +%FT%TZ) start $TAG subsets=$(echo $SUB | tr ',' '\n' | wc -l | sed 's/^1$/all-or-1/')"
  local A=(--run $R --split $SPLIT --ssn-k 16 --workers 2 --metric-workers 4 --device cuda --amp $AMP --subsets "$SUB" "$@")
  if [ -n "$LIST" ]; then python -u $J/eval_kfam_cases.py --case-list $LIST -- "${A[@]}"; else python -u -m anvs.evaluate_kfam "${A[@]}"; fi
  local rc=$?
  local w=$(( $(date +%s) - t0 ))
  [ $rc = 0 ] && [ ! -f "$O/${TAG}_summary.json" ] && rc=no_summary
  [ "$rc" = 0 ] || FAIL=$((FAIL + 1))
  local NI=$(python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('n_items'), d.get('n_rows'), d.get('wall_s'))" "$O/${TAG}_summary.json" 2>/dev/null)
  echo "[eval-calib] $(date -u +%FT%TZ) $E $TAG rc=$rc wall=$w s items/rows/eval_wall=${NI:-NA}"
}
for P in $PROTOS; do
  if [ $P != c1 ]; then run ${DS}_${SPLIT}_${P} all "" --protocol $P; continue; fi
  PLAN=$(python $J/c1_plan.py $E) || { echo "[eval-calib] c1 plan failed"; FAIL=$((FAIL + 1)); continue; }
  if [ "${PLAN:0:5}" = "SKIP " ]; then echo "[eval-calib] c1 skipped: ${PLAN:5}"; continue; fi
  LIST=""; [ $DS = brats2024_gli ] && LIST=$CL
  while read -r L SUB; do
    run "${DS}_${SPLIT}_c1_c${L}" "$SUB" "$LIST" --protocol c1 --condition "$L"
  done <<< "$PLAN"
done
echo "[eval-calib] finished $E FAIL=$FAIL"
[ $FAIL = 0 ]
