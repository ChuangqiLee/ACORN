# Full val split, selected checkpoint (ckpt_best), all subsets, SSN 16; protocols coreg + unaligned (BraTS).
# Runs inside the container (eval_val_p100.sbatch); ACORN_REPO = repository root.
# usage: inner_eval_val.sh <exp_id> [amp: fp16 on a 16 GB GPU | config]
E=${1:?exp id}
AMP=${2:-config}
H="${ACORN_REPO:?set ACORN_REPO}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch,sys,anvs; print('python', sys.version.split()[0], 'torch', torch.__version__, 'anvs', anvs.__file__)"
case $E in K_isles2022_*) PROTOS="native";; *) PROTOS="coreg unaligned";; esac
rc=0
for P in $PROTOS; do
  t0=$(date +%s)
  python -u -m anvs.evaluate_kfam --run $H/runs/$E --split val --protocol $P --ssn-k 16 --workers 3 --metric-workers 4 \
    --device cuda --amp $AMP || rc=1
  echo "[eval-val] $(date -u +%FT%TZ) $E $P rc=$rc wall=$(( $(date +%s) - t0 )) s"
done
exit $rc
