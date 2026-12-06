# Training of one K run inside the project container (ctr.sh: PYTHONPATH = <repo>/src, AN_ROOT = <repo>); resumes from
# runs/<exp_id>/ckpt_last.pt when present. usage: inner_train_k.sh <exp_id>
E=${1:?exp id}
H="${ACORN_REPO:?set ACORN_REPO}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -c "import torch,sys,anvs; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'anvs', anvs.__file__)"
RES=""; [ -f $H/runs/$E/ckpt_last.pt ] && RES="--resume"
echo "[train-k] $(date -u +%FT%TZ) start $E $RES on $(hostname) job ${SLURM_JOB_ID}"
t0=$(date +%s)
python -u -m anvs.train --config $H/configs/exp/$E.yaml --run-dir $H/runs/$E $RES
rc=$?
echo "[train-k] $(date -u +%FT%TZ) end $E rc=$rc wall=$(( $(date +%s) - t0 )) s"
cp -p $H/configs/exp/$E.yaml $H/runs/$E/source_config.yaml 2>/dev/null
exit $rc
