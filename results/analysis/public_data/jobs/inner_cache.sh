# Inside the project container (CPU): build the K-family caches of the datasets in $DATASETS (space-separated).
# ACORN_REPO = repository root, ACORN_WORK = work root (the cache goes to $ACORN_WORK/public_data/cache_kfam).
set -eo pipefail
H="${ACORN_REPO:?set ACORN_REPO}"
cd $H
export ANVS_KFAM_CACHE="${ACORN_WORK:?set ACORN_WORK}/public_data/cache_kfam"
python -c "import sys, nibabel, scipy, numpy; print('python', sys.version.split()[0], 'nibabel', nibabel.__version__, 'numpy', numpy.__version__)"
for D in ${DATASETS}; do
  echo "[cache] $(date -u +%FT%TZ) start $D"
  "${PYTHON:-python}" -I scripts/public_multimodal/build_cache.py --dataset $D --workers ${NW:-30}
  echo "[cache] $(date -u +%FT%TZ) done $D"
done
