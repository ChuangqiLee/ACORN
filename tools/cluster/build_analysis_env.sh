#!/bin/bash
# Conda recipe of the analysis interpreter (parameter computation, the BraTS and LUMIERE analyses, table generation).
#
# Pinned versions:
#   python 3.11.18, numpy 2.4.6, pandas 3.1.0, scipy 1.17.1   the versions the analyses were run with
#   matplotlib-base 3.10.9, scikit-learn 1.9.1, pyyaml 6.0.3  figures, configs
#   typing_extensions (not pinned)                           needed by nibabel
# Not installed here: nibabel (5.3.2 was used; install it into the environment or put a directory that contains it on
# ACORN_PYLIBS), torch (the analysis modules do not import it; GPU work runs in the training environment).
#
# conda from the channel conda-forge only (on systems with an old C library, PyPI wheels of these versions may not
# install). If CONDA_MODULE is set (e.g. a Miniforge3 environment module), it is loaded first; otherwise `conda` must be
# on PATH. Everything is written under <root> (default $ACORN_WORK/analysis_env): the environment in <root>/env, conda's
# package cache in <root>/pkgs.
#
# The script overwrites and deletes nothing: it refuses if <root>/env exists. It reads no project data.
#
# usage:  bash tools/cluster/build_analysis_env.sh plan  [root]   solve only; prints the package list; installs nothing
#         bash tools/cluster/build_analysis_env.sh build [root]   create the environment, record it, check the versions
#         bash tools/cluster/build_analysis_env.sh add   [root]   install into the existing environment the packages of
#                                                                 ADD_SPECS that it lacks, changing no installed package
#         bash tools/cluster/build_analysis_env.sh check [root]   print and check the versions of an existing environment and
#                                                                 load nibabel the way the LUMIERE analysis does
# exit code: 0 done; 1 a version differs from the pinned versions; 2 refused or wrong usage; other: conda's own.
set -euo pipefail

MODE="${1:-}"
ROOT="${2:-${ACORN_WORK:?set ACORN_WORK or pass a root}/analysis_env}"
MODULE="${CONDA_MODULE:-}"
SPECS=(python=3.11.18 numpy=2.4.6 pandas=3.1.0 scipy=1.17.1 matplotlib-base=3.10.9 scikit-learn=1.9.1 pyyaml=6.0.3)
ADD_SPECS=(typing_extensions)   # pure Python; the exact build is recorded in the explicit list written after the install
WANT_PY=3.11.18; WANT_NP=2.4.6; WANT_PD=3.1.0; WANT_SP=1.17.1

case "$MODE" in plan|build|add|check) ;; *) echo "usage: $0 plan|build|add|check [root]" >&2; exit 2 ;; esac

check_versions() {
  # prints the versions and compares the four pinned ones; no project file is opened
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ROOT/env/bin/python" -I - "$WANT_PY" "$WANT_NP" "$WANT_PD" "$WANT_SP" <<'PY'
import os, sys, importlib
want = dict(zip(("python", "numpy", "pandas", "scipy"), sys.argv[1:5]))
have = {"python": sys.version.split()[0]}
for m in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "yaml"):
    have[m] = importlib.import_module(m).__version__
for k in ("python", "numpy", "pandas", "scipy", "sklearn", "matplotlib", "yaml"):
    print("  %-11s %s%s" % (k, have[k], ("   (pinned: %s)" % want[k]) if k in want else ""))
bad = [k for k in want if have[k] != want[k]]
print("versions equal to the pinned versions:", "yes" if not bad else "NO (" + ", ".join(bad) + ")")
# nibabel as results/analysis/change_fusion/frozen/confirm_rule_c_lumiere.py uses it (Nifti1Image.from_bytes on
# gzip-decompressed bytes); here on a volume made in memory
import gzip, pathlib
import numpy as np
nib_ok = "yes"
try:
    try:
        import nibabel
    except ImportError:
        if os.environ.get("ACORN_PYLIBS"):
            sys.path.append(os.environ["ACORN_PYLIBS"])
    import nibabel as nib
    raw = gzip.compress(nib.Nifti1Image(np.arange(8, dtype=np.int16).reshape(2, 2, 2), np.eye(4)).to_bytes())
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    a = np.rint(np.asarray(img.dataobj)).astype(np.int64)
    assert a.sum() == 28 and float(np.prod(img.header.get_zooms()[:3])) == 1.0
    print("  %-11s %s   (from %s)" % ("nibabel", nib.__version__, pathlib.Path(nib.__file__).parent.parent))
except Exception as e:  # the type only: enough to act on
    nib_ok = "NO (%s)" % type(e).__name__
print("nibabel loads and reads a volume from bytes:", nib_ok)
sys.exit(1 if bad or nib_ok != "yes" else 0)
PY
}

if [ "$MODE" = check ]; then
  [ -x "$ROOT/env/bin/python" ] || { echo "refused: no environment at $ROOT/env" >&2; exit 2; }
  echo "[analysis-env] $(date '+%F %T %Z') check of $ROOT/env"
  rc=0; check_versions || rc=$?
  exit $rc
fi

if [ -n "$MODULE" ]; then
  set +u
  [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
  module load "$MODULE"
  set -u
fi
echo "[analysis-env] $(date '+%F %T %Z') mode=$MODE root=$ROOT conda=$(conda --version 2>&1)"

if [ "$MODE" = add ]; then
  [ -x "$ROOT/env/bin/python" ] || { echo "refused: no environment at $ROOT/env" >&2; exit 2; }
  export CONDA_PKGS_DIRS="$ROOT/pkgs"
  conda install -y --solver=libmamba -p "$ROOT/env" --override-channels -c conda-forge --freeze-installed "${ADD_SPECS[@]}"
  STAMP="$(date +%Y%m%dT%H%M%S)"
  conda list -p "$ROOT/env" --explicit --md5 > "$ROOT/CONDA_EXPLICIT_$STAMP.txt"
  conda list -p "$ROOT/env" > "$ROOT/CONDA_LIST_$STAMP.txt"
  echo "added $(date '+%F %T %Z'): ${ADD_SPECS[*]}; no installed package changed (--freeze-installed); packages now: $(grep -c -v '^[#@]' "$ROOT/CONDA_EXPLICIT_$STAMP.txt") (exact builds in CONDA_EXPLICIT_$STAMP.txt)" >> "$ROOT/BUILD_RECORD.txt"
  rc=0; check_versions || rc=$?
  echo "[analysis-env] $(date '+%F %T %Z') add done, exit code $rc"
  exit $rc
fi

if [ "$MODE" = plan ]; then
  # a solve only: the package cache of the solve goes to a temporary folder that this run removes again
  PLAN_TMP="$(mktemp -d)"
  CONDA_PKGS_DIRS="$PLAN_TMP/pkgs" conda create --dry-run --solver=libmamba -p "$PLAN_TMP/env_not_created" \
      --override-channels -c conda-forge "${SPECS[@]}" || true
  rm -rf "$PLAN_TMP"
  exit 0
fi

# build
if [ -e "$ROOT/env" ]; then echo "refused: $ROOT/env exists; nothing is overwritten or deleted" >&2; exit 2; fi
mkdir -p "$ROOT"
export CONDA_PKGS_DIRS="$ROOT/pkgs"
conda create -y --solver=libmamba -p "$ROOT/env" --override-channels -c conda-forge "${SPECS[@]}" "${ADD_SPECS[@]}"
conda list -p "$ROOT/env" --explicit --md5 > "$ROOT/CONDA_EXPLICIT.txt"
conda list -p "$ROOT/env" > "$ROOT/CONDA_LIST.txt"
{
  echo "built $(date '+%F %T %Z') by tools/cluster/build_analysis_env.sh"
  echo "module ${MODULE:-none}; channel conda-forge; specs: ${SPECS[*]} ${ADD_SPECS[*]}"
  echo "packages: $(grep -c -v '^[#@]' "$ROOT/CONDA_EXPLICIT.txt") (exact builds with md5 in CONDA_EXPLICIT.txt)"
} > "$ROOT/BUILD_RECORD.txt"
echo "[analysis-env] $(date '+%F %T %Z') environment created; $(grep -c -v '^[#@]' "$ROOT/CONDA_EXPLICIT.txt") packages"
rc=0; check_versions || rc=$?
echo "[analysis-env] $(date '+%F %T %Z') done, exit code $rc"
exit $rc
