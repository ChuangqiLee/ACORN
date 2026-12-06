"""Build the K-family working cache of one public dataset.

    python -I scripts/public_multimodal/build_cache.py --dataset brats2024_gli --workers 32
    python -I scripts/public_multimodal/build_cache.py --dataset brats2024_gli --finalize
    options: --manifest PATH (default data/splits/public_multimodal/<dataset>_v2.json), --root DIR (cache root),
             --only id1,id2, --shard i/n, --force

The extracted data are read-only inputs (paths from the split manifest); nothing inside them is executed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ.setdefault(v, "1")

from anvs.data.public_multimodal.cache import build_dataset_cache, finalize  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("brats2024_gli", "msd_task01", "isles2022"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="only write index.csv / cases_qc.csv / manifest.json")
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.finalize:
        i, n = (int(v) for v in a.shard.split("/"))
        only = [s for s in a.only.split(",") if s]
        out = build_dataset_cache(a.dataset, a.manifest, a.root, workers=a.workers, force=a.force, only=only,
                                  shard=(i, n), log=lambda s: print(s, flush=True))
        err = [m for m in out if m.get("status") != "ok"]
        print(json.dumps({"dataset": a.dataset, "built": len(out) - len(err), "errors": len(err),
                          "error_cases": [m["case_id"] for m in err][:20], "seconds": round(time.time() - t0, 1)}),
              flush=True)
        for m in err[:5]:
            print(m.get("traceback", m.get("error")), flush=True)
        if a.only or n > 1:
            return 1 if err else 0
    rec = finalize(a.dataset, a.manifest, a.root)
    print(json.dumps({k: rec[k] for k in ("dataset", "counts", "issues", "n_issue_cases", "size_gb")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
