"""Run-directory writer implementing the run contract.

Contract::

    runs/<run_id>/metrics.jsonl   {"ts","epoch","step","split","name","value"} one scalar per line, finite values only
    runs/<run_id>/status.json     {"state","epoch","total_epochs","eta_s","gpu","best","config","started","updated",
                                   "exp_id","name"} rewritten atomically (tmp + os.replace)
    runs/<run_id>/log.txt         plain-text log
    runs/<run_id>/samples/*.png   prediction overlays (image slice + GT contour + prediction contour)

``RunLogger`` is the only object the engine uses to touch these files. When the environment variable
``AN_RUNLOG_STDOUT_ONLY=1`` is set (the job runner sets it because it already streams the child's stdout/stderr into
``log.txt``), :meth:`RunLogger.log` prints to stdout only, so lines are not duplicated.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import sys
import threading
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np

__all__ = ["RunLogger", "now_iso", "atomic_write_json", "sanitize_json"]

VALID_STATES = ("queued", "running", "done", "failed")


def now_iso() -> str:
    """Current time as ISO-8601 UTC with a trailing ``Z`` (second resolution)."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_json(o: Any) -> Any:
    """Recursively convert numpy / torch scalars to python and non-finite floats to ``None``."""
    if isinstance(o, Mapping):
        return {str(k): sanitize_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return sanitize_json(o.tolist())
    if hasattr(o, "item") and callable(getattr(o, "item")) and getattr(o, "ndim", 1) == 0:
        try:
            o = o.item()
        except Exception:  # pragma: no cover - defensive
            return str(o)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if o is None or isinstance(o, str):
        return o
    return str(o)


def atomic_write_json(path: str, obj: Any, indent: Optional[int] = 1) -> None:
    """Write JSON atomically (``path.tmp`` then ``os.replace``); NaN/Inf are written as ``null``."""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(sanitize_json(obj), fh, indent=indent, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class RunLogger:
    """Writes one run directory according to the dashboard contract.

    Parameters
    ----------
    run_dir: directory of the run (created if needed).
    exp_id, name: identifiers copied into ``status.json``.
    config: the fully merged config (stored in ``status.json`` and as ``config.yaml`` by the trainer).
    total_epochs: planned epochs (for the progress bar / ETA).
    gpu: physical GPU index or ``None``.
    """

    def __init__(self, run_dir: str, exp_id: str = "", name: str = "", config: Optional[dict] = None,
                 total_epochs: int = 0, gpu: Optional[int] = None, started: Optional[str] = None) -> None:
        self.run_dir = os.path.abspath(run_dir)
        os.makedirs(os.path.join(self.run_dir, "samples"), exist_ok=True)
        self._lock = threading.Lock()
        self._metrics = open(os.path.join(self.run_dir, "metrics.jsonl"), "a", buffering=1, encoding="utf-8")
        self._stdout_only = os.environ.get("AN_RUNLOG_STDOUT_ONLY", "") == "1"
        self._log = None if self._stdout_only else open(os.path.join(self.run_dir, "log.txt"), "a", buffering=1,
                                                         encoding="utf-8")
        prev = self.read_status(self.run_dir) or {}
        self._status: Dict[str, Any] = {
            "state": "queued", "epoch": int(prev.get("epoch") or 0), "total_epochs": int(total_epochs),
            "eta_s": None, "gpu": gpu, "best": prev.get("best") or {}, "config": config or {},
            "started": started or prev.get("started") or now_iso(), "updated": now_iso(),
            "exp_id": exp_id, "name": name or exp_id,
        }

    # ------------------------------------------------------------------ files
    @staticmethod
    def read_status(run_dir: str) -> Optional[dict]:
        """Return the parsed ``status.json`` of ``run_dir`` or ``None``."""
        p = os.path.join(run_dir, "status.json")
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            return d if isinstance(d, dict) else None
        except (OSError, ValueError):
            return None

    def log(self, msg: str) -> None:
        """Append a timestamped line to ``log.txt`` (unless stdout-only) and echo it to stdout."""
        line = f"[{now_iso()}] {msg}"
        with self._lock:
            print(line, flush=True)
            if self._log is not None:
                self._log.write(line + "\n")

    def scalar(self, name: str, value: Any, step: int, epoch: int, split: str = "train") -> bool:
        """Append one metric line. Non-finite values are skipped (returns ``False``)."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(v):
            return False
        rec = {"ts": now_iso(), "epoch": int(epoch), "step": int(step), "split": str(split), "name": str(name),
               "value": v}
        with self._lock:
            self._metrics.write(json.dumps(rec) + "\n")
        return True

    def scalars(self, values: Mapping[str, Any], step: int, epoch: int, split: str = "train") -> None:
        for k, v in values.items():
            self.scalar(k, v, step=step, epoch=epoch, split=split)

    def status(self, **kw: Any) -> dict:
        """Update fields of ``status.json`` and rewrite it atomically. Returns the full status dict."""
        if "state" in kw and kw["state"] not in VALID_STATES:
            raise ValueError(f"invalid state {kw['state']!r}")
        with self._lock:
            self._status.update(kw)
            self._status["updated"] = now_iso()
            atomic_write_json(os.path.join(self.run_dir, "status.json"), self._status)
            return dict(self._status)

    @property
    def best(self) -> dict:
        return dict(self._status.get("best") or {})

    # --------------------------------------------------------------- samples
    def sample_overlay(self, epoch: int, image: np.ndarray, gt: Optional[np.ndarray], pred: Optional[np.ndarray],
                       case_id: str = "", spacing: Optional[Iterable[float]] = None, title: str = "",
                       tag: str = "val") -> Optional[str]:
        """Save ``samples/e<epoch>_<tag>_<case>.png``: one axial slice with GT (green) and prediction (red) contours.

        ``image``, ``gt`` and ``pred`` are ``[Z,H,W]`` (or ``[H,W]``) arrays on the same grid. The slice with the largest
        GT area is shown (largest predicted area when GT is empty, middle slice otherwise). ``spacing`` = (x, y, z) mm
        sets the pixel aspect ratio. Returns the written path or ``None`` on failure (never raises).
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            img = np.asarray(image, dtype=np.float32)
            g = None if gt is None else np.asarray(gt) > 0
            p = None if pred is None else np.asarray(pred) > 0
            if img.ndim == 3:
                if g is not None and g.any():
                    z = int(np.argmax(g.reshape(g.shape[0], -1).sum(1)))
                elif p is not None and p.any():
                    z = int(np.argmax(p.reshape(p.shape[0], -1).sum(1)))
                else:
                    z = img.shape[0] // 2
                img = img[z]
                g = None if g is None else g[z]
                p = None if p is None else p[z]
                ztxt = f" z={z}"
            else:
                ztxt = ""
            lo, hi = np.percentile(img, [1, 99]) if img.size else (0.0, 1.0)
            aspect = 1.0
            if spacing is not None:
                sp = list(spacing)
                if len(sp) >= 2 and sp[0] > 0:
                    aspect = float(sp[1]) / float(sp[0])
            fig, ax = plt.subplots(figsize=(4.2, 4.4), dpi=110)
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1, aspect=aspect,
                      interpolation="nearest")
            if g is not None and g.any():
                ax.contour(g.astype(np.float32), levels=[0.5], colors=["#22c55e"], linewidths=1.2)
            if p is not None and p.any():
                ax.contour(p.astype(np.float32), levels=[0.5], colors=["#ef4444"], linewidths=1.0)
            ax.set_axis_off()
            ax.set_title(title or f"epoch {epoch} · {case_id}{ztxt}\nGT green · pred red", fontsize=8)
            fig.tight_layout()
            safe_case = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(case_id))[:60]
            fn = os.path.join(self.run_dir, "samples", f"e{int(epoch):04d}_{tag}_{safe_case}.png")
            tmp = fn + ".tmp.png"
            fig.savefig(tmp)
            plt.close(fig)
            os.replace(tmp, fn)
            return fn
        except Exception as e:  # never kill training for a picture
            print(f"[runlog] sample overlay failed: {e!r}", file=sys.stderr, flush=True)
            return None

    def close(self) -> None:
        with self._lock:
            for f in (self._metrics, self._log):
                try:
                    if f is not None:
                        f.close()
                except Exception:
                    pass

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
