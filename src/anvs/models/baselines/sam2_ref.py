"""SAM 2 with an oracle box prompt (reference only).

NOT a trainable model and deliberately NOT in the model registry: it needs the ground-truth mask to build its prompt.
Protocol:

1. take the reference-sequence volume ``image[Z,H,W]`` (cached, z-scored) and its GT mask;
2. find the slice with the largest GT area; the oracle prompt is the tight GT bounding box on that slice
   (``box_margin`` pixels added, default 0);
3. convert the slices to 8-bit RGB frames (window = 0.5-99.5th percentile of the volume, grey replicated to RGB) and
   treat them as a video (frame index = slice index);
4. SAM 2 video predictor: add the box on the prompt slice, propagate forward and backward through the slices;
5. binary mask = union over frames of (mask logits > 0) for object 1.

Every result produced with this module must be labelled "oracle prompt / reference only" (it uses GT information).
Package: the official ``sam2`` (github.com/facebookresearch/sam2); checkpoints ``sam2.1_hiera_small.pt`` /
``sam2.1_hiera_base_plus.pt`` in ``$ANVS_WEIGHTS`` (default: ``weights/`` under the repository root).
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

WEIGHTS_DIR = Path(os.environ.get("ANVS_WEIGHTS", Path(__file__).resolve().parents[4] / "weights"))
SAM2_MODELS: Dict[str, Tuple[str, str]] = {
    # size: (hydra config name inside the sam2 package, checkpoint file name)
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
}
SAM2_URLS = {
    "small": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    "base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
}


class Sam2Unavailable(RuntimeError):
    """Raised when the sam2 package or the checkpoint is missing."""


def sam2_available(size: str = "small") -> Tuple[bool, str]:
    """(ok, reason) — whether the package imports and the checkpoint exists."""
    try:
        import sam2  # noqa: F401
        from sam2.build_sam import build_sam2_video_predictor  # noqa: F401
    except Exception as e:  # pragma: no cover - depends on the environment
        return False, f"sam2 package not importable: {e!r}"
    ck = WEIGHTS_DIR / SAM2_MODELS[size][1]
    if not ck.is_file():
        return False, f"checkpoint missing: {ck} (download from {SAM2_URLS[size]})"
    return True, "ok"


def oracle_box(mask: np.ndarray, margin: int = 0) -> Tuple[int, np.ndarray]:
    """Largest-area slice index and its GT box ``[x0, y0, x1, y1]`` (pixel coords, inclusive-exclusive like SAM)."""
    if mask.ndim != 3:
        raise ValueError("mask must be [Z,H,W]")
    areas = mask.reshape(mask.shape[0], -1).sum(1)
    if areas.max() <= 0:
        raise ValueError("empty GT mask: no oracle prompt possible")
    k = int(np.argmax(areas))
    ys, xs = np.nonzero(mask[k])
    H, W = mask.shape[1:]
    x0, x1 = max(0, xs.min() - margin), min(W - 1, xs.max() + margin)
    y0, y1 = max(0, ys.min() - margin), min(H - 1, ys.max() + margin)
    return k, np.array([x0, y0, x1 + 1, y1 + 1], dtype=np.float32)


def to_frames_uint8(image: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """[Z,H,W] float -> [Z,H,W,3] uint8 with a per-volume percentile window."""
    img = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    g = np.clip((img - lo) / max(float(hi - lo), 1e-6), 0, 1)
    g = (g * 255.0 + 0.5).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=-1)


@dataclass
class Sam2BoxRef:
    """Oracle-box SAM 2 slice-propagation reference. Build once, call :meth:`segment` per volume."""

    size: str = "small"
    device: str = "cuda:0"
    box_margin: int = 0
    jpeg_quality: int = 100

    def __post_init__(self) -> None:
        ok, why = sam2_available(self.size)
        if not ok:
            raise Sam2Unavailable(why)
        import torch
        from sam2.build_sam import build_sam2_video_predictor

        cfg, ck = SAM2_MODELS[self.size]
        self._torch = torch
        self.predictor = build_sam2_video_predictor(cfg, str(WEIGHTS_DIR / ck), device=self.device)

    def segment(self, image: np.ndarray, gt_mask: np.ndarray) -> Dict[str, Any]:
        """Return {'pred': uint8[Z,H,W], 'prompt_slice': int, 'box': [x0,y0,x1,y1]}."""
        from PIL import Image

        torch = self._torch
        k, box = oracle_box(gt_mask, self.box_margin)
        frames = to_frames_uint8(image)
        Z, H, W = gt_mask.shape
        pred = np.zeros((Z, H, W), dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="sam2_frames_") as d:
            for z in range(Z):  # the sam2 video loader reads a folder of <int>.jpg frames
                Image.fromarray(frames[z]).save(os.path.join(d, f"{z:05d}.jpg"), quality=self.jpeg_quality)
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if "cuda" in self.device else _nullctx()
            with torch.inference_mode(), autocast:
                state = self.predictor.init_state(video_path=d)
                self.predictor.add_new_points_or_box(inference_state=state, frame_idx=k, obj_id=1, box=box)
                for reverse in (False, True):
                    for fidx, obj_ids, logits in self.predictor.propagate_in_video(state, reverse=reverse):
                        ids = list(obj_ids)
                        if 1 not in ids:
                            continue
                        m = (logits[ids.index(1)] > 0.0).float().cpu().numpy().reshape(-1, H, W)[0]
                        pred[fidx] = np.maximum(pred[fidx], m.astype(np.uint8))
                self.predictor.reset_state(state)
        return {"pred": pred, "prompt_slice": k, "box": box.tolist()}


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None


__all__ = ["Sam2BoxRef", "Sam2Unavailable", "sam2_available", "oracle_box", "to_frames_uint8", "SAM2_MODELS"]
