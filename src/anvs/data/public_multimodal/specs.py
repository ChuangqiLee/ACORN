"""Dataset layouts, source families, label conventions and case discovery for the public multi-source datasets.

Every dataset is described by a ``DatasetSpec``; ``discover_cases(name, root)`` walks an *extracted* data directory
(read-only; nothing is executed from it) and returns one record per labelled case::

    {"case_id": str, "group_id": str,            # group_id = patient / subject (splits are made by group)
     "files": {family: relative path},           # one file per family (a 4-D file may serve several families)
     "channel": {family: int} | {},              # channel index inside a 4-D file, else empty
     "label": relative path}

Paths are relative to ``root`` so manifests stay valid if the data directory moves.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    families: Tuple[str, ...]                       # canonical family order (= order of the subset mask)
    regions: Mapping[str, Tuple[int, ...]]          # target region -> label classes it contains
    class_names: Mapping[int, str]                  # label value -> name (0 = background)
    label_grid: str                                 # family whose grid the reference label lives on ('all' = shared)
    group_by: str                                   # how cases are grouped for splitting
    licence: str
    source: str
    notes: str = ""
    extra: Mapping[str, object] = field(default_factory=dict)


DATASETS: Dict[str, DatasetSpec] = {
    "brats2024_gli": DatasetSpec(
        name="brats2024_gli",
        families=("t1n", "t1c", "t2w", "t2f"),
        # BraTS 2024 adult glioma post-treatment: 1 NETC, 2 SNFH, 3 ET, 4 RC (resection cavity).
        # Challenge regions: ET = 3, TC = ET + NETC = {1, 3}, WT = ET + NETC + SNFH = {1, 2, 3}; RC reported separately.
        regions={"ET": (3,), "TC": (1, 3), "WT": (1, 2, 3), "RC": (4,)},
        class_names={0: "background", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"},
        label_grid="all",
        group_by="patient = BraTS-GLI-<5 digits> (the trailing -<3 digits> is the time point)",
        licence="BraTS 2024 data use agreement (Synapse syn53708249)",
        source="Synapse syn53708249",
    ),
    "msd_task01": DatasetSpec(
        name="msd_task01",
        families=("t1n", "t1c", "t2w", "t2f"),
        regions={"ET": (3,), "TC": (2, 3), "WT": (1, 2, 3)},
        class_names={0: "background", 1: "edema", 2: "non-enhancing tumour", 3: "enhancing tumour"},
        label_grid="all",
        group_by="case (MSD gives no patient key; one image per case)",
        licence="CC BY-SA 4.0",
        source="Medical Segmentation Decathlon Task01_BrainTumour (MONAI S3 mirror)",
        extra={"channel": {"t2f": 0, "t1n": 1, "t1c": 2, "t2w": 3}},
    ),
    "isles2022": DatasetSpec(
        name="isles2022",
        families=("dwi", "adc", "flair"),
        regions={"lesion": (1,)},
        class_names={0: "background", 1: "ischaemic lesion"},
        label_grid="dwi",
        group_by="subject (sub-strokecaseXXXX; one session per subject)",
        licence="CC BY 4.0",
        source="Zenodo 7153326 (ISLES-2022.zip)",
    ),
}


def get_spec(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name]


def _visible(p: Path) -> bool:
    """Skip AppleDouble ('._x') and hidden files shipped inside some archives."""
    return not any(part.startswith(".") for part in p.parts[-1:])


def _rel(p: Path, root: Path) -> str:
    return str(p.relative_to(root))


# --------------------------------------------------------------------------------------------------------------------
def _discover_brats(root: Path) -> List[Dict]:
    pat = re.compile(r"^(BraTS-GLI-(\d{5})-(\d{3}))-t1n\.nii(\.gz)?$")
    out = []
    for t1n in sorted(root.rglob("BraTS-GLI-*-t1n.nii*")):
        m = pat.match(t1n.name)
        if not m or not _visible(t1n):
            continue
        cid, d = m.group(1), t1n.parent
        ext = ".nii.gz" if t1n.name.endswith(".gz") else ".nii"
        files = {f: d / f"{cid}-{f}{ext}" for f in DATASETS["brats2024_gli"].families}
        seg = d / f"{cid}-seg{ext}"
        if not seg.exists():  # validation / test cases without labels are not part of the labelled pool
            continue
        out.append({"case_id": cid, "group_id": f"BraTS-GLI-{m.group(2)}",
                    "files": {f: _rel(p, root) for f, p in files.items() if p.exists()}, "channel": {},
                    "label": _rel(seg, root)})
    return out


def _discover_msd(root: Path) -> List[Dict]:
    spec = DATASETS["msd_task01"]
    ch = dict(spec.extra["channel"])  # type: ignore[arg-type]
    djs = [p for p in root.rglob("dataset.json") if _visible(p)]
    if djs:  # trust the shipped modality order only after checking it matches the documented one
        meta = json.loads(djs[0].read_text())
        mods = {int(k): str(v).lower() for k, v in meta.get("modality", {}).items()}
        expected = {0: "flair", 1: "t1w", 2: "t1gd", 3: "t2w"}
        if mods and mods != expected:
            raise ValueError(f"MSD dataset.json modality order {mods} differs from the documented {expected}")
    out = []
    for img in sorted(root.rglob("imagesTr/BRATS_*.nii.gz")):
        if not _visible(img):
            continue
        lab = img.parent.parent / "labelsTr" / img.name
        if not lab.exists():
            continue
        cid = img.name.split(".")[0]
        out.append({"case_id": cid, "group_id": cid, "files": {f: _rel(img, root) for f in spec.families},
                    "channel": dict(ch), "label": _rel(lab, root)})
    return out


def _discover_isles(root: Path) -> List[Dict]:
    pat = re.compile(r"^(sub-strokecase\d+)_(ses-\d+)_dwi\.nii(\.gz)?$")
    out = []
    for dwi in sorted(root.rglob("sub-strokecase*_dwi.nii*")):
        m = pat.match(dwi.name)
        if not m or not _visible(dwi):
            continue
        sub, ses = m.group(1), m.group(2)
        base = f"{sub}_{ses}"
        sess = dwi.parent.parent  # .../rawdata/sub/ses/{dwi,anat}
        cand = {"dwi": [dwi], "adc": sorted(dwi.parent.glob(f"{base}_adc.nii*")),
                "flair": sorted((sess / "anat").glob(f"{base}_FLAIR.nii*"))}
        # mask: derivatives/<sub>/<ses>/<base>_msk.nii.gz (search the whole tree, the derivatives root varies)
        msk = sorted(p for p in root.rglob(f"{base}_msk.nii*") if _visible(p))
        if not msk:
            continue
        out.append({"case_id": base, "group_id": sub,
                    "files": {f: _rel(v[0], root) for f, v in cand.items() if v and _visible(v[0])}, "channel": {},
                    "label": _rel(msk[0], root)})
    return out


_DISCOVER = {"brats2024_gli": _discover_brats, "msd_task01": _discover_msd, "isles2022": _discover_isles}


def discover_cases(name: str, root: str | Path) -> List[Dict]:
    """Labelled cases of dataset ``name`` under the extracted directory ``root`` (sorted by case id)."""
    get_spec(name)
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(_DISCOVER[name](root), key=lambda r: r["case_id"])


def load_manifest(path: str | Path) -> Dict:
    """Read a split manifest written by ``scripts/public_multimodal/make_splits.py``."""
    return json.loads(Path(path).read_text())


#: split roles: train = fit, calib = conformal quantiles / thresholds / drift reference (v2 manifests),
#: val = checkpoint selection only, test = reporting only
SPLIT_ROLES = ("train", "calib", "val", "test")


def split_cases(manifest: Mapping, split: Optional[str]) -> List[Dict]:
    """Case records of one split role (``train`` | ``calib`` | ``val`` | ``test``) or of all cases (``None``)."""
    cases = manifest["cases"]
    if split is None:
        return list(cases)
    if split not in SPLIT_ROLES:
        raise ValueError(f"unknown split {split!r}; roles are {SPLIT_ROLES}")
    if split not in manifest["splits"]:
        raise KeyError(f"manifest {manifest.get('dataset')}_{manifest.get('version')} has no {split!r} split "
                       f"(the calibration fold exists from the v2 manifests on)")
    ids = set(manifest["splits"][split])
    return [c for c in cases if c["case_id"] in ids]


def families_of(name: str) -> Sequence[str]:
    return get_spec(name).families
