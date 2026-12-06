"""Shared code of the figure of visual examples (Fig. 7 of the ACORN paper, real BraTS 2024 GLI test pairs): paths,
id-free printing, the private folder, the manifest and the pairs, the reference volumes, the change estimators on the
cube-root scale, the loader of the evaluation tables, the cached images, display helpers, fonts, the checks of
identifiers and dates, a PNG writer.

The pipeline of the figure: examples_select_v6.py (choose three test pairs from reference volumes only) ->
examples_predict_v6.sbatch / examples_predict_v6.py (ACORN-K segmentations of the six examinations, GPU job) ->
examples_selfcheck_v6.py --stage pre (checks; writes the change values of the three pairs) -> examples_render_v6.py
(the figure) -> examples_selfcheck_v6.py --stage final. Every script writes only into a private folder (mode 700)
outside the repository and prints no identifier of an examination.

Standard library and numpy at import; pandas and matplotlib are imported inside the functions that need them, so that
the prediction job and the analysis interpreter can both import this module. No scipy, no nibabel.

Facts relied on (paths in the repository):

* Manifest data/splits/public_multimodal/brats2024_gli_v2.json: ``{"cases": [{"case_id", "group_id", "split", ...}],
  "splits": {role: [case ids]}}``; a role's examinations in the order of ``cases`` (src/anvs/data/public_multimodal/
  specs.py, split_cases; kfam_dataset.py; results/analysis/kfam/analysis_k.py).
* Identifiers: patient ``BraTS-GLI-<5 digits>``, examination = patient + ``-<3 digits>`` time point (specs.py); time
  point = int of the part after the last '-'; patient = group_id.
* Pairs: examinations sorted by (patient, time point); consecutive time points of one patient; patients in sorted
  order, as in results/analysis/change_fusion/frozen/confirm_rule_c.py (role_structure).
* Reference volume = meta.json ``targets_ml`` of the cached examination; the evaluator writes it as ``vol_gt_ml``
  (src/anvs/evaluate_kfam.py; cache.py rounds it to 6 decimals). Regions WT = labels {1, 2, 3}, TC = {1, 3}, ET = {3}.
* Cache: ``<cache>/brats2024_gli/<exam>/{t1n,t1c,t2w,t2f}.npz`` (float16 ``image`` [Z,H,W], ``affine`` voxel
  (x, y, z) -> world mm), ``label.npz`` (uint8 ``class_map``, ``affine``), ``meta.json``, ``src_to_ref.json``
  (src/anvs/data/public_multimodal/cache.py); RAS reorientation, slice axis first; z-score over non-zero voxels,
  background 0; default root ``$ANVS_KFAM_CACHE``. Protocol coreg degrades nothing (protocols.py).
* Per-case table ``runs/<run>/eval_kfam/brats2024_gli_test_coreg_cases.csv`` (evaluate_kfam.py); rows of output
  ``fused``; duplicates over (run, role, protocol, item, subset, region): last kept; volume = 0 when
  ``vol_pred_ml <= 0`` or ``pred_empty == 1``, else ``vol_pred_ml``; a table is used when newer than the run's
  ckpt_best.pt and not in a STALE folder (as in confirm_rule_c.py).
* Estimators of a pair, direction ``full_first`` (A = earlier visit with every source, B = later visit, s_B = 1); MSE
  of a setting = mean over pairs per run, then mean over runs; weight = rule_C_parameters.json
  ["beta"]["cube"][region][direction], whose sha256 must equal the one recorded in FREEZE.json
  ["frozen_files"]["rule_C_parameters.json"]["sha256"] (as in confirm_rule_c.py).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
import sys
import traceback
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _excepthook(etype, value, tb):  # noqa: ANN001 - an uncaught exception prints its type only
    try:
        name = re.sub(r"[^A-Za-z_]", "_", getattr(etype, "__name__", "exception"))
        os.write(2, ("ERROR " + name + " (message withheld)\n").encode("ascii", "replace"))
    except BaseException:  # noqa: BLE001
        pass


sys.excepthook = _excepthook

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]          # paper/if_v6/figures/examples -> repository root

# ==================================================================================================================
# Constants of the selection and of the figure
# ==================================================================================================================
DATASET = "brats2024_gli"
FAMS = ("t1n", "t1c", "t2w", "t2f")
FULL = "t1n+t1c+t2w+t2f"                  # 'all four sources' (evaluator input_mode = '+'.join of the subset)
REDUCED = "t1n+t2w+t2f"                   # contrast-enhanced T1 withheld
WITHHELD = "t1c"
CONFIGS = (("full", FULL), ("reduced", REDUCED))
REGIONS = ("WT", "TC", "ET")
REGION_LABELS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}   # specs.py:40-42
REGION = "ET"                             # the region of the illustrated switch
DIRECTION = "full_first"                  # visit 1 complete, visit 2 without t1c
RUN_MAIN = "K_brats2024_gli_acorn_k"      # seed 2026, ckpt_best
METHOD = "acorn_k"
SEED_MAIN = 2026
N_PAIRS = 168                             # test pairs of BraTS 2024 GLI
N_PATIENTS = 102
ET_MIN_ML = 1.0                           # eligibility E1: reference ET volume at both visits
N_MIN = 30                                # fewest eligible pairs
P_NUMS = (1, 5, 9)                        # positions round(p/10 (n - 1)): 10, 50, 90 %
REL_TOL_CB = 1e-9                         # check C-b (examples_selfcheck_v6.py)
TOL_CA_ML = 0.001                         # check C-a ("within 0.001 mL")
TOL_FLOAT = 1e-9                          # floating slack on C-a: a difference of exactly one voxel (0.001 mL) passes
PIXEL_TOL_MM = 1e-3                       # square in-plane pixels; equal pixel size at the two visits of a pair
WINDOW_PCT = (0.5, 99.5)                  # grey-scale window per sequence (percentiles inside the brain mask)
SLOTS = (1, 2, 3)                         # the three pairs, in the order of the positions (10, 50, 90 %)
VISITS = (1, 2)
TRAIN_ROLE = "train"

# ==================================================================================================================
# Paths (the one place where paths are built)
# ==================================================================================================================
DEFAULT_PROJECT = Path(os.environ.get("ACORN_REPO", str(REPO_ROOT)))   # repository root (holds runs/, data/, src/)
DEFAULT_WORK = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))     # work root (caches, private folders)
DEFAULT_PRIVATE = DEFAULT_WORK / "ws" / "if_fig_examples"
DEFAULT_CACHE = DEFAULT_WORK / "public_data" / "cache_kfam"
DEFAULT_THUMBS = DEFAULT_WORK / "if_v6_assets" / "thumbs"


@dataclasses.dataclass(frozen=True)
class Roots:
    """Roots of every path the scripts read or write (defaults from $ACORN_REPO and $ACORN_WORK)."""

    root: Path = DEFAULT_PROJECT          # project root (--root)
    private: Path = DEFAULT_PRIVATE       # private folder (--private), mode 700
    cache: Path = DEFAULT_CACHE           # cache root (--cache); the data set is <cache>/brats2024_gli

    # ---- inputs (read only)
    @property
    def manifest(self) -> Path:
        return self.root / "data" / "splits" / "public_multimodal" / f"{DATASET}_v2.json"

    def exam_dir(self, exam: str) -> Path:
        return self.cache / DATASET / exam

    def run_dir(self, run: str) -> Path:
        return self.root / "runs" / run

    def table(self, run: str) -> Path:
        return self.run_dir(run) / "eval_kfam" / f"{DATASET}_test_coreg_cases.csv"

    @property
    def params(self) -> Path:
        return self.root / "results" / "analysis" / "change_fusion" / "frozen" / "rule_C_parameters.json"

    @property
    def freeze(self) -> Path:
        return self.root / "results" / "analysis" / "change_fusion" / "frozen" / "FREEZE.json"

    @property
    def cells(self) -> Path:
        return self.root / "results" / "analysis" / "change_fusion" / "confirmatory" / "cells_coreg_cube.csv"

    # ---- private folder (written)
    @property
    def select_dir(self) -> Path:
        return self.private / "select"

    @property
    def pred_dir(self) -> Path:
        return self.private / "pred"

    @property
    def checks_dir(self) -> Path:
        return self.private / "checks"

    @property
    def out_dir(self) -> Path:
        return self.private / "out"

    @property
    def logs_dir(self) -> Path:
        return self.private / "logs"

    @property
    def selection_json(self) -> Path:
        return self.select_dir / "selection.json"

    @property
    def exams_list(self) -> Path:
        return self.select_dir / "exams.txt"

    @property
    def salt_file(self) -> Path:
        return self.select_dir / "commit_salt.hex"

    def pred_file(self, slot: int, visit: int, config: str) -> Path:
        return self.pred_dir / f"pair{slot}_visit{visit}_{config}.npz"

    @property
    def pred_index(self) -> Path:
        return self.pred_dir / "PRED_INDEX.json"

    @property
    def pred_vols(self) -> Path:
        return self.pred_dir / "pred_vols.json"

    @property
    def readings(self) -> Path:
        return self.checks_dir / "readings.json"

    def checks_stamp(self, stage: str) -> Path:
        return self.checks_dir / f"CHECKS_{stage.upper()}.json"

    @property
    def fig_pdf(self) -> Path:
        return self.out_dir / "fig_examples_v6.pdf"

    @property
    def fig_png(self) -> Path:
        return self.out_dir / "fig_examples_v6.png"

    @property
    def fig_texts(self) -> Path:
        return self.out_dir / "figure_texts.json"

    def summary(self, name: str) -> Path:
        return self.logs_dir / f"{name}_SUMMARY.txt"

    def project_folders(self) -> List[Path]:
        return [self.root, REPO_ROOT]


def add_root_args(ap, thumbs: bool = False) -> None:
    ap.add_argument("--root", default=str(DEFAULT_PROJECT), help="project root (default: $ACORN_REPO or this repository)")
    ap.add_argument("--private", default=str(DEFAULT_PRIVATE), help="private folder (mode 700; default under $ACORN_WORK)")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="cache root (holds brats2024_gli/)")
    if thumbs:
        ap.add_argument("--out", default=str(DEFAULT_THUMBS), help="folder of the thumbnails")


def roots_from(a) -> Roots:
    return Roots(root=Path(a.root), private=Path(a.private), cache=Path(a.cache))


# ==================================================================================================================
# Id-free printing and error handling
# ==================================================================================================================
_ID_PATTERNS = [
    re.compile(r"brats[-_ ]?gli", re.IGNORECASE),                       # any BraTS GLI identifier or patient key
    re.compile(r"(?<![0-9A-Za-z])\d{5}-\d{3}(?![0-9A-Za-z])"),          # <patient number>-<time point>
]
_DATE_PATTERNS = [
    re.compile(r"(?<!\d)(19|20)\d{2}[-/.](0[1-9]|1[0-2])[-/.](0[1-9]|[12]\d|3[01])(?!\d)"),   # ISO-like dates
    re.compile(r"(?<!\d)(0?[1-9]|[12]\d|3[01])[/.](0?[1-9]|1[0-2])[/.](19|20)\d{2}(?!\d)"),    # day/month/year
    re.compile(r"(?<!\d)(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(19|20)\d{2}(?!\d)"),          # month/day/year
    re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? +\d{1,2},? +(19|20)\d{2}\b"),
    re.compile(r"\b\d{1,2} +(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* +(19|20)\d{2}\b"),
]
_FORBIDDEN: List[re.Pattern] = []        # the chosen identifiers and their patient keys, registered at run time
_FLOAT_RE = re.compile(r"\d\.\d")


def register_forbidden(ids: Iterable[str]) -> None:
    """Register identifiers (and their patient keys and patient numbers) that no printed line may contain."""
    for e in ids:
        e = str(e)
        toks = {e, e.rsplit("-", 1)[0]}
        m = re.search(r"(\d{5})-(\d{3})$", e)
        if m:
            toks.add(m.group(1) + "-" + m.group(2))
            toks.add(m.group(1))
        for t in toks:
            _FORBIDDEN.append(re.compile(r"(?<![0-9A-Za-z])" + re.escape(t) + r"(?![0-9A-Za-z])", re.IGNORECASE))


def find_identifier(text: str) -> bool:
    return any(p.search(text) for p in _ID_PATTERNS) or any(p.search(text) for p in _FORBIDDEN)


def find_date(text: str) -> bool:
    return any(p.search(text) for p in _DATE_PATTERNS)


class PrivacyError(RuntimeError):
    """Raised by ``emit`` instead of printing something that could identify an examination."""


class Stop(RuntimeError):
    """A check failed; ``label`` is a fixed, id-free text."""

    def __init__(self, label: str):
        super().__init__("stop")
        self.label = label


class Refuse(RuntimeError):
    """The script refuses to run; ``label`` is a fixed, id-free text."""

    def __init__(self, label: str):
        super().__init__("refuse")
        self.label = label


class Lit(str):
    """A fixed text of the code (a label or a version string); printed as it is, still scanned for identifiers."""


class Agg(float):
    """A float that may be printed: an aggregate (largest difference over several values) or a constant."""

    def __new__(cls, value: float, fmt: str = ".3g"):
        obj = super().__new__(cls, float(value))
        obj.fmt = fmt
        return obj


_LOG: List[str] = []


def emit(template: str, *, err: bool = False, **fields: Any) -> str:
    """The one function that prints. Field values: int, bool, Agg, Lit or a short str without a fraction or a path.
    Any other float is refused; so is a line that holds an identifier pattern, a registered identifier or a date."""
    vals: Dict[str, str] = {}
    for k, v in fields.items():
        if isinstance(v, Agg):
            vals[k] = format(float(v), v.fmt)
        elif isinstance(v, (bool, np.bool_)):
            vals[k] = "yes" if bool(v) else "no"
        elif isinstance(v, (int, np.integer)):
            vals[k] = str(int(v))
        elif isinstance(v, Lit):
            vals[k] = str(v)
        elif isinstance(v, str):
            if _FLOAT_RE.search(v) or "/" in v or "\\" in v:
                raise PrivacyError("string field")
            vals[k] = v
        else:
            raise PrivacyError("field type")
    msg = template.format(**vals)
    if find_identifier(msg) or find_date(msg):
        raise PrivacyError("identifier or date")
    _LOG.append(msg)
    print(msg, file=sys.stderr if err else sys.stdout, flush=True)
    return msg


def log_lines() -> List[str]:
    return list(_LOG)


def reset_log() -> None:
    _LOG.clear()


def _showwarning(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001
    try:
        emit("warning {cat} at {f}:{n}", err=True, cat=re.sub(r"[^A-Za-z_]", "_", category.__name__),
             f=re.sub(r"[^A-Za-z_]", "_", Path(str(filename)).stem), n=int(lineno))
    except BaseException:  # noqa: BLE001
        pass


def safe_type_name(e: BaseException) -> str:
    return re.sub(r"[^A-Za-z_]", "_", type(e).__name__)


def run_main(fn, argv: Optional[Sequence[str]]) -> int:
    """Run an entry point; stops (exit 2), refusals (exit 3) and errors (exit 1) are reported without any message."""
    warnings.showwarning = _showwarning
    try:
        rc = fn(argv)
        return 0 if rc is None else int(rc)
    except Stop as s:
        try:
            emit("STOP: {label}", err=True, label=Lit(s.label))
        except BaseException:  # noqa: BLE001
            os.write(2, b"STOP (label withheld)\n")
        return 2
    except Refuse as r:
        try:
            emit("REFUSED: {label}", err=True, label=Lit(r.label))
        except BaseException:  # noqa: BLE001
            os.write(2, b"REFUSED (label withheld)\n")
        return 3
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1
    except BaseException as e:  # noqa: BLE001 - type and frames only, never the message
        try:
            emit("ERROR {etype}", err=True, etype=safe_type_name(e))
            for fr in traceback.extract_tb(e.__traceback__):
                emit("  at {f}:{n} in {fn}", err=True, f=re.sub(r"[^A-Za-z_]", "_", Path(fr.filename).stem),
                     n=int(fr.lineno or 0), fn=re.sub(r"[^A-Za-z_<>]", "_", str(fr.name)))
        except BaseException:  # noqa: BLE001
            os.write(2, b"ERROR (frames withheld)\n")
        return 1


def set_process_limits() -> None:
    """Thread limits, private umask, no byte code; matplotlib's cache in an own folder under the temporary folder
    (network file systems can be slow)."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "2")
    sys.dont_write_bytecode = True
    os.umask(0o077)
    if "MPLCONFIGDIR" not in os.environ:
        import tempfile
        d = Path(tempfile.gettempdir()) / f"an_if6_mpl_{os.getuid() if hasattr(os, 'getuid') else 0}"
        d.mkdir(mode=0o700, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(d)


def write_summary(roots: Roots, name: str, header: Optional[str] = None, append: bool = False) -> None:
    """Write the lines printed so far (all id-free) to logs/<name>_SUMMARY.txt in the private folder."""
    lines = ([header] if header else []) + log_lines()
    txt = "\n".join(lines) + "\n"
    p = roots.summary(name)
    if append and p.is_file() and not p.is_symlink():
        txt = p.read_text(encoding="utf-8") + txt
    write_private(roots, p, txt)


# ==================================================================================================================
# Private folder (mode 700; never inside the project; never through a symbolic link)
# ==================================================================================================================
SUBDIRS = ("select", "pred", "checks", "out", "logs")


def _inside(child: Path, parent: Path) -> bool:
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except (ValueError, OSError):
        return False


def check_private(roots: Roots, create: bool) -> None:
    p = roots.private
    for f in roots.project_folders():
        if f.exists() and _inside(p, f):
            raise Refuse("the private folder lies inside a project folder")
    if "runs" in p.resolve().parts:
        raise Refuse("the private folder lies inside a runs folder")
    if not p.exists():
        if not create:
            raise Refuse("the private folder does not exist (run the selection first)")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.mkdir(mode=0o700)
        os.chmod(p, 0o700)
    for d in [p] + [p / s for s in SUBDIRS]:
        if not d.exists():
            if not create:
                raise Refuse("a sub-folder of the private folder is missing")
            d.mkdir(mode=0o700)
            os.chmod(d, 0o700)
        if d.is_symlink():
            raise Refuse("the private folder or a sub-folder is a symbolic link")
        st = d.stat()
        if not stat.S_ISDIR(st.st_mode):
            raise Refuse("the private folder or a sub-folder is not a folder")
        if stat.S_IMODE(st.st_mode) != 0o700:
            raise Refuse("the private folder or a sub-folder does not have mode 700")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise Refuse("the private folder is not owned by this account")


def open_private_new(roots: Roots, tmp: Path):
    """A new file (mode 600) in the private folder, never through a symbolic link (O_EXCL | O_NOFOLLOW)."""
    if tmp.is_symlink():
        raise Refuse("a symbolic link in the private folder")
    if not _inside(tmp.parent, roots.private):
        raise Refuse("a write outside the private folder was attempted")
    if tmp.exists():
        if not tmp.is_file():
            raise Refuse("a leftover entry in the private folder is not a regular file")
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    return os.fdopen(fd, "wb")


def replace_private(roots: Roots, tmp: Path, path: Path) -> None:
    if not _inside(path.parent, roots.private) or path.parent.resolve() != tmp.parent.resolve():
        raise Refuse("a write outside the private folder was attempted")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise Refuse("a final name in the private folder is not a regular file")
    os.replace(tmp, path)


def write_private(roots: Roots, path: Path, data) -> None:
    """Atomic write inside the private folder only."""
    if not _inside(path.parent, roots.private):
        raise Refuse("a write outside the private folder was attempted")
    tmp = path.with_name(path.name + ".tmp")
    b = data.encode("utf-8") if isinstance(data, str) else data
    with open_private_new(roots, tmp) as fh:
        fh.write(b)
    replace_private(roots, tmp, path)


def read_private_json(roots: Roots, path: Path) -> Any:
    if path.is_symlink() or not path.is_file() or not _inside(path, roots.private):
        raise Refuse("a private file is missing or a symbolic link")
    return json.loads(path.read_text(encoding="utf-8"))


# ==================================================================================================================
# Small helpers
# ==================================================================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


SALT_BYTES = 32


def salted_hash(ids: Sequence[str], salt: bytes) -> str:
    return hashlib.sha256(bytes(salt) + b"\n" + "\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def time_point(case_id: str) -> int:
    """``str.rsplit('-', n=1)[1]`` as an integer (as in confirm_rule_c.py)."""
    return int(str(case_id).rsplit("-", 1)[1])


def positions(n: int) -> Tuple[List[int], List[int], List[bool]]:
    """Positions of the three pairs. Returns (written formula floor((p (n - 1) + 5) / 10) for p = 1, 5, 9; Python's round of the
    exact fraction p (n - 1) / 10 (half to even); whether the two agree). They differ only when p (n - 1) / 10 lies
    exactly halfway between two integers and the lower one is even."""
    form, pyr, agree = [], [], []
    for p in P_NUMS:
        a = (p * (n - 1) + 5) // 10
        b = round(Fraction(p * (n - 1), 10))
        form.append(int(a))
        pyr.append(int(b))
        agree.append(int(a) == int(b))
    return form, pyr, agree


# ==================================================================================================================
# Manifest, pairs, reference volumes
# ==================================================================================================================
def load_manifest(roots: Roots) -> Dict[str, Any]:
    with open(roots.manifest, "r", encoding="utf-8") as fh:
        man = json.load(fh)
    if man.get("dataset") not in (None, DATASET) or "cases" not in man or "splits" not in man:
        raise Stop("the split manifest does not have the expected form")
    return man


def role_ids(man: Dict[str, Any], role: str) -> Tuple[List[str], Dict[str, str]]:
    """Examinations of one role in the manifest's case order, and {examination: patient} (as specs.split_cases)."""
    want = set(man["splits"].get(role) or ())
    ids, group = [], {}
    for c in man["cases"]:
        cid = str(c["case_id"])
        if cid in want:
            if cid in group:
                raise Stop("the split manifest repeats an examination")
            if c.get("split") is not None and c["split"] != role:
                raise Stop("the split manifest disagrees with itself on a role")
            ids.append(cid)
            group[cid] = str(c["group_id"])
    if len(ids) != len(want):
        raise Stop("a listed examination of the role has no case record in the manifest")
    return ids, group


def form_pairs(ids: Sequence[str], group: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """(earlier, later, patient) of consecutive time points of one patient, patients in sorted order (as in
    confirm_rule_c.py)."""
    by: Dict[str, List[str]] = {}
    for c in ids:
        by.setdefault(group[c], []).append(c)
    out = []
    for g in sorted(by):
        seq = sorted(by[g], key=time_point)
        tps = [time_point(c) for c in seq]
        if len(set(tps)) != len(tps):
            raise Stop("two examinations of one patient share a time point")
        out.extend((a, b, g) for a, b in zip(seq[:-1], seq[1:]))
    return out


def test_pairs(roots: Roots) -> Tuple[List[str], Dict[str, str], List[Tuple[str, str, str]]]:
    man = load_manifest(roots)
    ids, group = role_ids(man, "test")
    pairs = form_pairs(ids, group)
    n_pat = len({g for _, _, g in pairs})
    if len(pairs) != N_PAIRS or n_pat != N_PATIENTS:
        raise Stop("the pool is not 168 pairs of 102 patients")
    return ids, group, pairs


def train_first_pair(roots: Roots) -> Tuple[str, str]:
    """The pair of the schematic thumbnails: the first patient of the TRAINING role in the manifest's order (order of first
    appearance in ``cases``) that has two consecutive examinations; its two earliest time points."""
    man = load_manifest(roots)
    ids, group = role_ids(man, TRAIN_ROLE)
    order: List[str] = []
    by: Dict[str, List[str]] = {}
    for c in ids:
        g = group[c]
        if g not in by:
            order.append(g)
        by.setdefault(g, []).append(c)
    for g in order:
        seq = sorted(by[g], key=time_point)
        if len(seq) >= 2:
            if time_point(seq[0]) == time_point(seq[1]):
                raise Stop("two examinations of one patient share a time point")
            return seq[0], seq[1]
    raise Stop("no patient of the training role has two examinations")


def read_meta(roots: Roots, exam: str) -> Dict[str, Any]:
    p = roots.exam_dir(exam) / "meta.json"
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_volume(meta: Dict[str, Any], region: str = REGION) -> float:
    t = meta.get("targets_ml") or {}
    if region not in t:
        raise Stop("a cached examination has no reference volume of the region")
    v = float(t[region])
    if not math.isfinite(v) or v < 0:
        raise Stop("a reference volume is not a non-negative number")
    return v


# ==================================================================================================================
# Estimators (cube-root scale, direction full_first), as in confirm_rule_c.py
# ==================================================================================================================
def cube(v) -> np.ndarray:
    return np.cbrt(np.asarray(v, float))


def reading_volume(vol_pred_ml, pred_empty) -> np.ndarray:
    """0 for an empty prediction, else the predicted volume (as in confirm_rule_c.py)."""
    v = np.asarray(vol_pred_ml, float)
    pe = np.asarray(pred_empty, float)
    return np.where((v <= 0) | (pe == 1), 0.0, v)


def change_values(Y1, Y2, VT1, VT2, Vc1, Vc2, beta: float) -> Dict[str, np.ndarray]:
    """The five change values of a pair (or of arrays of pairs); visit 1 = A (complete), visit 2 = B (reduced)."""
    mT1, mT2, mc1, mc2 = cube(VT1), cube(VT2), cube(Vc1), cube(Vc2)
    RA = mT1 - mc1                          # revision observed at the complete visit
    meet = mc2 - mc1
    return {"reference": cube(Y2) - cube(Y1),
            "complete": mT2 - mT1,                 # complete-source change
            "as_acquired": meet - RA,              # as-acquired: visit 1 all four, visit 2 without t1c
            "common_subset": meet,                 # common-subset: both visits without t1c
            "acorn": meet - float(beta) * RA}      # ACORN with the fitted weight


ESTIMATOR_CELL = {"complete": "mse_ff", "as_acquired": "mse_naive", "common_subset": "mse_meet", "acorn": "mse_W"}


def frozen_beta(roots: Roots) -> float:
    """ACORN's weight beta for ET, direction full_first, cube root, after checking that the parameter file matches the
    sha256 recorded in FREEZE.json (as confirm_rule_c.py does)."""
    if not roots.params.is_file() or not roots.freeze.is_file():
        raise Stop("the parameter file or FREEZE.json is missing")
    fz = json.loads(roots.freeze.read_text(encoding="utf-8"))
    want = ((fz.get("frozen_files") or {}).get("rule_C_parameters.json") or {}).get("sha256")
    if not want or sha256_file(roots.params) != want:
        raise Stop("rule_C_parameters.json does not match the sha256 recorded in FREEZE.json")
    P = json.loads(roots.params.read_text(encoding="utf-8"))
    try:
        b = float(P["beta"]["cube"][REGION][DIRECTION])
    except (KeyError, TypeError, ValueError):
        raise Stop("ACORN's weight for ET, visit with every source first, is missing") from None
    if not (0.0 <= b <= 1.0):
        raise Stop("ACORN's weight is outside [0, 1]")
    return b


# ==================================================================================================================
# Evaluation tables (as results/analysis/kfam/analysis_k.py and confirm_rule_c.py read them)
# ==================================================================================================================
TABLE_COLS = ["exp_id", "seed", "dataset", "split", "protocol", "condition_k", "case_id", "group_id", "input_mode",
              "output", "region", "pred_empty", "vol_gt_ml", "vol_pred_ml"]


def method_of(run: str) -> str:
    m = re.sub(rf"^K_{re.escape(DATASET)}_", "", str(run))
    return re.sub(r"_s\d+$", "", m)


def acorn_runs(roots: Roots) -> List[str]:
    """Run folders of the method acorn_k that hold a usable coreg test-role table (as in confirm_rule_c.py)."""
    out = []
    runs = roots.root / "runs"
    for d in sorted(runs.glob(f"K_{DATASET}_{METHOD}*")):
        if method_of(d.name) != METHOD:
            continue
        t = roots.table(d.name)
        ck = d / "ckpt_best.pt"
        if "STALE" in t.parent.name or not t.is_file() or not ck.is_file():
            continue
        if os.path.getmtime(t) > os.path.getmtime(ck):
            out.append(d.name)
    return out


def load_table(path: Path):
    """Rows of output 'fused' of one per-case table, with the columns the analysis uses; the analysed volume 'V'."""
    import pandas as pd

    hdr = pd.read_csv(path, nrows=0).columns.tolist()
    miss = [c for c in TABLE_COLS if c not in hdr]
    if miss:
        raise Stop("an evaluation table lacks a column the analysis uses")
    d = pd.read_csv(path, usecols=TABLE_COLS, low_memory=False)
    for c in ("case_id", "group_id", "input_mode", "region", "split", "exp_id", "dataset", "output", "protocol"):
        d[c] = d[c].astype(str)
    if set(d["split"].unique()) != {"test"} or set(d["protocol"].unique()) != {"coreg"} or \
            set(d["dataset"].unique()) != {DATASET}:
        raise Stop("an evaluation table is not of the test role, protocol coreg, BraTS 2024 GLI")
    d = d[d["output"] == "fused"].copy()
    d["seed"] = pd.to_numeric(d["seed"], errors="coerce").fillna(-1).astype(int)
    for c in ("pred_empty", "vol_gt_ml", "vol_pred_ml"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ck = pd.to_numeric(d["condition_k"], errors="coerce")
    d["item"] = d["case_id"] + "#" + ck.map(lambda v: "" if pd.isna(v) else str(int(v)))
    key = ["exp_id", "item", "input_mode", "region"]
    n_dup = int(d.duplicated(key, keep="last").sum())
    d = d[~d.duplicated(key, keep="last")].copy()
    d["V"] = reading_volume(d["vol_pred_ml"].to_numpy(float), d["pred_empty"].to_numpy(float))
    d.attrs["n_duplicates_dropped"] = n_dup
    return d


# ==================================================================================================================
# Cached images (npz written by cache.py; read with numpy only)
# ==================================================================================================================
def load_npz_keys(path: Path, keys: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in keys:
            if k not in z.files:
                raise Stop("a cached file lacks a member")
            a = z[k]
            out[k] = str(a) if (a.dtype.kind == "U" and a.ndim == 0) else np.array(a)
    return out


def load_exam(roots: Roots, exam: str) -> Dict[str, Any]:
    """The four sequences (float32 [Z,H,W]), the class map and the affine of one cached examination; every file the
    prediction reads as well (meta.json, src_to_ref.json)."""
    d = roots.exam_dir(exam)
    out: Dict[str, Any] = {"images": {}}
    lab = load_npz_keys(d / "label.npz", ("class_map", "affine"))
    out["class_map"] = lab["class_map"].astype(np.uint8)
    out["affine"] = np.asarray(lab["affine"], np.float64)
    if out["class_map"].ndim != 3:
        raise Stop("a cached label map is not three-dimensional")
    for f in FAMS:
        z = load_npz_keys(d / f"{f}.npz", ("image", "affine"))
        img = np.asarray(z["image"], np.float32)
        if img.shape != out["class_map"].shape or not np.allclose(z["affine"], out["affine"], atol=1e-3):
            raise Stop("a sequence is not on the reference grid (protocol coreg needs one grid)")
        if not np.all(np.isfinite(img)):
            raise Stop("a cached image holds a non-finite value")
        out["images"][f] = img
    out["meta"] = read_meta(roots, exam)
    with open(d / "src_to_ref.json", "r", encoding="utf-8") as fh:
        json.load(fh)
    return out


def exam_drawable(roots: Roots, exam: str) -> Optional[float]:
    """'Cannot be drawn for a technical reason that involves no model output': every file needed to
    draw the examination can be read, and the display can use what it read -- the grid is axial (RAS, axis-aligned)
    with square in-plane pixels, the brain mask is not empty and the reference whole tumour is not empty. These are
    the render-time stops of examples_render_v6.prepare_pair that depend on the examination alone, so that none of
    them can first fire after the prediction job. Returns the in-plane pixel size (mm), or None if it cannot be drawn.
    """
    try:
        ex = load_exam(roots, exam)
        px = display_pixel_mm(ex["affine"])
        largest_section(ex["class_map"], "WT")
        if not brain_mask(ex["images"]).any():
            return None
        return px
    except Exception:  # noqa: BLE001 - any failure to read or to use the grid is 'cannot be drawn'
        return None


def pair_drawable(roots: Roots, exam1: str, exam2: str) -> bool:
    """Both examinations can be drawn, at the same in-plane pixel size (the figure draws one square crop of one side in
    mm and one scale bar per pair: examples_render_v6.prepare_pair)."""
    p1 = exam_drawable(roots, exam1)
    if p1 is None:
        return False
    p2 = exam_drawable(roots, exam2)
    return p2 is not None and abs(p1 - p2) <= PIXEL_TOL_MM


def region_mask(class_map: np.ndarray, region: str) -> np.ndarray:
    return np.isin(class_map, np.asarray(REGION_LABELS[region], dtype=class_map.dtype))


def nested_from_labels(class_map: np.ndarray) -> np.ndarray:
    """0 background, 1 WT only, 2 TC not ET, 3 ET (label 4, resection cavity, is not a tumour region: 0)."""
    out = np.zeros(class_map.shape, np.uint8)
    for k, r in ((1, "WT"), (2, "TC"), (3, "ET")):
        out[region_mask(class_map, r)] = k
    return out


def nested_from_masks(masks: Dict[str, np.ndarray]) -> np.ndarray:
    """The same categories from three predicted region masks (ET drawn over TC over WT)."""
    out = np.zeros(np.asarray(masks["WT"]).shape, np.uint8)
    for k, r in ((1, "WT"), (2, "TC"), (3, "ET")):
        out[np.asarray(masks[r]) > 0] = k
    return out


def voxel_ml_of(spacing: Sequence[float]) -> float:
    """As src/anvs/evaluate_kfam.py (_voxel_ml): z * y * x / 1000 with the spacing (x, y, z) of the reference grid."""
    sp = [float(v) for v in spacing][:3]
    z, y, x = sp[2], sp[1], sp[0]
    return z * y * x / 1000.0


# ==================================================================================================================
# Display helpers (radiological convention: patient's right on the viewer's left, anterior up)
# ==================================================================================================================
def axial_check(affine: np.ndarray) -> Tuple[float, float]:
    """The cached grid must be axis-aligned with i ~ x (R), j ~ y (A), k ~ z (S) (cache.py); returns the in-plane
    pixel sizes (mm) along columns (x) and rows (y)."""
    A = np.asarray(affine, np.float64)[:3, :3]
    sp = np.sqrt((A ** 2).sum(0))
    D = np.abs(A) / sp
    if not (D[0, 0] > 0.99 and D[1, 1] > 0.99 and D[2, 2] > 0.99):
        raise Stop("a cached grid is not aligned with the RAS axes (display needs an axial grid)")
    return float(sp[0]), float(sp[1])


def display_pixel_mm(affine: np.ndarray) -> float:
    """axial_check, then square in-plane pixels (NaN fails); returns the in-plane pixel size (mm)."""
    px, py = axial_check(affine)
    if not (px > 0 and abs(px - py) <= PIXEL_TOL_MM):
        raise Stop("the in-plane pixels of a cached grid are not square")
    return px


def to_display(a2d: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """[H(j), W(i)] section -> display array: rows top = anterior, columns left = patient's right."""
    A = np.asarray(affine, np.float64)
    out = a2d
    if A[1, 1] > 0:
        out = out[::-1, :]
    if A[0, 0] > 0:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def largest_section(class_map: np.ndarray, region: str = "WT") -> int:
    """Axial section (k of [Z,H,W]) with the largest reference area of the region; the lowest k among ties."""
    area = region_mask(class_map, region).reshape(class_map.shape[0], -1).sum(1)
    if int(area.max()) == 0:
        raise Stop("an examination to draw has no reference whole tumour")
    return int(np.argmax(area))


def brain_mask(images: Dict[str, np.ndarray]) -> np.ndarray:
    """Brain = non-zero in any of the four sequences (z-scored, background 0: cache.py)."""
    m = np.zeros(next(iter(images.values())).shape, bool)
    for a in images.values():
        m |= a != 0
    return m


def window(img: np.ndarray, brain: np.ndarray) -> Tuple[float, float]:
    """Grey-scale window of one image: percentiles WINDOW_PCT of its voxels inside the brain mask."""
    v = img[brain]
    if v.size == 0:
        raise Stop("an image has no voxel inside the brain mask")
    lo, hi = np.percentile(v, WINDOW_PCT)
    if not hi > lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def bbox2d(m: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """(row0, row1, col0, col1) inclusive bounds of a 2D mask, or None when empty."""
    r = np.flatnonzero(m.any(1))
    c = np.flatnonzero(m.any(0))
    if r.size == 0:
        return None
    return int(r[0]), int(r[-1]), int(c[0]), int(c[-1])


def crop_square(a: np.ndarray, cy: float, cx: float, side_px: int, fill) -> np.ndarray:
    """Square crop of side ``side_px`` centred at (cy, cx) (pixel centres); outside the array = ``fill``."""
    H, W = a.shape
    y0 = int(round(cy - (side_px - 1) / 2.0))
    x0 = int(round(cx - (side_px - 1) / 2.0))
    out = np.full((side_px, side_px), fill, dtype=a.dtype)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + side_px, H), min(x0 + side_px, W)
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def resize(a: np.ndarray, n: int, order: int) -> np.ndarray:
    """Resample a square 2D array to n x n pixels (pixel centres kept; numpy only): order 0 nearest, 1 bilinear."""
    m = a.shape[0]
    c = (np.arange(n) + 0.5) * m / n - 0.5
    if order == 0:
        idx = np.clip(np.floor(c + 0.5).astype(int), 0, m - 1)
        return np.asarray(a)[np.ix_(idx, idx)]
    c = np.clip(c, 0.0, m - 1.0)
    i0 = np.floor(c).astype(int)
    i1 = np.minimum(i0 + 1, m - 1)
    w = (c - i0).astype(np.float64)
    a = np.asarray(a, np.float64)
    rows = a[i0, :] * (1 - w)[:, None] + a[i1, :] * w[:, None]
    return rows[:, i0] * (1 - w)[None, :] + rows[:, i1] * w[None, :]


# ==================================================================================================================
# Fonts: Times New Roman, else Liberation Serif, Nimbus Roman, TeX Gyre Termes (as paper/if_v6/figures/src/v6style.py)
# ==================================================================================================================
FONT_FAMILIES = ("Times New Roman", "Liberation Serif", "Nimbus Roman", "Nimbus Roman No9 L", "TeX Gyre Termes")
FONT_GLOBS = ("/System/Library/Fonts/Supplemental/Times New Roman*.ttf",
              "/Library/Fonts/Times New Roman*.ttf",
              "/usr/share/fonts/msttcore*/times*.ttf",
              "/usr/share/fonts/liberation/LiberationSerif-*.ttf",
              "/usr/share/fonts/liberation-serif/LiberationSerif-*.ttf",
              "/usr/share/fonts/truetype/liberation*/LiberationSerif-*.ttf",
              "/usr/share/fonts/urw-base35/NimbusRoman-*.otf",
              "/usr/share/fonts/opentype/urw-base35/NimbusRoman-*.otf",
              "/usr/share/fonts/opentype/tex-gyre/texgyretermes-*.otf") + (
    # a TeX Live installation named by ACORN_FONT_DIR
    (os.path.join(os.environ["ACORN_FONT_DIR"], "texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"),)
    if os.environ.get("ACORN_FONT_DIR", "") else ())
FONT_FILE_OK = re.compile(r"Times|Liberation|Nimbus|TeXGyreTermes|texgyretermes|STIX", re.I)


def setup_fonts() -> Tuple[str, str]:
    """Register the font files found and set the serif family to the first available of FONT_FAMILIES, with the
    rcParams of the paper's figures. Returns (family, file name of the regular face)."""
    import glob

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager as fm

    for g in FONT_GLOBS:
        for p in sorted(glob.glob(g)):
            try:
                fm.fontManager.addfont(p)
            except Exception:  # noqa: BLE001 - an unreadable font file is skipped
                pass
    names = {f.name for f in fm.fontManager.ttflist}
    family = next((f for f in FONT_FAMILIES if f in names), None)
    if family is None:
        raise Stop("no Times-like serif font is available (Times New Roman, Liberation Serif, Nimbus Roman, TeX Gyre "
                   "Termes)")
    path = fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
    if not FONT_FILE_OK.search(Path(path).name):
        raise Stop("the serif family resolves to a face outside the list")
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": [family] + [f for f in FONT_FAMILIES if f != family],
        "mathtext.fontset": "stix", "pdf.fonttype": 42 if path.lower().endswith(".ttf") else 3, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.unicode_minus": True, "lines.scale_dashes": False, "font.size": 7.0,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "none", "axes.linewidth": 0.6,
        "xtick.direction": "in", "xtick.major.size": 2.5, "xtick.major.width": 0.6, "xtick.major.pad": 2.0,
        "ytick.direction": "in", "ytick.major.size": 2.5, "ytick.major.width": 0.6, "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0, "lines.solid_capstyle": "butt", "pdf.compression": 6, "path.simplify": False,
        "image.interpolation": "none"})
    return family, Path(path).name


# ==================================================================================================================
# Check C-c helpers (identifiers, dates; file names, logs, figure)
# ==================================================================================================================
def scan_text(text: str) -> Tuple[int, int]:
    """(number of lines with an identifier pattern or a registered identifier, number of lines with a date)."""
    n_id = n_date = 0
    for line in text.splitlines():
        if find_identifier(line):
            n_id += 1
        if find_date(line):
            n_date += 1
    return n_id, n_date


def png_text_chunks(path: Path) -> List[str]:
    """Keys and values of the tEXt / iTXt / zTXt chunks of a PNG file."""
    import struct
    import zlib

    out: List[str] = []
    b = path.read_bytes()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise Stop("a figure file is not a PNG")
    i = 8
    while i + 8 <= len(b):
        n, typ = struct.unpack(">I4s", b[i:i + 8])
        data = b[i + 8:i + 8 + n]
        if typ == b"tEXt":
            out.append(data.replace(b"\x00", b" ").decode("latin-1"))
        elif typ == b"zTXt":
            k, _, rest = data.partition(b"\x00")
            out.append(k.decode("latin-1") + " " + zlib.decompress(rest[1:]).decode("latin-1", "replace"))
        elif typ == b"iTXt":
            out.append(data.replace(b"\x00", b" ").decode("utf-8", "replace"))
        i += 12 + n
    return out


def pdf_info_strings(path: Path) -> List[str]:
    """Literal strings of the PDF's document information as text."""
    b = path.read_bytes()
    return [m.decode("latin-1") for m in re.findall(rb"/(?:Title|Author|Subject|Keywords|Creator|Producer|CreationDate|"
                                                     rb"ModDate)\s*\(([^)]*)\)", b)]


# ==================================================================================================================
# A small PNG writer (8-bit grey or RGB), standard library only
# ==================================================================================================================
def png_bytes(arr: np.ndarray) -> bytes:
    import struct
    import zlib

    a = np.ascontiguousarray(arr)
    if a.dtype != np.uint8:
        raise ValueError("uint8 only")
    if a.ndim == 2:
        h, w = a.shape
        ctype, rows = 0, a
    elif a.ndim == 3 and a.shape[2] == 3:
        h, w = a.shape[:2]
        ctype, rows = 2, a.reshape(h, w * 3)
    else:
        raise ValueError("grey or RGB only")
    raw = b"".join(b"\x00" + rows[r].tobytes() for r in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
