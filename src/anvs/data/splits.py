"""Seeded split generation for the public two-series cohorts. Splits are written once and never changed.

    python -m anvs.data.splits public_v3          # -> data/splits/public_v3.json (default public split; v2 + pub_calib)
    python -m anvs.data.splits public_v2          # -> data/splits/public_v2.json (subject_key based; superseded by v3)
    python -m anvs.data.splits public             # -> data/splits/public_v1.json (deprecated)
    python -m anvs.data.splits check              # regenerate in memory and compare with the files on disk

public_v1 (seed 2026): patient-level 50/50 per cohort into pub_train / pub_test, done separately for patients with and
without any mask so that labelled patients are balanced too. A patient id that occurs in more than one cohort is
assigned once and keeps the same side everywhere. Cohorts are processed in a fixed order (``PUBLIC_ORDER``); cohorts
already present in public_v1.json are frozen and newly available cohorts are added without changing them. public_v1
can place duplicated scans of one person on both sides and is deprecated.

public_v2 (seed 2026): same 50/50 rule, but the unit is the harmonised person identity ``subject_key`` of
``<PROC_ROOT>/manifest_public.csv`` instead of ``patient_id``, so persons shared between cohorts and cross-subject
duplicate groups sit on one side. Scans listed in ``EXCLUDED_PUBLIC_V2`` and the duplicated sessions in
``SECOND_ANNOTATION_V2`` are removed from every case list; file-level exclusions are listed as excluded files.
``shared_acquisitions`` lists identical acquisitions present in two cohorts so pooled metrics can be de-duplicated.

public_v3 (seed 2026, the default public split): public_v2 with a held-out calibration subset ``pub_calib`` carved out
of ``pub_train`` for the split-conformal volume intervals. Per cohort (order ``PUBLIC_ORDER``) ``n_calib = max(12,
round_half_up(0.15 x n_pub_train_subjects))`` pub_train subject_keys move to ``pub_calib``: subjects already decided in
an earlier cohort keep that decision and count towards the target; the remaining pub_train subject keys are sorted and
permuted with ``numpy.random.RandomState(2026)`` (a fresh generator per cohort) and the first ``n_calib - n_pre_calib``
become pub_calib. All sessions of a subject (every patient id / time point) move together. ``pub_test`` (patient ids,
subjects, cases) is copied verbatim from public_v2; exclusions, second annotations and shared acquisitions are
unchanged. pub_calib is never used for training (``VSDataset`` maps ``train`` -> pub_train and ``calib`` -> pub_calib).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .common import (PROC_ROOT, PUBLIC_COHORTS, SPLITS_ROOT, cohort_id, log_event, utc_now,
                     write_json_atomic)

SEED = 2026
PUBLIC_SPLIT = SPLITS_ROOT / "public_v1.json"          # deprecated (leaks duplicates across sides)
PUBLIC_SPLIT_V2 = SPLITS_ROOT / "public_v2.json"
PUBLIC_SPLIT_V3 = SPLITS_ROOT / "public_v3.json"
DEFAULT_PUBLIC_SPLIT = "public_v3"                       # the split every public-cohort consumer uses by default
#: public_v3: fraction / minimum number of pub_train subjects per cohort moved to pub_calib
CALIB_FRAC = 0.15
CALIB_MIN = 12
PUBLIC_SIDES_V3 = ("pub_train", "pub_calib", "pub_test")
MANIFEST_PUBLIC = PROC_ROOT / "manifest_public.csv"
DUPLICATES_CSV = PROC_ROOT / "duplicate_images.csv"
#: public_v2 exclusions (from the data quality review of the public cohorts). scope 'case' = the whole
#: session (all sequences) leaves every case list; scope 'file' = one series file only (the session stays).
EXCLUDED_PUBLIC_V2: List[Dict[str, str]] = [
    *[{"cohort": "ucsd", "case_id": c, "scope": "case", "reason": "bit-identical scan of another subject; "
       "unresolved"} for c in ("VS_0168_tp2", "VS_0168_tp3", "VS_0169_tp2", "VS_0169_tp3",
                                             "VS_0096_tp4", "VS_0097_tp4")],
    *[{"cohort": "ucsd", "case_id": c, "scope": "case", "reason": "empty ground-truth mask without a documented "
       "'No residual' note"} for c in ("VS_0050_tp2", "VS_0167_tp2")],
    {"cohort": "ucsd", "case_id": "VS_0047_tp3", "scope": "case", "reason": "bit-identical to VS_0047_tp2 (duplicated "
     "follow-up; tp2 kept)"},
    {"cohort": "ucsd", "case_id": "VS_0227_tp4", "scope": "case", "reason": "bit-identical to VS_0227_tp3 (duplicated "
     "follow-up; tp3 kept)"},
    *[{"cohort": "ucsd", "case_id": c, "scope": "file", "seq": "FLAIR", "reason": f"'FLAIR' file is a copy of the {o} "
       "series; FLAIR is not cached/used"}
      for c, o in (("VS_0006_tp1", "T1"), ("VS_0023_tp2", "T1c"), ("VS_0024_tp1", "T2"), ("VS_0024_tp2", "T2_IAC"),
                   ("VS_0039_tp1", "T2"), ("VS_0088_tp3", "T2"))],
]
#: MC-RC2 VS_MC_RC2_213 = VS_MC_RC2_024 (same patient): the 213 sessions that duplicate a 024 session are
#: kept out of the case lists (024 is kept); their masks are a second annotation of the same scans.
SECOND_ANNOTATION_V2: List[Dict[str, str]] = [
    {"cohort": "mcrc2", "case_id": f"VS_MC_RC2_213_tp{a}", "duplicate_of": f"VS_MC_RC2_024_tp{b}",
     "reason": "same patient and same scans as VS_MC_RC2_024 (rescaled copy); second annotation"}
    for a, b in ((1, 1), (2, 2), (3, 3), (5, 4))
]
PUBLIC_ORDER = ("vsseg", "mcrc", "mcrc2", "ucsd")


# ====================================================================================================================
# Public
# ====================================================================================================================
def load_manifest(cohort: str):
    import pandas as pd

    p = PROC_ROOT / PUBLIC_COHORTS[cohort_id(cohort)] / "manifest.csv"
    return pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else None


def make_public_splits(manifests: Mapping[str, Any], seed: int = SEED,
                       frozen: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Patient-level 50/50 split of each public cohort (see module docstring).

    ``manifests``: cohort name -> manifest DataFrame (columns at least patient_id, timepoint_index, image_path,
    mask_path). ``frozen``: an existing public split dict whose cohorts are kept unchanged.
    Returns the split dict (``cohorts[cid] = {pub_train, pub_test, cases: {pub_train, pub_test}, ...}``).
    """
    frozen = frozen or {}
    out: Dict[str, Any] = {"version": "public_v1", "created": utc_now(), "seed": seed,
                           "rule": "patient-level 50/50 per cohort (separately for patients with/without masks); a "
                                   "patient id present in several cohorts gets one side everywhere",
                           "cohorts": {}, "shared_patients": []}
    side_of: Dict[str, str] = {}  # patient id -> side (global, links cohorts)
    fro = dict((frozen.get("cohorts") or {}))
    for cid, d in fro.items():
        for sp in ("pub_train", "pub_test"):
            for p in d[sp]:
                side_of.setdefault(p, sp)
    by_cohort = {cohort_id(k): v for k, v in manifests.items() if v is not None}
    pats_by_cohort: Dict[str, set] = {c: set(df.patient_id) for c, df in by_cohort.items()}
    for cid, d in fro.items():
        pats_by_cohort.setdefault(cid, set(d["pub_train"]) | set(d["pub_test"]))
    order = [c for c in PUBLIC_ORDER if c in by_cohort or c in fro] + \
            sorted(c for c in set(by_cohort) | set(fro) if c not in PUBLIC_ORDER)
    for ci, cid in enumerate(order):
        if cid in fro:
            out["cohorts"][cid] = fro[cid]
            continue
        df = by_cohort[cid]
        df = df[df.image_path.astype(str) != ""]
        labelled = set(df[df.mask_path.astype(str) != ""].patient_id)
        pats = sorted(set(df.patient_id))
        rng = np.random.default_rng([seed, PUBLIC_ORDER.index(cid) if cid in PUBLIC_ORDER else 100 + ci])
        assign: Dict[str, str] = {}
        for group in (sorted(p for p in pats if p in labelled), sorted(p for p in pats if p not in labelled)):
            pre = {p: side_of[p] for p in group if p in side_of}
            free = [p for p in group if p not in side_of]
            free = [free[i] for i in rng.permutation(len(free))]
            n_test_target = int(round(len(group) / 2.0))
            n_test_left = max(0, n_test_target - sum(1 for s in pre.values() if s == "pub_test"))
            assign.update(pre)
            for i, p in enumerate(free):
                assign[p] = "pub_test" if i < n_test_left else "pub_train"
        for p, s in assign.items():
            side_of.setdefault(p, s)
        cases = {"pub_train": [], "pub_test": []}
        for (p, t), _ in sorted(df.groupby(["patient_id", "timepoint_index"]).groups.items()):
            cases[assign[p]].append(f"{p}_tp{t}")
        out["cohorts"][cid] = {
            "pub_train": sorted(p for p, s in assign.items() if s == "pub_train"),
            "pub_test": sorted(p for p, s in assign.items() if s == "pub_test"),
            "cases": cases,
            "n_patients": len(pats), "n_labelled_patients": len(labelled),
            "n_labelled_patients_test": sum(1 for p in labelled if assign[p] == "pub_test"),
            "n_cases": {k: len(v) for k, v in cases.items()},
        }
    # shared-patient report
    all_p: Dict[str, List[str]] = {}
    for cid, ps in pats_by_cohort.items():
        for p in ps:
            all_p.setdefault(p, []).append(cid)
    for p, cs in sorted(all_p.items()):
        if len(cs) > 1:
            sides = {c: ("pub_test" if p in out["cohorts"][c]["pub_test"] else "pub_train") for c in cs
                     if c in out["cohorts"]}
            out["shared_patients"].append({"patient_id": p, "cohorts": sorted(cs), "sides": sides,
                                           "consistent": len(set(sides.values())) == 1})
    out["n_shared_inconsistent"] = sum(not s["consistent"] for s in out["shared_patients"])
    return out


def write_public(force: bool = False, cohorts: Sequence[str] = PUBLIC_ORDER) -> Optional[Dict[str, Any]]:
    mans = {c: load_manifest(c) for c in cohorts}
    avail = {c: m for c, m in mans.items() if m is not None}
    if not avail:
        print("no public manifests available yet; nothing written")
        return None
    frozen = None
    if PUBLIC_SPLIT.exists() and not force:
        frozen = json.loads(PUBLIC_SPLIT.read_text())
        if set(avail) <= set(frozen.get("cohorts", {})):
            print(f"{PUBLIC_SPLIT} already covers {sorted(avail)}; not changed")
            return frozen
    res = make_public_splits(avail, frozen=frozen)
    if res["n_shared_inconsistent"]:
        raise RuntimeError(f"shared patients on both sides: {res['n_shared_inconsistent']}")
    write_json_atomic(PUBLIC_SPLIT, res)
    return res


# ====================================================================================================================
# Public v2 (subject_key based; the default public split)
# ====================================================================================================================
def _case_of(cohort: str, patient_id: str, tp: Any) -> str:
    return f"{patient_id}_tp{tp}"


def load_manifest_public():
    import pandas as pd

    return pd.read_csv(MANIFEST_PUBLIC, dtype=str, keep_default_na=False)


_SUBJECT_KEYS: Optional[Dict[Tuple[str, str], str]] = None


def subject_key_of(cohort: str, patient_id: str) -> str:
    """Person identity ``subject_key`` of ``(cohort, patient_id)`` (from ``manifest_public.csv``, so persons shared
    between cohorts and within-cohort duplicate ids map to one key). Ids not in the manifest fall back to
    ``<cid>:<patient_id>``; empty patient id -> ``""``."""
    global _SUBJECT_KEYS
    if not patient_id:
        return ""
    cid = cohort_id(cohort)
    if _SUBJECT_KEYS is None:
        try:
            man = load_manifest_public()
            _SUBJECT_KEYS = {(cohort_id(c), p): k for c, p, k in zip(man.cohort, man.patient_id, man.subject_key) if k}
        except (OSError, KeyError, ValueError):
            _SUBJECT_KEYS = {}
    return _SUBJECT_KEYS.get((cid, str(patient_id)), f"{cid}:{patient_id}")


#: patients listed in the data provider's series-overlap table of the two cohorts
OFFICIAL_SEG_MCRC_OVERLAP = {f"VS-SEG-{n:03d}" for n in (95, 111, 117, 133, 135, 154, 188, 199)}


def shared_acquisitions(dup_csv: Path | str = DUPLICATES_CSV) -> List[Dict[str, Any]]:
    """Identical acquisitions in two cohorts (``kind == cross_cohort_same_acquisition`` in the duplicate table)."""
    import pandas as pd

    d = pd.read_csv(dup_csv, dtype=str, keep_default_na=False)
    d = d[d.kind == "cross_cohort_same_acquisition"]
    out = []
    for r in d.itertuples(index=False):
        a, b = (cohort_id(r.cohort_a), r.patient_a, r.tp_a, r.seq_a), (cohort_id(r.cohort_b), r.patient_b, r.tp_b, r.seq_b)
        if a[0] != "vsseg":
            a, b = b, a
        out.append({"vsseg_case": _case_of(*a[:3]), "vsseg_seq": a[3], "mcrc_case": _case_of(*b[:3]), "mcrc_seq": b[3],
                    "mask_dice": float(r.mask_dice) if r.mask_dice else None,
                    "in_official_overlap_list": a[1] in OFFICIAL_SEG_MCRC_OVERLAP})
    return sorted(out, key=lambda x: x["vsseg_case"])


def make_public_splits_v2(man: Any = None, seed: int = SEED,
                          excluded: Sequence[Mapping[str, str]] = EXCLUDED_PUBLIC_V2,
                          second_annotation: Sequence[Mapping[str, str]] = SECOND_ANNOTATION_V2,
                          shared: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Subject-level 50/50 split of the public cohorts (see module docstring, 'public_v2').

    ``man``: the harmonised public manifest (columns cohort, patient_id, timepoint_index, image_path, mask_path,
    subject_key); default = ``manifest_public.csv``. Per cohort (order ``PUBLIC_ORDER``) the subjects with any
    mask and those without are split 50/50 separately (seeded permutation); a subject already assigned in an earlier
    cohort keeps its side and counts towards the 50 % target. Returns the split dict.
    """
    if man is None:
        man = load_manifest_public()
    man = man.copy()
    man["cid"] = [cohort_id(c) for c in man.cohort]
    if "subject_key" not in man.columns:
        raise KeyError("manifest needs a subject_key column (harmonised manifest_public.csv)")
    man = man[man.image_path.astype(str) != ""]
    drop_case = {(e["cohort"], e["case_id"]) for e in excluded if e.get("scope", "case") == "case"}
    drop_case |= {(e["cohort"], e["case_id"]) for e in second_annotation}
    side_of: Dict[str, str] = {}
    out: Dict[str, Any] = {
        "version": "public_v2", "created": utc_now(), "seed": seed, "unit": "subject_key",
        "source_manifest": str(MANIFEST_PUBLIC),
        "rule": "subject-level 50/50 per cohort (separately for subjects with / without any mask); a subject_key present "
                "in several cohorts or under several patient ids gets one side everywhere; excluded scans and the MC-RC2 "
                "213 duplicate sessions are removed from every case list",
        "supersedes": "public_v1 (deprecated: VS_MC_RC2_024/213 and UCSD VS_0096/0097 on opposite sides)",
        "cohorts": {}, "excluded": [dict(e) for e in excluded], "second_annotation": [dict(e) for e in second_annotation],
        "shared_acquisitions": shared if shared is not None else [], "shared_subjects": []}
    for ci, cid in enumerate(PUBLIC_ORDER):
        df = man[man.cid == cid]
        if df.empty:
            continue
        labelled = set(df[df.mask_path.astype(str) != ""].subject_key)
        subs = sorted(set(df.subject_key))
        rng = np.random.default_rng([seed, ci])
        assign: Dict[str, str] = {}
        for group in (sorted(s for s in subs if s in labelled), sorted(s for s in subs if s not in labelled)):
            pre = {s: side_of[s] for s in group if s in side_of}
            free = [s for s in group if s not in side_of]
            free = [free[i] for i in rng.permutation(len(free))]
            n_test_left = max(0, int(round(len(group) / 2.0)) - sum(1 for v in pre.values() if v == "pub_test"))
            assign.update(pre)
            for i, s in enumerate(free):
                assign[s] = "pub_test" if i < n_test_left else "pub_train"
        for s, v in assign.items():
            side_of.setdefault(s, v)
        cases: Dict[str, List[str]] = {"pub_train": [], "pub_test": []}
        removed: List[str] = []
        pats: Dict[str, set] = {"pub_train": set(), "pub_test": set()}
        sess = df.drop_duplicates(["patient_id", "timepoint_index"])
        for r in sess.sort_values(["patient_id", "timepoint_index"]).itertuples(index=False):
            c = _case_of(cid, r.patient_id, r.timepoint_index)
            side = assign[r.subject_key]
            pats[side].add(r.patient_id)
            if (cid, c) in drop_case:
                removed.append(c)
                continue
            cases[side].append(c)
        lab_cases = set(_case_of(cid, r.patient_id, r.timepoint_index)
                        for r in df[df.mask_path.astype(str) != ""].itertuples(index=False))
        out["cohorts"][cid] = {
            "pub_train": sorted(pats["pub_train"]), "pub_test": sorted(pats["pub_test"]),
            "subjects": {k: sorted(s for s, v in assign.items() if v == k) for k in ("pub_train", "pub_test")},
            "cases": cases, "removed_cases": sorted(removed),
            "n_subjects": len(subs), "n_patient_ids": int(df.patient_id.nunique()),
            "n_labelled_subjects": len(labelled),
            "n_labelled_subjects_test": sum(1 for s in labelled if assign[s] == "pub_test"),
            "n_cases": {k: len(v) for k, v in cases.items()},
            "n_labelled_cases": {k: sum(1 for c in v if c in lab_cases) for k, v in cases.items()},
        }
    # subjects spanning several cohorts or patient ids
    by_sub: Dict[str, Dict[str, set]] = {}
    for r in man.drop_duplicates(["cid", "patient_id"]).itertuples(index=False):
        by_sub.setdefault(r.subject_key, {}).setdefault(r.cid, set()).add(r.patient_id)
    for sk, d in sorted(by_sub.items()):
        n_ids = sum(len(v) for v in d.values())
        if len(d) > 1 or n_ids > 1:
            sides = {c: side_of[sk] for c in d}
            out["shared_subjects"].append({"subject_key": sk, "cohorts": sorted(d),
                                           "patient_ids": sorted(set().union(*d.values())), "side": side_of[sk]})
    out["n_shared_subjects"] = len(out["shared_subjects"])
    out["checks"] = public_v2_checks(out, man)
    return out


def public_v2_checks(d: Mapping[str, Any], man: Any = None) -> Dict[str, Any]:
    """Leakage checks of a public_v2 dict: subject sides disjoint across cohorts, duplicate groups on one side,
    excluded cases absent, every remaining session listed once."""
    side: Dict[str, set] = {}
    for cid, c in d["cohorts"].items():
        for k in ("pub_train", "pub_test"):
            for s in c["subjects"][k]:
                side.setdefault(s, set()).add(k)
    n_inconsistent = sum(len(v) > 1 for v in side.values())
    case_side = {(cid, x): k for cid, c in d["cohorts"].items() for k in ("pub_train", "pub_test") for x in c["cases"][k]}

    def pat_side(cid: str, pid: str) -> Optional[str]:
        c = d["cohorts"].get(cid, {})
        return "pub_test" if pid in c.get("pub_test", []) else ("pub_train" if pid in c.get("pub_train", []) else None)

    groups = {"mcrc2 024/213": [("mcrc2", "VS_MC_RC2_024"), ("mcrc2", "VS_MC_RC2_213")],
              "ucsd 0096/0097": [("ucsd", "VS_0096"), ("ucsd", "VS_0097")],
              "ucsd 0168/0169": [("ucsd", "VS_0168"), ("ucsd", "VS_0169")]}
    grp = {k: sorted({str(pat_side(*p)) for p in v}) for k, v in groups.items()}
    seg_mc = [s["subject_key"] for s in d.get("shared_subjects", []) if {"vsseg", "mcrc"} <= set(s["cohorts"])]
    excl_left = [e["case_id"] for e in d.get("excluded", []) if e.get("scope", "case") == "case"
                 and (e["cohort"], e["case_id"]) in case_side]
    excl_left += [e["case_id"] for e in d.get("second_annotation", []) if (e["cohort"], e["case_id"]) in case_side]
    sa_split = sorted({f"{case_side.get(('vsseg', a['vsseg_case']))}/{case_side.get(('mcrc', a['mcrc_case']))}"
                       for a in d.get("shared_acquisitions", [])})
    res = {"n_subject_inconsistent": int(n_inconsistent), "duplicate_groups_sides": grp,
           "duplicate_groups_one_side": all(len(v) == 1 for v in grp.values()),
           "n_vsseg_mcrc_shared_subjects": len(seg_mc), "excluded_cases_still_listed": excl_left,
           "shared_acquisition_sides": sa_split}
    res["pass"] = bool(n_inconsistent == 0 and res["duplicate_groups_one_side"] and not excl_left
                       and all(x.split("/")[0] == x.split("/")[1] for x in sa_split))
    return res


def _v2_core(d: Mapping[str, Any]) -> Dict[str, Any]:
    return {c: {k: v[k] for k in ("subjects", "cases")} for c, v in d["cohorts"].items()}


def write_public_v2(force: bool = False) -> Dict[str, Any]:
    new = make_public_splits_v2(shared=shared_acquisitions())
    if not new["checks"]["pass"]:
        raise RuntimeError(f"public_v2 leakage checks failed: {new['checks']}")
    if PUBLIC_SPLIT_V2.exists() and not force:
        old = json.loads(PUBLIC_SPLIT_V2.read_text())
        same = _v2_core(old) == _v2_core(new)
        print(f"{PUBLIC_SPLIT_V2} exists; regenerated split identical: {same} (not overwritten)")
        return old
    write_json_atomic(PUBLIC_SPLIT_V2, new)
    deprecate_public_v1()
    return new


def deprecate_public_v1() -> None:
    """Mark public_v1.json deprecated in place (content otherwise unchanged, kept for the record)."""
    if not PUBLIC_SPLIT.exists():
        return
    d = json.loads(PUBLIC_SPLIT.read_text())
    if d.get("deprecated"):
        return
    head = {"deprecated": True, "deprecated_on": utc_now(), "superseded_by": "public_v2",
            "deprecation_reason": "patient_id-level split leaks cross-subject duplicates across sides "
                                  "(VS_MC_RC2_024 train vs 213 test; UCSD VS_0097 train vs VS_0096 test); "
                                  "use public_v2 (subject_key)"}
    write_json_atomic(PUBLIC_SPLIT, {**head, **d})


# ====================================================================================================================
# Public v3 (public_v2 + pub_calib; the default public split)
# ====================================================================================================================
def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def n_calib_target(n_train_subjects: int, frac: float = CALIB_FRAC, n_min: int = CALIB_MIN) -> int:
    """Number of pub_train subjects of a cohort that go to pub_calib: ``max(n_min, round_half_up(frac * n))``
    (never more than ``n``)."""
    return int(min(n_train_subjects, max(n_min, _round_half_up(frac * n_train_subjects))))


def make_public_splits_v3(v2: Optional[Mapping[str, Any]] = None, man: Any = None, seed: int = SEED,
                          frac: float = CALIB_FRAC, n_min: int = CALIB_MIN) -> Dict[str, Any]:
    """Derive public_v3 from public_v2 by moving pub_train subjects into ``pub_calib`` (module docstring, 'public_v3').

    ``v2``: the public_v2 dict (default: ``data/splits/public_v2.json``); ``man``: the harmonised public manifest
    (default ``manifest_public.csv``; gives the patient id -> subject_key map and which sessions are labelled).
    Deterministic: per cohort the undecided pub_train subject keys are sorted and permuted with
    ``np.random.RandomState(seed)``; subjects decided in an earlier cohort keep their side. pub_test is copied from v2.
    """
    import copy

    if v2 is None:
        v2 = json.loads(PUBLIC_SPLIT_V2.read_text(encoding="utf-8"))
    if man is None:
        man = load_manifest_public()
    man = man.copy()
    man["cid"] = [cohort_id(c) for c in man.cohort]
    man = man[man.image_path.astype(str) != ""]
    sub_of: Dict[Tuple[str, str], str] = {}
    for r in man.drop_duplicates(["cid", "patient_id"]).itertuples(index=False):
        sub_of[(r.cid, r.patient_id)] = r.subject_key
    lab_cases = {(r.cid, _case_of(r.cid, r.patient_id, r.timepoint_index))
                 for r in man[man.mask_path.astype(str) != ""].itertuples(index=False)}
    labelled_subs = set(man[man.mask_path.astype(str) != ""].subject_key)
    out: Dict[str, Any] = {
        "version": "public_v3", "created": utc_now(), "seed": seed, "unit": "subject_key",
        "source_manifest": v2.get("source_manifest", str(MANIFEST_PUBLIC)),
        "derived_from": "public_v2",
        "rule": f"public_v2 with a calibration subset: per cohort (order {', '.join(PUBLIC_ORDER)}) "
                f"max({n_min}, round_half_up({frac:g} x n_pub_train_subjects)) pub_train subject_keys move to pub_calib "
                f"(subjects decided in an earlier cohort keep that decision and "
                f"count towards the target; the other pub_train subject keys are sorted and permuted with "
                f"numpy.random.RandomState({seed}), fresh per cohort, first ones -> pub_calib); all sessions of a "
                f"subject stay together; pub_test is copied verbatim from public_v2; pub_calib is never used for "
                f"training",
        "calib_frac": frac, "calib_min_subjects": n_min,
        "supersedes": "public_v2 (identical pub_test; v2 pub_train = v3 pub_train + pub_calib)",
        "cohorts": {}, "excluded": copy.deepcopy(v2.get("excluded", [])),
        "second_annotation": copy.deepcopy(v2.get("second_annotation", [])),
        "shared_acquisitions": copy.deepcopy(v2.get("shared_acquisitions", [])), "shared_subjects": []}
    decided: Dict[str, str] = {}  # subject_key -> pub_train | pub_calib (decided in an earlier cohort)
    for cid in PUBLIC_ORDER:
        c2 = v2["cohorts"].get(cid)
        if c2 is None:
            continue
        tr_subs = sorted(c2["subjects"]["pub_train"])
        target = n_calib_target(len(tr_subs), frac, n_min)
        pre = {s: decided[s] for s in tr_subs if s in decided}
        free = [s for s in tr_subs if s not in decided]
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(free))
        n_left = max(0, target - sum(1 for v in pre.values() if v == "pub_calib"))
        calib = set(pre_s for pre_s, v in pre.items() if v == "pub_calib") | {free[i] for i in perm[:n_left]}
        for s in tr_subs:
            decided.setdefault(s, "pub_calib" if s in calib else "pub_train")

        def side_of_pid(pid: str) -> str:
            sk = sub_of.get((cid, pid))
            if sk is None:
                raise KeyError(f"{cid}:{pid} not in the public manifest")
            return "pub_calib" if sk in calib else "pub_train"

        def side_of_case(case: str) -> str:
            pid = case.rsplit("_tp", 1)[0]
            return side_of_pid(pid)

        cases = {k: [] for k in PUBLIC_SIDES_V3}
        for x in c2["cases"]["pub_train"]:
            cases[side_of_case(x)].append(x)
        cases["pub_test"] = list(c2["cases"]["pub_test"])
        pids = {k: [] for k in PUBLIC_SIDES_V3}
        for pid in c2["pub_train"]:
            pids[side_of_pid(pid)].append(pid)
        pids["pub_test"] = list(c2["pub_test"])
        subjects = {"pub_train": [s for s in tr_subs if s not in calib], "pub_calib": sorted(calib),
                    "pub_test": list(c2["subjects"]["pub_test"])}
        entry: Dict[str, Any] = {k: pids[k] for k in PUBLIC_SIDES_V3}
        entry.update({
            "subjects": subjects, "cases": cases, "removed_cases": list(c2.get("removed_cases", [])),
            "n_subjects": c2.get("n_subjects"), "n_patient_ids": c2.get("n_patient_ids"),
            "n_labelled_subjects": c2.get("n_labelled_subjects"),
            "n_labelled_subjects_test": c2.get("n_labelled_subjects_test"),
            "n_labelled_subjects_calib": sum(1 for s in calib if s in labelled_subs),
            "calib_target": target, "n_calib_preassigned": sum(1 for v in pre.values() if v == "pub_calib"),
            "n_subjects_split": {k: len(v) for k, v in subjects.items()},
            "n_cases": {k: len(v) for k, v in cases.items()},
            "n_labelled_cases": {k: sum(1 for x in v if (cid, x) in lab_cases) for k, v in cases.items()},
        })
        out["cohorts"][cid] = entry
    side_v3: Dict[str, str] = {}
    for cid, c in out["cohorts"].items():
        for k in PUBLIC_SIDES_V3:
            for s in c["subjects"][k]:
                side_v3.setdefault(s, k)
    for e in v2.get("shared_subjects", []):
        out["shared_subjects"].append(dict(e, side=side_v3.get(e["subject_key"], e.get("side"))))
    out["n_shared_subjects"] = len(out["shared_subjects"])
    out["checks"] = public_v3_checks(out, v2)
    return out


def public_v3_checks(d: Mapping[str, Any], v2: Mapping[str, Any]) -> Dict[str, Any]:
    """Invariants of a public_v3 dict against its public_v2 parent: pub_calib disjoint from pub_train and pub_test
    (subjects, patient ids, cases; within and across cohorts), pub_test unchanged, v2 pub_train = v3 pub_train U
    pub_calib, every subject on one side in every cohort, duplicate groups / shared acquisitions on one side, n per
    split per cohort."""
    per: Dict[str, Any] = {}
    side: Dict[str, set] = {}
    ok_disj = ok_test = ok_union = True
    for cid, c in d["cohorts"].items():
        c2 = v2["cohorts"][cid]
        S = {k: set(c["subjects"][k]) for k in PUBLIC_SIDES_V3}
        P = {k: set(c[k]) for k in PUBLIC_SIDES_V3}
        C = {k: set(c["cases"][k]) for k in PUBLIC_SIDES_V3}
        disj = {f"{a}&{b}": {"subjects": len(S[a] & S[b]), "patient_ids": len(P[a] & P[b]), "cases": len(C[a] & C[b])}
                for a, b in (("pub_calib", "pub_train"), ("pub_calib", "pub_test"), ("pub_train", "pub_test"))}
        test_same = (json.dumps(c["pub_test"]) == json.dumps(c2["pub_test"])
                     and json.dumps(c["subjects"]["pub_test"]) == json.dumps(c2["subjects"]["pub_test"])
                     and json.dumps(c["cases"]["pub_test"]) == json.dumps(c2["cases"]["pub_test"]))
        union = (S["pub_train"] | S["pub_calib"] == set(c2["subjects"]["pub_train"])
                 and C["pub_train"] | C["pub_calib"] == set(c2["cases"]["pub_train"])
                 and P["pub_train"] | P["pub_calib"] == set(c2["pub_train"]))
        ok_disj &= all(v == 0 for x in disj.values() for v in x.values())
        ok_test &= test_same
        ok_union &= union
        per[cid] = {"n": {k: {"subjects": len(S[k]), "patient_ids": len(P[k]), "sessions": len(C[k])}
                          for k in PUBLIC_SIDES_V3},
                    "n_labelled_sessions": dict(c.get("n_labelled_cases", {})),
                    "overlaps": disj, "pub_test_identical_to_v2": test_same, "v2_pub_train_equals_train_u_calib": union,
                    "calib_target": c.get("calib_target"),
                    "calib_meets_target": len(S["pub_calib"]) >= int(c.get("calib_target") or 0)}
        for k in PUBLIC_SIDES_V3:
            for s in S[k]:
                side.setdefault(s, set()).add(k)
    n_inconsistent = sum(len(v) > 1 for v in side.values())
    shared = [s for s in d.get("shared_subjects", []) if len(s["cohorts"]) > 1]
    shared_sides = {s["subject_key"]: sorted({k for cid in s["cohorts"] for k in PUBLIC_SIDES_V3
                                              if s["subject_key"] in d["cohorts"][cid]["subjects"][k]})
                    for s in shared}
    n_shared_bad = sum(len(v) != 1 for v in shared_sides.values())
    n_shared_calib = sum(v == ["pub_calib"] for v in shared_sides.values())
    case_side = {(cid, x): k for cid, c in d["cohorts"].items() for k in PUBLIC_SIDES_V3 for x in c["cases"][k]}
    sa = sorted({f"{case_side.get(('vsseg', a['vsseg_case']))}/{case_side.get(('mcrc', a['mcrc_case']))}"
                 for a in d.get("shared_acquisitions", [])})
    grp_pids = {"mcrc2 024/213": ("mcrc2", ("VS_MC_RC2_024", "VS_MC_RC2_213")),
                "ucsd 0096/0097": ("ucsd", ("VS_0096", "VS_0097")), "ucsd 0168/0169": ("ucsd", ("VS_0168", "VS_0169"))}
    grp = {g: sorted({k for p in ps for k in PUBLIC_SIDES_V3 if p in d["cohorts"].get(cid, {}).get(k, [])})
           for g, (cid, ps) in grp_pids.items()}
    excl = [e["case_id"] for e in d.get("excluded", []) if e.get("scope", "case") == "case"
            and (e["cohort"], e["case_id"]) in case_side]
    excl += [e["case_id"] for e in d.get("second_annotation", []) if (e["cohort"], e["case_id"]) in case_side]
    res = {"per_cohort": per,
           "calib_disjoint_train": all(v["overlaps"]["pub_calib&pub_train"]["subjects"] == 0
                                       and v["overlaps"]["pub_calib&pub_train"]["cases"] == 0 for v in per.values()),
           "calib_disjoint_test": all(v["overlaps"]["pub_calib&pub_test"]["subjects"] == 0
                                      and v["overlaps"]["pub_calib&pub_test"]["cases"] == 0 for v in per.values()),
           "all_sides_disjoint": bool(ok_disj), "test_unchanged_vs_v2": bool(ok_test),
           "v2_train_equals_train_u_calib": bool(ok_union),
           "n_subject_inconsistent": int(n_inconsistent),
           "n_cross_cohort_shared_subjects": len(shared), "n_cross_cohort_shared_inconsistent": int(n_shared_bad),
           "n_cross_cohort_shared_in_calib": int(n_shared_calib),
           "shared_acquisition_sides": sa, "duplicate_groups_sides": grp,
           "duplicate_groups_one_side": all(len(v) == 1 for v in grp.values() if v),  # absent groups: n/a
           "excluded_cases_still_listed": excl,
           "calib_meets_target": all(v["calib_meets_target"] for v in per.values())}
    res["pass"] = bool(ok_disj and ok_test and ok_union and n_inconsistent == 0 and n_shared_bad == 0
                       and res["duplicate_groups_one_side"] and not excl and res["calib_meets_target"]
                       and all(x.split("/")[0] == x.split("/")[1] for x in sa))
    return res


def _v3_core(d: Mapping[str, Any]) -> Dict[str, Any]:
    return {c: {k: v[k] for k in ("subjects", "cases", *PUBLIC_SIDES_V3)} for c, v in d["cohorts"].items()}


def write_public_v3(force: bool = False) -> Dict[str, Any]:
    """Write ``data/splits/public_v3.json`` (refuses to change an existing, different file unless ``force``)."""
    new = make_public_splits_v3()
    if not new["checks"]["pass"]:
        raise RuntimeError(f"public_v3 invariants failed: {json.dumps(new['checks'])[:2000]}")
    if PUBLIC_SPLIT_V3.exists() and not force:
        old = json.loads(PUBLIC_SPLIT_V3.read_text(encoding="utf-8"))
        same = _v3_core(old) == _v3_core(new)
        print(f"{PUBLIC_SPLIT_V3} exists; regenerated split identical: {same} (not overwritten)")
        return old
    write_json_atomic(PUBLIC_SPLIT_V3, new)
    return new


def load_public_split(name: str = DEFAULT_PUBLIC_SPLIT, splits_root: Path = SPLITS_ROOT) -> Dict[str, Any]:
    p = Path(splits_root) / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (python -m anvs.data.splits "
                                f"{name if name in ('public_v2', 'public_v3') else 'public'})")
    return json.loads(p.read_text())


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["public", "public_v2", "public_v3", "check"])
    ap.add_argument("--force", action="store_true", help="overwrite (breaks the 'never changed' rule; avoid)")
    a = ap.parse_args(argv)
    if a.what == "public_v2":
        r = write_public_v2(a.force)
        summ = {c: d.get("n_cases") for c, d in r["cohorts"].items()}
        print(json.dumps({"cohorts": summ, "checks": r["checks"], "n_excluded": len(r["excluded"]),
                          "n_second_annotation": len(r["second_annotation"]),
                          "n_shared_acquisitions": len(r["shared_acquisitions"])}, indent=1))
    elif a.what == "public_v3":
        r = write_public_v3(a.force)
        ch = r["checks"]
        summ = {c: v["n"] for c, v in ch["per_cohort"].items()}
        print(json.dumps({"counts": summ, "checks": {k: v for k, v in ch.items() if k != "per_cohort"}}, indent=1))
    elif a.what == "public":
        print("WARNING: public_v1 is deprecated (leaks duplicates); use 'public_v2'", file=sys.stderr)
        r = write_public(a.force)
        if r:
            summ = {c: d.get("n_cases") for c, d in r["cohorts"].items()}
            print(json.dumps({"cohorts": summ, "shared": len(r["shared_patients"])}))
            log_event("milestone", "info", f"Public patient-level 50/50 split public_v1: {summ}",
                      f"Public patient-level 50/50 split public_v1: {summ}; {len(r['shared_patients'])} shared "
                      f"patients kept on one side")
    else:
        ok = True
        if PUBLIC_SPLIT_V2.exists():
            old, new = json.loads(PUBLIC_SPLIT_V2.read_text()), make_public_splits_v2(shared=shared_acquisitions())
            same = _v2_core(old) == _v2_core(new)
            print("public_v2 reproducible:", same, "| checks pass:", new["checks"]["pass"])
            ok &= same and new["checks"]["pass"]
        if PUBLIC_SPLIT_V3.exists():
            old, new = json.loads(PUBLIC_SPLIT_V3.read_text(encoding="utf-8")), make_public_splits_v3()
            same = _v3_core(old) == _v3_core(new)
            print("public_v3 reproducible:", same, "| checks pass:", new["checks"]["pass"])
            ok &= same and new["checks"]["pass"]
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
