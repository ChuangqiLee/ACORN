"""Pretraining manifest: every cached series that self-supervised pretraining may read.

Selection rule (recorded verbatim in ``meta.rule``):

* Universe: every ``status == built`` row of ``<cache>/<cohort>/index.csv`` (one row per series).
* Public cohorts (``public_v3.json``; unit = ``subject_key``): a series is included iff
  (a) the ``subject_key`` of its ``(cohort, patient_id)`` (:func:`anvs.data.splits.subject_key_of`, i.e.
  ``manifest_public.csv``, which merges shared persons and within-cohort duplicate ids) has side
  ``pub_train`` or ``pub_calib`` in ``cohorts[*].subjects`` (looked up ACROSS cohorts);
  (b) every other side source agrees: the case-list side (``cohorts[c].cases``), the patient-id-list side
  (``cohorts[c].pub_*``) and, for persons in ``shared_subjects``, that block's side -- any disagreement or any
  ``pub_test`` mention excludes the series (``side_conflict``);
  (c) the case is not in ``removed_cases`` (these include scans bit-identical to pub_test scans) and not in an
  ``excluded`` entry of scope ``case``; (d) ``(case_id, seq)`` is not an ``excluded`` entry of scope ``file``.
* Validation-role images (``pub_calib``) are included UNLABELLED (``validation_role: true``); pretraining never reads
  a mask.
* After the build, hard asserts: no included series whose subject key has side ``pub_test`` anywhere in the split
  file, no included series of a ``shared_subjects`` person of side pub_test.

The sha256 is computed over the canonical JSON (sorted keys, no whitespace) of everything except ``meta.created`` and
the ``sha256`` field itself, so it is a pure function of the split files and the cache indices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..data.common import CACHE_ROOT, SPLITS_ROOT, utc_now, write_json_atomic

MANIFEST_VERSION = "p7_manifest_v1"
COHORTS: Tuple[str, ...] = ("vsseg", "mcrc", "mcrc2", "ucsd")
PUBLIC_SIDES = ("pub_train", "pub_calib", "pub_test")
INCLUDED_PUBLIC = ("pub_train", "pub_calib")
VALIDATION_ROLES = ("pub_calib",)
#: cross-family partner priority when a session has no registered pair (aux_to_ref.json)
PAIR_PRIORITY = {"t1": ("T1c_IAC", "T1c", "T1w_IR", "T1"), "t2": ("T2_IAC", "hrT2", "T2")}

RULE_TEXT = (
    "universe = every status=built series of data/cache/*/index.csv; "
    "include a series iff its subject_key (anvs.data.splits.subject_key_of) has side pub_train/pub_calib in "
    "public_v3 cohorts[*].subjects (across cohorts) and the case-list, patient-id-list and shared_subjects sides agree "
    "(any pub_test mention or disagreement excludes), the case is not in removed_cases nor an excluded scope=case "
    "entry, and (case_id, seq) is not an excluded scope=file entry. pub_calib images are used "
    "UNLABELLED (validation_role=true); no mask is ever read by pretraining.")


def seq_family_of(seq: str) -> str:
    """Encoder family of a cached seq name, exactly as TandemNet assigns it (``seq_family(seq, 'ref')``)."""
    from ..models.tandem.tandem import seq_family

    return seq_family(seq, "ref")


def _read_index(cache_root: Path, cohort: str) -> List[Dict[str, str]]:
    import pandas as pd

    p = Path(cache_root) / cohort / "index.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return df.to_dict("records")


def _f(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> Optional[int]:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_sha256(man: Dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the manifest without ``meta.created`` / ``sha256`` (deterministic)."""
    body = {k: v for k, v in man.items() if k != "sha256"}
    meta = dict(body.get("meta") or {})
    meta.pop("created", None)
    body["meta"] = meta
    s = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------------
def build_manifest(splits_root: Path | str = SPLITS_ROOT, cache_root: Path | str = CACHE_ROOT,
                   cohorts: Sequence[str] = COHORTS, public_split: str = "public_v3",
                   subject_key_fn: Optional[Callable[[str, str], str]] = None) -> Dict[str, Any]:
    """Build the manifest dict (see the module docstring). ``subject_key_fn`` defaults to
    :func:`anvs.data.splits.subject_key_of` (tests pass a synthetic one)."""
    splits_root, cache_root = Path(splits_root), Path(cache_root)
    if subject_key_fn is None:
        from ..data.splits import subject_key_of as subject_key_fn  # type: ignore[no-redef]
    pub_path = splits_root / f"{public_split}.json"
    pub = json.loads(pub_path.read_text()) if pub_path.exists() else None

    # ---- public sides (subject level, across cohorts) + case/patient-list sides + exclusions
    subj_side: Dict[str, str] = {}
    case_side: Dict[Tuple[str, str], str] = {}
    pid_side: Dict[Tuple[str, str], str] = {}
    removed: set = set()
    excl_case: Dict[Tuple[str, str], str] = {}
    excl_file: Dict[Tuple[str, str, str], str] = {}
    shared_test_pids: set = set()
    shared_side: Dict[Tuple[str, str], str] = {}
    test_subjects: set = set()
    if pub is not None:
        for cid, d in (pub.get("cohorts") or {}).items():
            for side in PUBLIC_SIDES:
                for sk in (d.get("subjects") or {}).get(side, []):
                    if sk in subj_side and subj_side[sk] != side:
                        raise ValueError(f"subject {sk} is on two sides ({subj_side[sk]}, {side})")
                    subj_side[sk] = side
                for c in (d.get("cases") or {}).get(side, []):
                    case_side[(cid, c)] = side
                for p in d.get(side, []) or []:
                    pid_side[(cid, str(p))] = side
            for c in d.get("removed_cases") or []:
                removed.add((cid, c))
        for e in pub.get("excluded") or []:
            if e.get("scope") == "case":
                excl_case[(e["cohort"], e["case_id"])] = e.get("reason", "")
            elif e.get("scope") == "file":
                excl_file[(e["cohort"], e["case_id"], e.get("seq", ""))] = e.get("reason", "")
        for s in pub.get("shared_subjects") or []:
            for c in s.get("cohorts") or []:
                for p in s.get("patient_ids") or []:
                    shared_side[(c, str(p))] = s.get("side", "")
                    if s.get("side") == "pub_test":
                        shared_test_pids.add((c, str(p)))
            if s.get("side") == "pub_test":
                test_subjects.add(s.get("subject_key"))
        test_subjects |= {k for k, v in subj_side.items() if v == "pub_test"}

    series: List[Dict[str, Any]] = []
    excluded: Dict[str, Counter] = defaultdict(Counter)
    excluded_series: Dict[str, Counter] = defaultdict(Counter)
    universe: Counter = Counter()
    n_side_mismatch = 0
    for cohort in cohorts:
        for r in _read_index(cache_root, cohort):
            if str(r.get("status", "")) != "built":
                excluded[cohort]["status_not_built"] += 1
                continue
            universe[cohort] += 1
            case_id, pid, seq = r["case_id"], str(r.get("patient_id", "")), r["seq"]
            reason, role = None, None
            skey = subject_key_fn(cohort, pid)
            s_side = subj_side.get(skey)
            sources = {"subject": s_side, "case": case_side.get((cohort, case_id)),
                       "patient": pid_side.get((cohort, pid)), "shared": shared_side.get((cohort, pid))}
            given = {k: v for k, v in sources.items() if v}
            if (cohort, case_id) in removed:
                reason = "removed_case"
            elif (cohort, case_id) in excl_case:
                reason = "excluded_case"
            elif (cohort, case_id, seq) in excl_file:
                reason = "excluded_file"
            elif s_side == "pub_test" or skey in test_subjects:
                reason = "pub_test_subject"
            elif (cohort, pid) in shared_test_pids or "pub_test" in given.values():
                reason = "side_conflict"
                n_side_mismatch += 1
            elif s_side is None:
                reason = "unlisted_subject"
            elif len(set(given.values())) != 1:
                reason = "side_conflict"
                n_side_mismatch += 1
            else:
                role = s_side
            if reason is not None:
                excluded[cohort][reason] += 1
                excluded_series[reason][cohort] += 1
                continue
            cdir = Path(cache_root) / cohort / case_id
            series.append({
                "path": r["path"], "cohort": cohort, "case_id": case_id, "patient_id": pid, "subject_key": skey,
                "timepoint_index": _i(r.get("timepoint_index")), "seq_file": r["seq_file"], "seq": seq,
                "seq_detail": r.get("seq_detail", seq), "family": seq_family_of(seq), "split_role": role,
                "validation_role": role in VALIDATION_ROLES, "has_mask": str(r.get("has_mask")) == "True",
                "Z": _i(r.get("Z")), "H": _i(r.get("H")), "W": _i(r.get("W")),
                "sx": _f(r.get("sx")), "sy": _f(r.get("sy")), "sz": _f(r.get("sz")),
                "site": r.get("site", ""), "slice_thickness": r.get("slice_thickness", ""),
                "aux_to_ref_json": (cdir / "aux_to_ref.json").exists(),
            })
    series.sort(key=lambda s: (s["cohort"], s["case_id"], s["seq_file"]))

    # ---- hard data-rule asserts
    for s in series:
        assert s["subject_key"] not in test_subjects, f"pub_test subject in the manifest: {s['subject_key']}"
        assert (s["cohort"], s["patient_id"]) not in shared_test_pids
        assert case_side.get((s["cohort"], s["case_id"])) != "pub_test"
        assert (s["cohort"], s["case_id"]) not in removed
        assert s["split_role"] in INCLUDED_PUBLIC

    pairs = cross_sequence_pairs(series, cache_root)
    man: Dict[str, Any] = {
        "meta": {
            "version": MANIFEST_VERSION, "created": utc_now(), "rule": RULE_TEXT,
            "split_files": {
                public_split: {"path": str(pub_path), "sha256": file_sha256(pub_path) if pub_path.exists() else None}},
            "cache_root": str(cache_root),
            "validation_role_note": ("public pub_calib images are included and used UNLABELLED "
                                     "(validation_role=true); pretraining never reads a mask"),
            "aux_to_ref_note": ("task (b) pairs: registered pairs (aux_to_ref.json, label-free matrix) where the cache "
                                "has one; otherwise the scanner-frame affine map within the session (affine_only)"),
        },
        "counts": {},
        "excluded_counts": {c: dict(sorted(v.items())) for c, v in sorted(excluded.items())},
        "excluded_series_by_reason": {k: dict(sorted(v.items())) for k, v in sorted(excluded_series.items())},
        "series": series,
        "pairs": pairs,
    }
    man["counts"] = summarise(series, pairs, universe, excluded, n_side_mismatch)
    man["sha256"] = manifest_sha256(man)
    return man


def cross_sequence_pairs(series: Sequence[Dict[str, Any]], cache_root: Path | str = CACHE_ROOT
                         ) -> List[Dict[str, Any]]:
    """One cross-family pair per included session that has both families: the registered pair of
    ``aux_to_ref.json`` when both of its files are included, else the first t1 / t2 member by :data:`PAIR_PRIORITY`.
    Both directions are trained (either member may be the masked ref)."""
    by_sess: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for s in series:
        by_sess[(s["cohort"], s["case_id"])].append(s)
    out = []
    for (cohort, case_id), mem in sorted(by_sess.items()):
        fams = {m["family"] for m in mem}
        if fams != {"t1", "t2"}:
            continue
        files = {m["seq_file"]: m for m in mem}
        a = b = None
        registered = False
        p = Path(cache_root) / cohort / case_id / "aux_to_ref.json"
        if p.exists():
            try:
                rec = json.loads(p.read_text())
                ra, rb = files.get(rec.get("ref_seq_file")), files.get(rec.get("aux_seq_file"))
                if ra is not None and rb is not None and ra["family"] != rb["family"]:
                    a, b, registered = ra, rb, True
            except (OSError, ValueError):
                pass
        if a is None:
            pick = {}
            for fam in ("t1", "t2"):
                cands = [m for m in mem if m["family"] == fam]
                order = {n: k for k, n in enumerate(PAIR_PRIORITY[fam])}
                cands.sort(key=lambda m: (order.get(m["seq"], 99), m["seq_file"]))
                pick[fam] = cands[0]
            a, b = pick["t1"], pick["t2"]
        out.append({"cohort": cohort, "case_id": case_id, "t1_path": a["path"] if a["family"] == "t1" else b["path"],
                    "t2_path": b["path"] if b["family"] == "t2" else a["path"],
                    "t1_seq": (a if a["family"] == "t1" else b)["seq"], "t2_seq": (b if b["family"] == "t2" else a)["seq"],
                    "registered": registered,
                    "aux_to_ref_source": "aux_to_ref.json (labelfree)" if registered else "affine_only"})
    return out


def summarise(series: Sequence[Dict[str, Any]], pairs: Sequence[Dict[str, Any]], universe: Counter,
              excluded: Dict[str, Counter], n_side_mismatch: int = 0) -> Dict[str, Any]:
    by_cohort: Dict[str, Any] = {}
    for c in sorted({s["cohort"] for s in series} | set(universe)):
        mem = [s for s in series if s["cohort"] == c]
        by_cohort[c] = {
            "universe": int(universe.get(c, 0)), "included": len(mem),
            "by_role": dict(sorted(Counter(s["split_role"] for s in mem).items())),
            "by_seq": dict(sorted(Counter(s["seq"] for s in mem).items())),
            "has_mask_true": sum(s["has_mask"] for s in mem),
            "validation_role": sum(s["validation_role"] for s in mem),
            "excluded": dict(sorted((excluded.get(c) or {}).items())),
            "pairs": sum(p["cohort"] == c for p in pairs),
            "pairs_registered": sum(p["cohort"] == c and p["registered"] for p in pairs),
        }
    test_reasons = ("pub_test_subject",)
    n_test = sum(v for c in excluded.values() for k, v in c.items() if k in test_reasons)
    return {
        "included": len(series), "universe": int(sum(universe.values())),
        "excluded_total": int(sum(sum(c.values()) for c in excluded.values())),
        "excluded_test_series": int(n_test),
        "excluded_by_reason": dict(sorted(sum((Counter(c) for c in excluded.values()), Counter()).items())),
        "by_family": dict(sorted(Counter(s["family"] for s in series).items())),
        "validation_role_series": sum(s["validation_role"] for s in series),
        "has_mask_true": sum(s["has_mask"] for s in series),
        "dual_sessions": len(pairs), "dual_sessions_registered": sum(p["registered"] for p in pairs),
        "side_conflicts": int(n_side_mismatch),
        "by_cohort": by_cohort,
    }


def write_manifest(man: Dict[str, Any], out: Path | str) -> str:
    """Write the manifest atomically plus ``<out>.sha256``; returns the sha."""
    out = Path(out)
    sha = man.get("sha256") or manifest_sha256(man)
    write_json_atomic(out, man)
    tmp = out.with_name(out.name + ".sha256.tmp")
    tmp.write_text(f"{sha}  {out.name}\n", encoding="utf-8")
    tmp.replace(out.with_name(out.name + ".sha256"))
    return sha


def load_manifest(path: Path | str, verify: bool = True) -> Dict[str, Any]:
    man = json.loads(Path(path).read_text())
    if verify:
        sha = manifest_sha256(man)
        if man.get("sha256") != sha:
            raise ValueError(f"manifest {path}: stored sha256 {man.get('sha256')} != recomputed {sha}")
    return man


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build the pretraining manifest (CPU).")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(list(argv) if argv is not None else None)
    man = build_manifest()
    sha = write_manifest(man, a.out)
    c = man["counts"]
    print(json.dumps({"sha256": sha, "included": c["included"], "excluded_test_series": c["excluded_test_series"],
                      "dual_sessions": c["dual_sessions"],
                      "by_cohort": {k: v["included"] for k, v in c["by_cohort"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
