"""Unpack ONLY the image members of the LUMIERE imaging archive (one sequential process).

Extracted (exact path patterns, nothing else):
  Imaging/Patient-NNN/week-WWW[-K]/{CT1,T1,T2,FLAIR}.nii.gz                       native images
  .../DeepBraTumIA-segmentation/atlas/skull_strip/{ct1,t1,t2,flair}_skull_strip.nii.gz   co-registered (atlas space)
  .../HD-GLIO-AUTO-segmentation/registered/{CT1,T1,T2,FLAIR}_r2s_bet_reg.nii.gz        co-registered (HD-GLIO space)
NOT extracted: every tumour segmentation (seg_mask, *_seg_mask, segmentation*.nii.gz), the
measured_volumes_in_mm3.json files, brain masks, transforms (.tfm, .mat) and the
non-registered r2s_bet images. They stay inside the verified archive; the automated
segmentations are read only by the LUMIERE analysis script (frozen/confirm_rule_c_lumiere.py).

Run:  python -I -B unpack_images.py   (the archive is untrusted data: nothing in it is executed;
member names are matched against strict regexes, so no path traversal is possible.)
Writes logs/unpack_log.json (members extracted with size and CRC, excluded counts by kind).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

WORK = os.environ.get("ACORN_WORK", "/tmp/acorn_work")
ZIP = os.path.join(WORK, "public_data/lumiere_download/Imaging-v202211.zip")
OUT = os.path.join(WORK, "public_data/lumiere")
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "unpack_log.json")

DATE = r"Imaging/Patient-\d{3}/week-\d{3}(?:-\d)?/"
KEEP = [
    re.compile("^" + DATE + r"(CT1|T1|T2|FLAIR)\.nii\.gz$"),
    re.compile("^" + DATE + r"DeepBraTumIA-segmentation/atlas/skull_strip/(ct1|t1|t2|flair)_skull_strip\.nii\.gz$"),
    re.compile("^" + DATE + r"HD-GLIO-AUTO-segmentation/registered/(CT1|T1|T2|FLAIR)_r2s_bet_reg\.nii\.gz$"),
]


def kind_of(name):
    b = name.rsplit("/", 1)[-1]
    if name.endswith("/"):
        return "directory"
    if "seg_mask" in b or b.startswith("segmentation"):
        return "tumour_segmentation"
    if b == "measured_volumes_in_mm3.json":
        return "measured_volumes_json"
    if "brain_mask" in b:
        return "brain_mask"
    if b.endswith(".tfm") or b.endswith(".mat"):
        return "transform"
    if b.endswith("_r2s_bet.nii.gz"):
        return "hdglio_unregistered_image"
    return "other"


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def main():
    t0 = date()
    os.makedirs(OUT, exist_ok=True)
    extracted, excluded = [], {}
    with zipfile.ZipFile(ZIP) as zf:
        infos = zf.infolist()
        for zi in infos:
            n = zi.filename
            if any(p.match(n) for p in KEEP):
                dst = os.path.join(OUT, n)
                assert os.path.realpath(dst).startswith(OUT + "/")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.exists(dst) and os.path.getsize(dst) == zi.file_size:
                    extracted.append([n, zi.file_size, "%08x" % zi.CRC, "existing"])
                    continue
                tmp = dst + ".part"
                with zf.open(zi) as src, open(tmp, "wb") as f:  # zipfile checks the CRC at EOF
                    shutil.copyfileobj(src, f, 1 << 22)
                os.replace(tmp, dst)
                extracted.append([n, zi.file_size, "%08x" % zi.CRC, "extracted"])
            else:
                k = kind_of(n)
                excluded[k] = excluded.get(k, 0) + 1
    rec = {
        "archive": ZIP, "out": OUT, "start": t0, "end": date(),
        "n_entries": len(infos), "n_extracted": len(extracted),
        "bytes_extracted": sum(e[1] for e in extracted),
        "excluded_by_kind": excluded, "patterns": [p.pattern for p in KEEP],
        "extracted": extracted,
    }
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "extracted"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
