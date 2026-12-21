import json
import hashlib
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

FUSION = EXP / "results/fusion_v6"

OUT = FUSION / "unused_targeted_fracture_candidates"
OUT.mkdir(parents=True, exist_ok=True)

FRAC = EXP / "data/external/FracAtlas/extracted/FracAtlas"

REG = EXP / "data/registry_v3"

print("=" * 90)
print("FUSION V6 - TARGETED UNUSED FRACATLAS AND MURA DISCOVERY")
print("=" * 90)


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding="utf-8-sig"
    )


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def entry(path):

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


# ==================================================
# Verify frozen components and exclusion registry.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")

previous = read_json(
    FUSION / "unused_rare_zone_candidates"
    / "unused_rare_zone_discovery_report.json"
)

assert previous["listed_membership_hash_coverage_complete"]

used_path = verify(
    previous["used_registry"]
)

used = read_csv(used_path)

excluded = set(
    used.sha256.str.lower()
)

assert len(excluded) == 7445

print("Used-image exclusion registry: PASS")
print("Excluded image hashes:", len(excluded))


# ==================================================
# 1. FRACATLAS METADATA
# ==================================================

metadata_path = FRAC / "dataset.csv"

metadata = read_csv(metadata_path)

assert len(metadata) == 4083
assert metadata.image_id.is_unique

fractured = metadata[
    metadata.fractured.eq("1")
].copy()

assert len(fractured) == 719

print("\nFRACATLAS FRACTURED BODY REGIONS")

for column in [
    "hand",
    "leg",
    "hip",
    "shoulder",
    "mixed",
    "hardware",
    "multiscan"
]:

    print(
        f"{column:12s}:",
        int(fractured[column].eq("1").sum())
    )

print("\nFRACATLAS SHOULDER FRACTURES")

shoulder = fractured[
    fractured.shoulder.eq("1")
].copy()

print("Shoulder fracture images:", len(shoulder))

print("\nSHOULDER FRACTURE COUNTS")

print(
    shoulder.fracture_count
    .value_counts().to_string()
)


# ==================================================
# Resolve original image files.
# ==================================================

image_index = defaultdict(list)

for path in (FRAC / "images").rglob("*"):

    if not path.is_file():
        continue

    if path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff"
    }:
        continue

    image_index[path.name.lower()].append(path)


# ==================================================
# Resolve available original annotation files.
# ==================================================

annotation_index = defaultdict(list)

for path in (FRAC / "Annotations").rglob("*"):

    if not path.is_file():
        continue

    if path.suffix.lower() in {
        ".xml", ".txt"
    }:

        annotation_index[path.stem.lower()].append(
            path
        )


# ==================================================
# Optional original COCO annotation inventory.
#
# Do not assume annotation coordinate format yet.
# ==================================================

print("\nFRACATLAS ANNOTATION DIRECTORIES")

for path in sorted(
    (FRAC / "Annotations").iterdir()
):

    print(path.name)


# ==================================================
# SHA256 screen all original fracture images.
# ==================================================

frac_records = []
frac_errors = []

for i, row in enumerate(
    fractured.to_dict("records"), 1
):

    image_id = row["image_id"]

    matches = image_index.get(
        Path(image_id).name.lower(),
        []
    )

    if len(matches) != 1:

        frac_errors.append({

            "image_id": image_id,

            "image_matches": len(matches),

            "error": "IMAGE_PATH_UNRESOLVED"
        })

        continue

    path = matches[0]

    digest = sha256_file(path)

    annotations = annotation_index.get(
        path.stem.lower(),
        []
    )

    xml_paths = [
        str(p.resolve())

        for p in annotations

        if p.suffix.lower() == ".xml"
    ]

    txt_paths = [
        str(p.resolve())

        for p in annotations

        if p.suffix.lower() == ".txt"
    ]

    frac_records.append({

        **row,

        "sha256": digest,

        "image_path": str(path.resolve()),

        "source": "FracAtlas",

        "previously_used_exact":
            digest in excluded,

        "xml_annotation_count":
            len(xml_paths),

        "xml_annotation_paths":
            ";".join(xml_paths),

        "txt_annotation_count":
            len(txt_paths),

        "txt_annotation_paths":
            ";".join(txt_paths),

        "patient_overlap_verified": False,

        "visual_duplicate_verified": False,

        "manual_humerus_fracture_verified": False,

        "approved_for_evaluation": False
    })

    if i % 100 == 0:

        print(
            f"FracAtlas hashed: {i}/{len(fractured)}",
            flush=True
        )


frac = pd.DataFrame(frac_records)

assert len(frac) + len(frac_errors) == 719

frac_unused = frac[
    ~frac.previously_used_exact
].copy()

frac_shoulder = frac_unused[
    frac_unused.shoulder.eq("1")
].copy()

print("\nFRACATLAS EXACT HASH AUDIT")

print("Resolved fracture images:", len(frac))
print("Unresolved images:", len(frac_errors))

print(
    "Previously used fracture images:",
    int(frac.previously_used_exact.sum())
)

print(
    "Potential unused fracture images:",
    len(frac_unused)
)

print(
    "Potential unused shoulder fractures:",
    len(frac_shoulder)
)

print("\nUNUSED SHOULDER ANNOTATION COVERAGE")

print(
    "XML annotations:",
    int(frac_shoulder.xml_annotation_count.gt(0).sum())
)

print(
    "TXT annotations:",
    int(frac_shoulder.txt_annotation_count.gt(0).sum())
)

print("\nUNUSED SHOULDER METADATA")

for column in [
    "mixed",
    "hardware",
    "multiscan",
    "fracture_count"
]:

    print("\n", column)

    print(
        frac_shoulder[column]
        .value_counts().to_string()
    )


# ==================================================
# 2. MURA KNOWN PATIENT SCREEN
# ==================================================

master = read_csv(
    REG / "unified_master_registry_v3.csv"
)

master["sha256"] = (
    master.sha256.str.lower().str.strip()
)

master["patient_normalized"] = (
    master.patient_id.str.lower().str.strip()
)

known_used_mura = master[

    master.sha256.isin(excluded)

    & master.canonical_source.eq("MURA")

    & master.patient_normalized.ne("")
].copy()

used_patients = set(
    known_used_mura.patient_normalized
)

print("\nMURA USED PATIENT REGISTRY")

print(
    "Used MURA images with patient ID:",
    len(known_used_mura)
)

print(
    "Known used MURA patients:",
    len(used_patients)
)


# ==================================================
# Include protected MURA patient metadata.
# ==================================================

protected_path = verify(
    prep["protected_test_registry"]
)

protected = read_csv(
    protected_path
)

import re

protected_patients = set()

if "patients" in protected.columns:

    for value in protected.patients:

        protected_patients.update(

            re.findall(
                r"patient\d+",
                str(value).lower()
            )
        )

used_patients |= protected_patients

print(
    "Additional protected patient IDs:",
    len(protected_patients)
)


# ==================================================
# Load previously discovered positive studies.
# ==================================================

mura_path = (
    FUSION / "unused_original_source_audit"
    / "mura_unused_positive_studies.csv"
)

mura = read_csv(mura_path)

assert len(mura) == 4562

mura["patient_normalized"] = (

    mura.patient_id.str.lower().str.strip()
)

mura["known_patient_overlap"] = (

    mura.patient_normalized.isin(
        used_patients
    )

    & mura.patient_normalized.ne("")
)

mura["patient_id_available"] = (
    mura.patient_normalized.ne("")
)

mura["excluded_exact"] = (

    mura.sha256.str.lower().isin(
        excluded
    )
)

print("\nMURA PATIENT OVERLAP BY REGION")

print(pd.crosstab(

    mura.region,

    mura.known_patient_overlap

).to_string())


# ==================================================
# Keep candidates with no detected exact or
# known patient-level overlaps.
# ==================================================

mura_unused = mura[

    ~mura.known_patient_overlap

    & ~mura.excluded_exact

    & mura.patient_id_available

].copy()

mura_unused["visual_duplicate_verified"] = False

mura_unused["manual_humerus_fracture_verified"] = False

mura_unused["approved_for_evaluation"] = False

print("\nMURA PRELIMINARY UNUSED POSITIVE STUDIES")

print(

    mura_unused.region

    .value_counts().to_string()
)

print("\nMURA REMAINING PATIENT GROUPS")

print(

    mura_unused.groupby("region")

    .patient_normalized.nunique()

    .to_string()
)

mura_humerus = mura_unused[
    mura_unused.region.eq("XR_HUMERUS")
].copy()

mura_shoulder = mura_unused[
    mura_unused.region.eq("XR_SHOULDER")
].copy()


# ==================================================
# 3. Save candidate registries.
# ==================================================

files = {}

for name, frame in [

    ("fracatlas_all_fractures_audit", frac),

    ("fracatlas_unused_fractures", frac_unused),

    ("fracatlas_unused_shoulder_fractures",
        frac_shoulder),

    ("mura_patient_overlap_audit", mura),

    ("mura_unused_humerus_positive",
        mura_humerus),

    ("mura_unused_shoulder_positive",
        mura_shoulder)

]:

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"
    )

    files[name] = entry(path)

errors_path = OUT / "fracatlas_read_errors.csv"

pd.DataFrame(

    frac_errors,

    columns=[
        "image_id",
        "image_matches",
        "error"
    ]

).to_csv(

    errors_path,
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":

        "TARGETED_UNUSED_FRACTURE_DISCOVERY_COMPLETE",

    "excluded_exact_hashes":

        len(excluded),

    "fracatlas_original_fractures":

        len(fractured),

    "fracatlas_original_shoulder_fractures":

        len(shoulder),

    "fracatlas_unused_fractures":

        len(frac_unused),

    "fracatlas_unused_shoulder_fractures":

        len(frac_shoulder),

    "fracatlas_unused_shoulder_with_xml":

        int(
            frac_shoulder.xml_annotation_count.gt(0).sum()
        ),

    "fracatlas_unused_shoulder_with_txt":

        int(
            frac_shoulder.txt_annotation_count.gt(0).sum()
        ),

    "fracatlas_path_resolution_errors":

        len(frac_errors),

    "mura_original_positive_candidates":

        len(mura),

    "mura_known_patient_overlap":

        int(mura.known_patient_overlap.sum()),

    "mura_unused_humerus_positive":

        len(mura_humerus),

    "mura_unused_shoulder_positive":

        len(mura_shoulder),

    "mura_humerus_unique_patients":

        int(mura_humerus.patient_normalized.nunique()),

    "mura_shoulder_unique_patients":

        int(mura_shoulder.patient_normalized.nunique()),

    "visual_duplicate_audit_complete": False,

    "manual_fracture_verification_complete": False,

    "new_candidates_approved": 0,

    "model_inference_performed": False,

    "model_weights_modified": False,

    "protected_test_metadata_used_for_exclusion": True,

    "protected_test_images_used_for_evaluation": False,

    "files": files
}

(OUT / "targeted_discovery_report.json").write_text(

    json.dumps(

        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if key != "files"

}, indent=2))

print("\nRESULTS:", OUT)

