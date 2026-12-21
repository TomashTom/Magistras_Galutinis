import json
import hashlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"
DET = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"
GRAD = EXP / "results/gradcam_mix_v1"

AUDIT = GRAD / "patient_identity_audit"

OUT = GRAD / "validation_final"
OUT.mkdir(parents=True, exist_ok=True)

LOCK = OUT / "_FROZEN.json"

SEED = 20261216
FOLDS = 5

print("=" * 90)
print("GRAD-CAM MIX - FINAL VALIDATION FREEZE")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


assert not LOCK.exists(), (
    "Grad-CAM validation is already frozen."
)

# ==================================================
# Verify frozen dependencies.
# ==================================================

inventory_report = read_json(
    GRAD / "inventory/inventory_report.json"
)

audit_report_path = (
    AUDIT / "patient_identity_audit_report.json"
)

audit_report = read_json(audit_report_path)

assert audit_report["status"] == (
    "GRADCAM_KNOWN_PATIENT_IDENTITY_AUDIT_COMPLETE"
)

dependencies = {}

for name, root in {

    "classifier": CLS,
    "detector": DET,
    "anatomy": ANA

}.items():

    path = root / "final_component/_FROZEN.json"

    assert read_json(path)["status"] == "FROZEN"

    digest = sha256_file(path)

    assert digest == (
        inventory_report["frozen_components"]
        [name]["sha256"]
    )

    dependencies[name] = {
        "path": str(path),
        "sha256": digest
    }

    print(f"{name.upper()}: FROZEN PASS")


# ==================================================
# Classifier model inventory.
# ==================================================

inventory_path = (
    CLS / "inventory/classifier_model_inventory.csv"
)

assert sha256_file(inventory_path) == (
    inventory_report["classifier_inventory_sha256"]
)

inventory = pd.read_csv(inventory_path)

assert len(inventory) == 37
assert inventory.model_id.is_unique

model_groups = {

    "ALL_MODELS":
        inventory.model_id.tolist(),

    "MODERN_COMMON":

        inventory.loc[
            inventory.group.isin(["V4", "V5"]),
            "model_id"
        ].tolist(),

    "V4_EXTENDED":

        inventory.loc[
            inventory.group.eq("V4"),
            "model_id"
        ].tolist(),

    "V5_EXTENDED":

        inventory.loc[
            inventory.group.eq("V5"),
            "model_id"
        ].tolist(),

    "FUSION_COMMON":

        inventory.loc[
            inventory.group.isin(["V4", "V5"]),
            "model_id"
        ].tolist()
}

# ==================================================
# Protected test metadata.
# ==================================================

protected_path = (
    CLS / "optimization_validation"
    / "protected_test_identities.csv"
)

protected = pd.read_csv(
    protected_path,
    dtype={"sha256": str}
)

protected_sha = set(protected.sha256)

assert len(protected_sha) == 1083

# ==================================================
# Read audited cohorts.
# ==================================================

cohorts = {}

expected = {

    "ALL_MODELS": (101, 17),

    "MODERN_COMMON": (154, 46),

    "V4_EXTENDED": (552, 243),

    "V5_EXTENDED": (518, 232),

    "FUSION_COMMON": (154, 46)
}

for name, entry in audit_report["cohorts"].items():

    path = Path(entry["path"])

    assert sha256_file(path) == entry["sha256"]

    frame = pd.read_csv(
        path,
        dtype={"sha256": str}
    )

    assert frame.sha256.is_unique

    assert len(frame) == expected[name][0]

    assert int(frame.label.sum()) == expected[name][1]

    assert not (set(frame.sha256) & protected_sha)

    for row in frame.itertuples(index=False):

        boxes = np.asarray(

            json.loads(row.evaluation_boxes_json),

            dtype=np.float64

        ).reshape(-1, 4)

        assert np.isfinite(boxes).all()

        assert bool(len(boxes)) == bool(row.label)

        if len(boxes):

            assert (boxes >= 0).all()
            assert (boxes <= 1).all()

            assert (boxes[:, 2:] > 0).all()

            left = boxes[:, :2] - boxes[:, 2:] / 2
            right = boxes[:, :2] + boxes[:, 2:] / 2

            assert (left >= -1e-6).all()
            assert (right <= 1 + 1e-6).all()

    cohorts[name] = frame

sets = {

    name: set(frame.sha256)

    for name, frame in cohorts.items()
}

assert sets["ALL_MODELS"] <= sets["MODERN_COMMON"]

assert sets["MODERN_COMMON"] == sets["FUSION_COMMON"]

assert (

    sets["V4_EXTENDED"] & sets["V5_EXTENDED"]

) == sets["MODERN_COMMON"]

print("\nCohort structure: PASS")


# ==================================================
# Unified image metadata.
# ==================================================

union = pd.concat(

    list(cohorts.values()),

    ignore_index=True
)

for column in [

    "label",

    "source",

    "width",

    "height"

]:

    assert (

        union.groupby("sha256")[column]
        .nunique(dropna=False) <= 1

    ).all(), column

# Verify annotation consistency numerically.

for digest, frame in union.groupby("sha256"):

    reference = np.asarray(

        json.loads(
            frame.evaluation_boxes_json.iloc[0]
        ),

        dtype=float

    ).reshape(-1, 4)

    for text in frame.evaluation_boxes_json:

        boxes = np.asarray(

            json.loads(text),

            dtype=float

        ).reshape(-1, 4)

        assert boxes.shape == reference.shape

        if len(boxes):

            # Ignore annotation ordering.
            a = reference[
                np.lexsort(reference.T[::-1])
            ]

            b = boxes[
                np.lexsort(boxes.T[::-1])
            ]

            assert np.allclose(
                a, b, atol=1e-8, rtol=0
            ), digest


images = union.drop_duplicates("sha256").copy()

images = images.sort_values(
    "sha256"
).reset_index(drop=True)

assert len(images) == 916

assert int(images.label.sum()) == 429

assert images.sha256.is_unique

print("Unique VALID images:", len(images))
print("Positive images:", int(images.label.sum()))
print("Negative images:", int(images.label.eq(0).sum()))


# ==================================================
# Build globally consistent patient/identity groups.
#
# All known patient tokens and image identities
# are linked using union-find.
# ==================================================

parent = {

    digest: digest

    for digest in images.sha256
}


def find(x):

    while parent[x] != x:

        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union_group(a, b):

    ra = find(a)
    rb = find(b)

    if ra == rb:
        return

    if ra < rb:
        parent[rb] = ra
    else:
        parent[ra] = rb


token_members = defaultdict(set)

for row in union.itertuples(index=False):

    digest = row.sha256

    if pd.notna(row.patient_tokens):

        for token in str(row.patient_tokens).split(";"):

            token = token.strip()

            if token:

                token_members[
                    "PATIENT:" + token
                ].add(digest)

    if pd.notna(row.image_identity):

        token = str(row.image_identity).strip()

        if token:

            token_members[
                "IDENTITY:" + token
            ].add(digest)

    # Preserve pre-existing detector patient groups.
    if pd.notna(row.patient_group):

        token = str(row.patient_group).strip()

        if token:

            token_members[
                "DETECTOR_GROUP:"
                + str(row.detector_group)
                + ":"
                + token
            ].add(digest)


for members in token_members.values():

    members = sorted(members)

    if len(members) > 1:

        for digest in members[1:]:

            union_group(members[0], digest)


images["global_patient_group"] = [

    find(digest)

    for digest in images.sha256
]

global_groups = dict(zip(

    images.sha256,

    images.global_patient_group
))

print(
    "Global patient/identity groups:",
    images.global_patient_group.nunique()
)


# ==================================================
# Preserve original primary detector folds.
#
# These folds are already used for the Detector MIX
# OOF calibration and evaluation.
# ==================================================

modern = cohorts["MODERN_COMMON"].copy()

modern["global_patient_group"] = (

    modern.sha256.map(global_groups)
)

modern["cam_fold"] = modern.fold.astype(int)

primary_group_fold_counts = (

    modern.groupby("global_patient_group")
    .cam_fold.nunique()
)

assert primary_group_fold_counts.le(1).all(), (
    "Existing detector folds conflict with newly "
    "combined patient/identity groups. Review required."
)

primary_fold_map = dict(zip(

    modern.sha256,

    modern.cam_fold
))

assert set(primary_fold_map.values()) == {
    1, 2, 3, 4, 5
}

print("Primary Detector OOF fold compatibility: PASS")


# ==================================================
# Assign group-consistent folds for extended cohorts.
#
# Extended cohort folds are evaluated separately.
# They are not independent from primary cohort data.
# ==================================================

def assign_extended_folds(frame):

    frame = frame.copy().reset_index(drop=True)

    frame["global_patient_group"] = (

        frame.sha256.map(global_groups)
    )

    frame["cam_fold"] = -1

    splitter = StratifiedGroupKFold(

        n_splits=FOLDS,

        shuffle=True,

        random_state=SEED
    )

    for fold, (_, heldout) in enumerate(

        splitter.split(

            np.zeros(len(frame)),

            frame.label.astype(int),

            frame.global_patient_group
        ),

        1
    ):

        frame.loc[
            heldout,
            "cam_fold"
        ] = fold

    assert frame.cam_fold.gt(0).all()

    assert (

        frame.groupby("global_patient_group")
        .cam_fold.nunique() == 1

    ).all()

    return frame


for name in cohorts:

    frame = cohorts[name].copy()

    frame["global_patient_group"] = (

        frame.sha256.map(global_groups)
    )

    if name in {

        "ALL_MODELS",

        "MODERN_COMMON",

        "FUSION_COMMON"

    }:

        frame["cam_fold"] = (

            frame.sha256.map(primary_fold_map)
        )

        assert frame.cam_fold.notna().all()

        frame["cam_fold"] = (

            frame.cam_fold.astype(int)
        )

    else:

        frame = assign_extended_folds(frame)

    assert (

        frame.groupby("global_patient_group")
        .cam_fold.nunique() == 1

    ).all()

    cohorts[name] = frame


# ==================================================
# Save frozen manifests.
# ==================================================

manifest_info = {}

fold_records = []

for name, frame in cohorts.items():

    path = OUT / f"{name}_validation.csv"

    frame = frame.sort_values("sha256")

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    manifest_info[name] = {

        "path": str(path),

        "sha256": sha256_file(path),

        "images": len(frame),

        "positive": int(frame.label.sum()),

        "negative": int(frame.label.eq(0).sum()),

        "models": model_groups[name],

        "patient_groups":

            int(
                frame.global_patient_group.nunique()
            ),

        "known_patient_images":

            int(
                frame.patient_metadata_available.sum()
            )
    }

    for fold, rows in frame.groupby("cam_fold"):

        fold_records.append({

            "cohort": name,

            "fold": int(fold),

            "images": len(rows),

            "positive": int(rows.label.sum()),

            "negative": int(rows.label.eq(0).sum()),

            "patient_groups":

                rows.global_patient_group.nunique()
        })


fold_table = pd.DataFrame(fold_records)

fold_path = OUT / "fold_distribution.csv"

fold_table.to_csv(

    fold_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nFROZEN COHORTS")

for name, entry in manifest_info.items():

    print(

        f"{name:<20}"

        f" | images={entry['images']:>4}"

        f" | positive={entry['positive']:>4}"

        f" | models={len(entry['models']):>2}"

        f" | groups={entry['patient_groups']:>4}"
    )

print("\nFOLD DISTRIBUTION")

print(fold_table.to_string(index=False))


# ==================================================
# Build deduplicated CAM inference job registry.
# ==================================================

jobs = {}

for name, frame in cohorts.items():

    for model_id in model_groups[name]:

        for row in frame.itertuples(index=False):

            key = (model_id, row.sha256)

            if key not in jobs:

                jobs[key] = {

                    "model_id": model_id,

                    "sha256": row.sha256,

                    "image_path": row.image_path,

                    "label": int(row.label),

                    "source": row.source,

                    "width": int(row.width),

                    "height": int(row.height),

                    "global_patient_group":
                        row.global_patient_group,

                    "evaluation_boxes_json":
                        row.evaluation_boxes_json,

                    "cohorts": set()
                }

            jobs[key]["cohorts"].add(name)


job_records = []

for index, (_, item) in enumerate(

    sorted(jobs.items()),

    1
):

    item = item.copy()

    item["job_id"] = f"CAM_{index:06d}"

    item["cohorts"] = ";".join(
        sorted(item["cohorts"])
    )

    job_records.append(item)

jobs = pd.DataFrame(job_records)

jobs = jobs.merge(

    inventory[[
        "model_id",
        "architecture",
        "group"
    ]],

    on="model_id",

    validate="many_to_one"
)

assert not jobs.duplicated([

    "model_id",
    "sha256"

]).any()

assert not (set(jobs.sha256) & protected_sha)

assert jobs.model_id.nunique() == 37

assert len(jobs) == 12417

assert int(jobs.label.sum()) == 5039

job_path = OUT / "cam_inference_jobs.csv"

jobs.to_csv(

    job_path,

    index=False,

    encoding="utf-8-sig"
)

positive_jobs = jobs[jobs.label.eq(1)]

positive_path = OUT / "cam_positive_jobs.csv"

positive_jobs.to_csv(

    positive_path,

    index=False,

    encoding="utf-8-sig"
)

print("\nCAM INFERENCE JOBS")

job_summary = jobs.groupby(

    "architecture"

).agg(

    models=("model_id", "nunique"),

    jobs=("job_id", "size"),

    positive=("label", "sum")

).reset_index()

job_summary["negative"] = (

    job_summary.jobs - job_summary.positive
)

print(job_summary.to_string(index=False))

print("\nTotal jobs:", len(jobs))

print("Positive jobs:", len(positive_jobs))

print("Negative jobs:", int(jobs.label.eq(0).sum()))


# ==================================================
# Save unique image manifest.
# ==================================================

image_path = OUT / "unique_validation_images.csv"

images.to_csv(

    image_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Freeze research data.
# ==================================================

lock = {

    "status": "FROZEN",

    "component": "GRADCAM_VALIDATION",

    "version": "1.0",

    "frozen_at_utc":

        datetime.now(
            timezone.utc
        ).isoformat(),

    "primary_cohort": "MODERN_COMMON",

    "fusion_cohort": "FUSION_COMMON",

    "cohorts": manifest_info,

    "classifier_models": 37,

    "unique_images": len(images),

    "unique_positive_images":

        int(images.label.sum()),

    "unique_negative_images":

        int(images.label.eq(0).sum()),

    "cam_jobs": len(jobs),

    "positive_cam_jobs": len(positive_jobs),

    "negative_cam_jobs":

        int(jobs.label.eq(0).sum()),

    "folds": FOLDS,

    "seed": SEED,

    "primary_folds_preserved": True,

    "extended_folds_independently_assigned": True,

    "patient_group_integrity_pass": True,

    "protected_test_sha256_overlap": 0,

    "known_identity_overlap_audit_complete": True,

    "available_patient_token_audit_complete": True,

    "full_patient_independence_established": False,

    "full_visual_independence_established": False,

    "new_visual_duplicate_search_performed": False,

    "patient_token_semantic_equivalence_verified": False,

    "cohorts_statistically_independent": False,

    "historical_model_selection_exposure": True,

    "validation_is_independent_test": False,

    "test_images_used": False,

    "image_pixels_opened": False,

    "dependencies": dependencies,

    "audit_report_sha256":

        sha256_file(audit_report_path),

    "classifier_inventory_sha256":

        sha256_file(inventory_path),

    "protected_metadata_sha256":

        sha256_file(protected_path),

    "inference_jobs": {

        "path": str(job_path),

        "sha256": sha256_file(job_path)
    },

    "positive_jobs": {

        "path": str(positive_path),

        "sha256": sha256_file(positive_path)
    },

    "unique_image_manifest": {

        "path": str(image_path),

        "sha256": sha256_file(image_path)
    },

    "fold_distribution_sha256":

        sha256_file(fold_path)
}

temporary = OUT / "_FROZEN.tmp"

temporary.write_text(

    json.dumps(

        lock,

        indent=2,

        allow_nan=False

    ),

    encoding="utf-8"
)

temporary.replace(LOCK)

assert read_json(LOCK)["status"] == "FROZEN"

report = {

    "status": "GRADCAM_VALIDATION_FROZEN",

    "cohorts": len(cohorts),

    "classifier_models": 37,

    "unique_images": len(images),

    "positive_images": int(images.label.sum()),

    "negative_images": int(images.label.eq(0).sum()),

    "cam_inference_jobs": len(jobs),

    "positive_cam_jobs": len(positive_jobs),

    "negative_cam_jobs": int(jobs.label.eq(0).sum()),

    "primary_folds_preserved": True,

    "patient_group_integrity_pass": True,

    "protected_test_overlap": 0,

    "test_images_used": False,

    "gradcam_validation_frozen": True,

    "gradcam_component_frozen": False,

    "frozen_lock_sha256": sha256_file(LOCK)
}

(OUT / "freeze_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nFROZEN LOCK:", LOCK)

print("\nGRAD-CAM VALIDATION SUCCESSFULLY FROZEN")

