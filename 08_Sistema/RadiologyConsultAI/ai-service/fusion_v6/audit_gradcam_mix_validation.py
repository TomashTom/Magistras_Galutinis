import json
import hashlib

from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"
DET = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"

GRAD = EXP / "results/gradcam_mix_v1"

OUT = GRAD / "validation_audit"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("GRAD-CAM MIX - COMMON VALIDATION AUDIT")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


# ==================================================
# Verify frozen components and inventory.
# ==================================================

inventory_report = read_json(
    GRAD / "inventory/inventory_report.json"
)

assert inventory_report["status"] == (
    "GRADCAM_MIX_INVENTORY_COMPLETE"
)

for name, root in {

    "classifier": CLS,

    "detector": DET,

    "anatomy": ANA

}.items():

    path = root / "final_component/_FROZEN.json"

    assert read_json(path)["status"] == "FROZEN"

    assert sha256_file(path) == (
        inventory_report["frozen_components"]
        [name]["sha256"]
    )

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

config = read_json(
    CLS / "final_component/classifier_mix_config.json"
)

mix_b = config["methods"]["MIX_B"]["models"]

assert len(mix_b) == 8

groups = {

    "ALL_37":
        inventory.model_id.tolist(),

    "MODERN_20":

        inventory.loc[
            inventory.group.isin(["V4", "V5"]),
            "model_id"
        ].tolist(),

    "MIX_B_8":
        mix_b,

    "V4_10":

        inventory.loc[
            inventory.group.eq("V4"),
            "model_id"
        ].tolist(),

    "V5_10":

        inventory.loc[
            inventory.group.eq("V5"),
            "model_id"
        ].tolist(),

    "DENSENET_25":

        inventory.loc[
            inventory.architecture.eq("DenseNet161"),
            "model_id"
        ].tolist(),

    "HETEROGENEOUS_12":

        inventory.loc[
            inventory.architecture.ne("DenseNet161"),
            "model_id"
        ].tolist()
}

print("\nMODEL GROUPS")

for name, models in groups.items():

    print(f"{name:<25} {len(models):>3}")


# ==================================================
# Existing classifier dataset provenance.
# ==================================================

links_path = (
    CLS / "dataset_links_final"
    / "final_model_dataset_links.csv"
)

links = pd.read_csv(links_path)

assert set(links.model_id) == (
    set(inventory.model_id)
)

print("\nCLASSIFIER DATASET LINK COLUMNS")
print(links.columns.tolist())

train_hashes = {}
valid_hashes = {}

dataset_cache = {}

manifest_records = []

for model_id in inventory.model_id:

    train_hashes[model_id] = set()
    valid_hashes[model_id] = set()

    rows = links[
        links.model_id.eq(model_id)
    ]

    assert len(rows) >= 2

    for row in rows.itertuples(index=False):

        split = str(row.split).upper()

        path = Path(row.csv_path)

        if not path.is_absolute():
            path = EXP / path

        assert path.is_file(), str(path)

        cache_key = str(path.resolve())

        if cache_key not in dataset_cache:

            frame = pd.read_csv(
                path,
                dtype={"sha256": str}
            )

            assert "sha256" in frame.columns

            assert frame.sha256.notna().all()

            hashes = set(
                frame.sha256.astype(str)
                .str.lower()
            )

            dataset_cache[cache_key] = {

                "sha256":
                    sha256_file(path),

                "hashes":
                    hashes,

                "columns":
                    frame.columns.tolist(),

                "rows":
                    len(frame)
            }

        cached = dataset_cache[cache_key]

        assert cached["sha256"] == (
            row.csv_sha256
        )

        if split == "TRAIN":

            train_hashes[model_id].update(
                cached["hashes"]
            )

        elif split in {"VALID", "VAL"}:

            valid_hashes[model_id].update(
                cached["hashes"]
            )

        manifest_records.append({

            "model_id": model_id,

            "split": split,

            "path": str(path),

            "sha256": cached["sha256"],

            "rows": cached["rows"],

            "unique_images":
                len(cached["hashes"]),

            "columns":
                ";".join(cached["columns"])
        })

    assert train_hashes[model_id]
    assert valid_hashes[model_id]

pd.DataFrame(manifest_records).to_csv(

    OUT / "classifier_dataset_manifest_audit.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nClassifier dataset provenance: PASS")

print(
    "Unique manifests:",
    len(dataset_cache)
)


# ==================================================
# Protected test identities.
# ==================================================

protected_path = (

    CLS / "optimization_validation"
    / "protected_test_identities.csv"
)

protected = pd.read_csv(

    protected_path,

    dtype={"sha256": str}
)

protected_sha = set(
    protected.sha256.astype(str).str.lower()
)

print("\nPROTECTED TEST SETS")

print(

    protected.groupby("test_set")

    .sha256.nunique()

    .to_string()
)

print(
    "Unique protected images:",
    len(protected_sha)
)


# ==================================================
# Existing detector identity audit.
# ==================================================

identity_path = (

    DET / "duplicate_decisions_final"
    / "final_detector_identity_registry.csv"
)

identity = pd.read_csv(

    identity_path,

    dtype={"sha256": str}
)

assert identity.sha256.is_unique


def as_bool(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    assert values.isin(
        ["true", "false", "1", "0"]
    ).all()

    return values.isin(
        ["true", "1"]
    )


blocked = set(

    identity.loc[

        as_bool(
            identity.blocked_from_optimization
        ),

        "sha256"
    ]
)

protected_all = (
    protected_sha | blocked
)

identity_map = identity.set_index(
    "sha256"
).to_dict("index")

print("\nProtected and blocked SHA:", len(protected_all))


# ==================================================
# Detector / Anatomy clean validation groups.
# ==================================================

det_lock_path = (

    DET / "anatomy_integration"
    / "validation_final"
    / "_FROZEN.json"
)

det_lock = read_json(det_lock_path)

assert det_lock["status"] == "FROZEN"

det_groups = {}

for group_name, entry in (
    det_lock["groups"].items()
):

    path = Path(entry["path"])

    assert sha256_file(path) == entry["sha256"]

    frame = pd.read_csv(

        path,

        dtype={"sha256": str}
    )

    assert frame.sha256.is_unique

    assert "evaluation_boxes_json" in frame.columns

    frame["audit_group"] = group_name

    det_groups[group_name] = frame

print("\nDETECTOR / ANATOMY VALIDATION GROUPS")

for name, frame in det_groups.items():

    print(

        f"{name:<40}"

        f" | images={len(frame):>4}"

        f" | positive={frame.label.astype(int).sum():>4}"
    )


# ==================================================
# Existing classifier optimization validation groups.
# ==================================================

cls_valid_dir = CLS / "optimization_validation"

cls_manifests = {}

for path in sorted(
    cls_valid_dir.glob("*_optimization.csv")
):

    frame = pd.read_csv(

        path,

        dtype={"sha256": str}
    )

    assert "sha256" in frame.columns

    name = path.stem.replace(
        "_optimization", ""
    )

    cls_manifests[name] = frame

print("\nCLASSIFIER OPTIMIZATION GROUPS")

for name, frame in cls_manifests.items():

    print(

        f"{name:<35}"

        f" | unique images={frame.sha256.nunique()}"
    )


# ==================================================
# Build exact-hash overlap audit.
#
# Important:
# This is a preliminary audit, not the final
# patient/identity-independent validation lock.
# ==================================================

audit_records = []

eligible_records = []

for det_group, frame in det_groups.items():

    for group_name, models in groups.items():

        group_train = set().union(

            *[
                train_hashes[m]
                for m in models
            ]
        )

        group_valid = set().union(

            *[
                valid_hashes[m]
                for m in models
            ]
        )

        for row in frame.itertuples(index=False):

            digest = row.sha256

            label = int(row.label)

            boxes = json.loads(
                row.evaluation_boxes_json
            )

            train_overlap = digest in group_train

            protected_overlap = (
                digest in protected_all
            )

            own_valid = digest in group_valid

            has_boxes = len(boxes) > 0

            annotation_valid = (

                has_boxes
                if label == 1
                else not has_boxes
            )

            eligible_exact = (

                not train_overlap

                and not protected_overlap

                and annotation_valid
            )

            info = identity_map.get(
                digest,
                {}
            )

            audit_records.append({

                "detector_group":
                    det_group,

                "classifier_group":
                    group_name,

                "sha256":
                    digest,

                "label":
                    label,

                "source":
                    row.source,

                "exact_classifier_train_overlap":
                    train_overlap,

                "protected_or_blocked_overlap":
                    protected_overlap,

                "appears_in_classifier_valid":
                    own_valid,

                "annotation_valid":
                    annotation_valid,

                "bbox_count":
                    len(boxes),

                "exact_eligible":
                    eligible_exact,

                "patient_known":
                    info.get("patient_known"),

                "image_identity":
                    info.get("image_identity"),

                "patients":
                    info.get("patients")
            })

            if eligible_exact:

                eligible_records.append({

                    "detector_group":
                        det_group,

                    "classifier_group":
                        group_name,

                    "sha256":
                        digest,

                    "label":
                        label,

                    "source":
                        row.source,

                    "image_path":
                        row.image_path,

                    "evaluation_boxes_json":
                        row.evaluation_boxes_json,

                    "width":
                        int(row.width),

                    "height":
                        int(row.height),

                    "patient_group":
                        row.patient_group,

                    "fold":
                        int(row.fold)
                })

audit = pd.DataFrame(audit_records)

audit.to_csv(

    OUT / "all_exact_overlap_audit.csv",

    index=False,

    encoding="utf-8-sig"
)

eligible_df = pd.DataFrame(
    eligible_records
)

eligible_df.to_csv(

    OUT / "preliminary_eligible_cases.csv",

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Summarize potential common validation sets.
# ==================================================

summary_records = []

for (det_group, cls_group), frame in (
    audit.groupby(
        ["detector_group", "classifier_group"]
    )
):

    clean = frame[
        frame.exact_eligible
    ]

    summary_records.append({

        "detector_group":
            det_group,

        "classifier_group":
            cls_group,

        "models":
            len(groups[cls_group]),

        "original_images":
            len(frame),

        "original_positive":
            int(frame.label.sum()),

        "classifier_train_overlap":
            int(
                frame.exact_classifier_train_overlap.sum()
            ),

        "protected_overlap":
            int(
                frame.protected_or_blocked_overlap.sum()
            ),

        "eligible_images":
            len(clean),

        "eligible_positive":
            int(clean.label.sum()),

        "eligible_negative":
            int(clean.label.eq(0).sum())
    })

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(

    OUT / "common_validation_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nCOMMON VALIDATION - EXACT HASH AUDIT")

print(
    summary.to_string(index=False)
)


# ==================================================
# Cross-component validation overlap.
# ==================================================

overlap_records = []

for det_group, det_frame in (
    det_groups.items()
):

    det_sha = set(det_frame.sha256)

    for cls_group, cls_frame in (
        cls_manifests.items()
    ):

        cls_sha = set(
            cls_frame.sha256
        )

        common = det_sha & cls_sha

        common_frame = det_frame[
            det_frame.sha256.isin(common)
        ]

        overlap_records.append({

            "detector_group":
                det_group,

            "classifier_validation_group":
                cls_group,

            "detector_images":
                len(det_sha),

            "classifier_images":
                len(cls_sha),

            "common_images":
                len(common),

            "common_positive":
                int(
                    common_frame.label.sum()
                ),

            "common_negative":
                int(
                    common_frame.label.eq(0).sum()
                )
        })

overlap = pd.DataFrame(
    overlap_records
)

overlap.to_csv(

    OUT / "cross_component_validation_overlap.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nCROSS-COMPONENT VALIDATION OVERLAP")

print(

    overlap.loc[

        overlap.common_images.gt(0)

    ].to_string(index=False)
)


# ==================================================
# Final summary.
# ==================================================

report = {

    "status":
        "GRADCAM_PRELIMINARY_VALIDATION_AUDIT_COMPLETE",

    "classifier_models":
        len(inventory),

    "classifier_model_groups":
        len(groups),

    "unique_classifier_manifests":
        len(dataset_cache),

    "detector_validation_groups":
        len(det_groups),

    "classifier_validation_groups":
        len(cls_manifests),

    "protected_unique_images":
        len(protected_sha),

    "protected_or_blocked_images":
        len(protected_all),

    "audit_records":
        len(audit),

    "eligible_case_records":
        len(eligible_df),

    "exact_hash_audit_complete":
        True,

    "patient_overlap_audit_complete":
        False,

    "visual_identity_audit_complete":
        False,

    "final_gradcam_validation_frozen":
        False,

    "image_pixels_opened":
        False,

    "test_images_used":
        False,

    "model_weights_modified":
        False,

    "new_model_training":
        False
}

(OUT / "preliminary_validation_audit_report.json").write_text(

    json.dumps(
        report,
        indent=2
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        report,
        indent=2
    )
)

print("\nRESULTS:", OUT)

