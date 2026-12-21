import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

CLS = RESULTS / "classifier_mix_v1"
DET = RESULTS / "detector_mix_v1"
ANA = RESULTS / "anatomy_mix_v1"
CAM = RESULTS / "gradcam_mix_v1"

OUT = RESULTS / "fusion_v6" / "validation_preparation"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

print("=" * 90)
print("FUSION V6 - VALIDATION PREPARATION")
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
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def file_entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha256_file(path)
    }


# ==================================================
# Verify all four frozen components.
# ==================================================

COMPONENTS = {

    "classifier": (
        CLS / "final_component"
    ),

    "detector": (
        DET / "final_component"
    ),

    "anatomy": (
        ANA / "final_component"
    ),

    "gradcam": (
        CAM / "final_component"
    )
}

EXPECTED_HASHES = {

    "classifier":
        "fa33f02834a5427fec3b7bb4a24032a395352041e638c67825701b3cccfad27a",

    "detector":
        "4219692cb2938753b2d0146bfee38fec79008c3a5bba59d38418a5f7bd3d7155",

    "anatomy":
        "2dd459a1b1b367d5f6ee212c7ff1d058195683bb6e9247e8daa1d5956c7aef37",

    "gradcam":
        "b5a1c23c2cb08cff0fb9603709377144f92becd9ecd7f8b99b9114ca0a7e9a7b"
}

locks = {}
dependencies = {}

for name, folder in COMPONENTS.items():

    path = folder / "_FROZEN.json"

    assert path.is_file(), path

    assert sha256_file(path) == (
        EXPECTED_HASHES[name]
    ), name

    lock = read_json(path)

    assert lock["status"] == "FROZEN"

    locks[name] = lock
    dependencies[name] = file_entry(path)

    print(
        f"{name.upper():15s} FROZEN: PASS"
    )


# ==================================================
# Frozen CAM validation manifest.
# ==================================================

validation_path = (
    CAM / "validation_final"
    / "_FROZEN.json"
)

validation = read_json(
    validation_path
)

assert validation["status"] == "FROZEN"

assert sha256_file(validation_path) == (
    locks["gradcam"]["validation_lock"]["sha256"]
)

entry = validation["cohorts"]["MODERN_COMMON"]

assert sha256_file(entry["path"]) == (
    entry["sha256"]
)

valid = pd.read_csv(
    entry["path"],
    dtype={"sha256": str}
)

assert len(valid) == 154
assert valid.sha256.is_unique

assert valid.label.eq(1).sum() == 46
assert valid.label.eq(0).sum() == 108

DIGESTS = set(valid.sha256)

print("\nCOMMON VALIDATION COHORT")
print("Images:", len(valid))
print("Positive:", valid.label.eq(1).sum())
print("Negative:", valid.label.eq(0).sum())

print(
    "Patient / identity groups:",
    valid.global_patient_group.nunique()
)

print("\nSOURCE DISTRIBUTION")

print(
    valid.groupby(
        ["source", "label"]
    ).size().to_string()
)


# ==================================================
# Verify patient-group separation.
# ==================================================

fold_group_counts = valid.groupby(
    "global_patient_group"
).cam_fold.nunique()

assert fold_group_counts.eq(1).all()

print("\nPatient-group split integrity: PASS")


# ==================================================
# Verify CAM prediction artifacts.
# ==================================================

cam_artifact_path = (
    CAM / "final_component"
    / "full_valid_verification"
    / "prediction_artifact_manifest.csv"
)

assert sha256_file(cam_artifact_path) == (
    locks["gradcam"][
        "prediction_artifact_manifest"
    ]["sha256"]
)

cam_artifacts = pd.read_csv(
    cam_artifact_path,
    dtype={"sha256": str}
)

assert len(cam_artifacts) == 154
assert cam_artifacts.sha256.is_unique
assert set(cam_artifacts.sha256) == DIGESTS

cam_lookup = cam_artifacts.set_index(
    "sha256"
)

CAM_METHODS = {
    "CAM_A", "CAM_B", "CAM_C",
    "CAM_D", "CAM_E", "CAM_F", "CAM_G"
}

cam_checks = 0

for row in cam_artifacts.itertuples(index=False):

    assert sha256_file(row.heatmap_path) == (
        row.heatmap_sha256
    )

    assert sha256_file(row.points_path) == (
        row.points_sha256
    )

    payload = read_json(row.points_path)

    assert payload["sha256"] == row.sha256

    assert payload["coordinate_frame"] == (
        "ORIGINAL_IMAGE_NORMALIZED"
    )

    assert set(payload["methods"]) == CAM_METHODS

    for method in CAM_METHODS:

        points = payload["methods"][method]["points"]

        for point in points:

            assert 0 <= float(point["x"]) <= 1
            assert 0 <= float(point["y"]) <= 1

    cam_checks += 2

assert cam_checks == 308

print("CAM prediction artifacts: 308/308 PASS")


# ==================================================
# Verify anatomy masks.
# ==================================================

anatomy_cache = (
    DET / "anatomy_integration"
    / "inference"
)

anatomy_records = []

for row in valid.itertuples(index=False):

    mask_path = (
        anatomy_cache / "masks"
        / f"{row.sha256}.npz"
    )

    diag_path = (
        anatomy_cache / "diagnostics"
        / f"{row.sha256}.json"
    )

    diag = read_json(diag_path)

    assert diag["sha256"] == row.sha256
    assert diag["method"] == "MIX_E"

    assert diag["component_lock_sha256"] == (
        EXPECTED_HASHES["anatomy"]
    )

    assert sha256_file(mask_path) == (
        diag["mask_file_sha256"]
    )

    with np.load(
        mask_path,
        allow_pickle=False
    ) as data:

        masks = data["masks"].astype(bool)
        union = data["union_mask"].astype(bool)

    assert masks.shape == (
        3, int(row.height), int(row.width)
    )

    assert union.shape == (
        int(row.height), int(row.width)
    )

    assert np.array_equal(
        masks.any(axis=0),
        union
    )

    anatomy_records.append({

        "sha256": row.sha256,

        "anatomy_available": bool(union.any()),

        "anatomy_mask_path": str(mask_path),

        "anatomy_mask_sha256":
            sha256_file(mask_path),

        "anatomy_diagnostics_path":
            str(diag_path),

        "anatomy_diagnostics_sha256":
            sha256_file(diag_path)
    })

anatomy = pd.DataFrame(anatomy_records)

assert len(anatomy) == 154

print("Anatomy masks: 154/154 PASS")

print(
    "Anatomy available:",
    anatomy.anatomy_available.sum()
)


# ==================================================
# Verify classifier prediction coverage.
# ==================================================

classifier_path = (
    CLS / "inference_corrected"
    / "all_classifier_predictions.csv"
)

classifier = pd.read_csv(
    classifier_path,
    dtype={"sha256": str}
)

B_MODELS = [

    "V4_ConvNeXtTiny",
    "V4_EfficientNetV2S",
    "V4_ResNet50",
    "V4_SwinTiny",

    "V5_ConvNeXtTiny",
    "V5_EfficientNetV2S",
    "V5_ResNet50",
    "V5_SwinTiny"
]

classifier = classifier[

    classifier.sha256.isin(DIGESTS)

    & classifier.model_id.isin(B_MODELS)

].copy()

assert len(classifier) == 154 * 8

assert not classifier.duplicated([
    "sha256",
    "model_id"
]).any()

assert classifier.groupby(
    "sha256"
).size().eq(8).all()

assert classifier.probability.between(
    0, 1
).all()

assert np.isfinite(
    classifier.logit
).all()

label_lookup = valid.set_index(
    "sha256"
).label

assert classifier.label.eq(
    classifier.sha256.map(label_lookup)
).all()

classifier_output = (
    OUT / "classifier_b_individual_predictions.csv"
)

classifier.to_csv(
    classifier_output,
    index=False,
    encoding="utf-8-sig"
)

print("Classifier MIX B predictions: 1232/1232 PASS")


# ==================================================
# Detector live prediction files.
# ==================================================

detector_live = (
    DET / "final_component"
    / "full_valid_gpu_verification"
)

individual_dir = (
    detector_live / "live_individual_predictions"
)

fused_dir = (
    detector_live / "live_predictions"
)

DETECTOR_MODELS = [

    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

detector_records = []


def verify_detector_file(path):

    path = Path(path).resolve()

    if path.parent.name == "live_individual_predictions":

        artifact_key = "live_individual_" + path.stem

    elif path.parent.name == "live_predictions":

        artifact_key = "live_fused_" + path.stem

    else:

        raise RuntimeError(
            f"Unexpected detector prediction path: {path}"
        )

    artifact = locks["detector"]["artifact_hashes"][artifact_key]

    assert Path(artifact["path"]).resolve() == path, artifact_key

    assert sha256_file(path) == artifact["sha256"], artifact_key

    print(f"Frozen artifact {artifact_key}: PASS")

    seen = set()

    total_boxes = 0
    nonempty_images = 0

    with Path(path).open(
        "r",
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            digest = record["sha256"]

            if path.parent.name == "live_individual_predictions":

                assert record["model_id"] == path.stem

            assert digest not in seen

            seen.add(digest)

            assert record["coordinate_frame"] == (
                "NORMALIZED_XYXY"
            )

            boxes = np.asarray(
                record["boxes"],
                dtype=np.float64
            ).reshape(-1, 4)

            scores = np.asarray(
                record["scores"],
                dtype=np.float64
            ).reshape(-1)

            assert len(boxes) == len(scores)

            assert np.isfinite(boxes).all()
            assert np.isfinite(scores).all()

            assert (
                (boxes >= -1e-6)
                & (boxes <= 1.000001)
            ).all()

            assert boxes[:, 2].__ge__(
                boxes[:, 0]
            ).all()

            assert boxes[:, 3].__ge__(
                boxes[:, 1]
            ).all()

            total_boxes += len(boxes)

            nonempty_images += int(
                len(boxes) > 0
            )

    assert seen == DIGESTS, path

    return {

        "images": len(seen),

        "total_boxes": total_boxes,

        "nonempty_images": nonempty_images,

        **file_entry(path)
    }


for model in DETECTOR_MODELS:

    path = individual_dir / f"{model}.jsonl"

    assert path.is_file(), path

    record = {

        "prediction_type": "INDIVIDUAL",

        "model": model,

        **verify_detector_file(path)
    }

    detector_records.append(record)

    print(
        f"{model:28s}"
        f" | images={record['images']}"
        f" | boxes={record['total_boxes']}"
    )


# ==================================================
# Discover and verify fused detector outputs.
# ==================================================

fused_paths = sorted(
    fused_dir.glob("*.jsonl")
)

assert fused_paths, fused_dir

for path in fused_paths:

    record = {

        "prediction_type": "FUSED",

        "model": path.stem,

        **verify_detector_file(path)
    }

    detector_records.append(record)

    print(
        f"{path.stem:28s}"
        f" | images={record['images']}"
        f" | boxes={record['total_boxes']}"
    )

detector_registry = pd.DataFrame(
    detector_records
)

detector_registry_path = (
    OUT / "detector_prediction_registry.csv"
)

detector_registry.to_csv(

    detector_registry_path,

    index=False,

    encoding="utf-8-sig"
)

print("Detector prediction coverage: PASS")


# ==================================================
# Protected TEST identity check.
# ==================================================

protected_path = (

    CLS / "optimization_validation"

    / "protected_test_identities.csv"
)

protected = pd.read_csv(

    protected_path,

    dtype={"sha256": str}
)

protected_hashes = set(
    protected.sha256.dropna()
)

protected_overlap = (
    DIGESTS & protected_hashes
)

assert not protected_overlap

print("Protected TEST exact-hash overlap: 0")


# ==================================================
# Build unified Fusion validation manifest.
# ==================================================

manifest = valid[[

    "sha256",

    "label",

    "source",

    "image_path",

    "width",

    "height",

    "global_patient_group",

    "cam_fold",

    "evaluation_boxes_json"

]].copy()

manifest = manifest.merge(

    cam_artifacts.drop(columns="label"),

    on="sha256",

    validate="one_to_one"
)

manifest = manifest.merge(

    anatomy,

    on="sha256",

    validate="one_to_one"
)

assert len(manifest) == 154

assert manifest.sha256.is_unique

manifest = manifest.sort_values(
    "sha256"
).reset_index(drop=True)

manifest_path = (
    OUT / "fusion_v6_validation_manifest.csv"
)

manifest.to_csv(

    manifest_path,

    index=False,

    encoding="utf-8-sig"
)


# ==================================================
# Final preparation report.
# ==================================================

report = {

    "status":
        "FUSION_V6_VALIDATION_PREPARED",

    "frozen_components": dependencies,

    "frozen_component_count": 4,

    "primary_cohort": "MODERN_COMMON",

    "validation_images": 154,

    "positive_images": 46,

    "negative_images": 108,

    "patient_identity_groups":
        int(valid.global_patient_group.nunique()),

    "folds":
        int(valid.cam_fold.nunique()),

    "patient_group_split_integrity": True,

    "cam_artifact_checks": cam_checks,

    "anatomy_mask_checks": len(anatomy),

    "anatomy_available_images":
        int(anatomy.anatomy_available.sum()),

    "classifier_prediction_records":
        len(classifier),

    "classifier_b_models": B_MODELS,

    "detector_individual_models":
        DETECTOR_MODELS,

    "detector_fused_methods": [
        path.stem for path in fused_paths
    ],

    "detector_prediction_files":
        len(detector_registry),

    "detector_frozen_artifact_checks":
        len(detector_registry),

    "detector_frozen_artifact_hashes_verified": True,

    "protected_test_exact_overlap": 0,

    "validation_manifest":
        file_entry(manifest_path),

    "classifier_predictions":
        file_entry(classifier_output),

    "detector_prediction_registry":
        file_entry(detector_registry_path),

    "cam_validation_lock":
        file_entry(validation_path),

    "protected_test_registry":
        file_entry(protected_path),

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "independent_evaluation": False,

    "fusion_algorithm_selected": False,

    "fusion_component_frozen": False,

    "runtime_seconds":
        time.perf_counter() - START
}

report_path = (
    OUT / "fusion_validation_preparation_report.json"
)

report_path.write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

