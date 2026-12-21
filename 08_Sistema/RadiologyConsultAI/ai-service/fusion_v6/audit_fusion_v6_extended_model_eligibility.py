import json
import hashlib

from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
CAM = RESULTS / "gradcam_mix_v1"

AUDIT = FUSION / "extended_validation_audit"

OUT = FUSION / "extended_model_eligibility"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("FUSION V6 - EXTENDED MODEL ELIGIBILITY")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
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
# Verify previous extended validation audit.
# ==================================================

audit_path = (
    AUDIT / "extended_validation_audit_report.json"
)

audit = read_json(audit_path)

assert audit["status"] == (
    "FUSION_V6_EXTENDED_VALIDATION_AUDIT_COMPLETE"
)

assert audit["primary_exact_overlap"] == 0
assert audit["primary_group_overlap"] == 0

additional_path = verify(
    audit["additional_candidates"]
)

additional = pd.read_csv(
    additional_path,
    dtype={"sha256": str}
)

assert len(additional) == 762
assert additional.sha256.is_unique

print("Additional validation candidates: PASS")


# ==================================================
# Verify frozen CAM cohort definitions.
# ==================================================

lock_path = verify(
    audit["cam_validation_lock"]
)

lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

cohorts = lock["cohorts"]

primary = pd.read_csv(

    verify(cohorts["MODERN_COMMON"]),

    dtype={"sha256": str}
)

assert len(primary) == 154

assert not (

    set(primary.sha256)

    & set(additional.sha256)
)

assert not (

    set(primary.global_patient_group)

    & set(additional.global_patient_group)
)

print("Primary group separation: PASS")


# ==================================================
# Load verified model inference eligibility jobs.
#
# These represent previously established
# model-specific validation eligibility.
# ==================================================

jobs_path = verify(
    lock["inference_jobs"]
)

jobs = pd.read_csv(

    jobs_path,

    dtype={"sha256": str}
)

assert {
    "sha256",
    "model_id"
} <= set(jobs.columns)

jobs = jobs.drop_duplicates([
    "sha256",
    "model_id"
])

jobs = jobs[
    jobs.sha256.isin(additional.sha256)
].copy()

model_eligibility = {

    digest: set(frame.model_id)

    for digest, frame

    in jobs.groupby("sha256")
}

print("Model-specific validation registry: PASS")

print(
    "Additional image/model pairs:",
    len(jobs)
)


# ==================================================
# Define exact model dependencies.
# ==================================================

B_MODELS = {

    "V4_ConvNeXtTiny",

    "V4_EfficientNetV2S",

    "V4_ResNet50",

    "V4_SwinTiny",

    "V5_ConvNeXtTiny",

    "V5_EfficientNetV2S",

    "V5_ResNet50",

    "V5_SwinTiny"
}

CD_MODELS = {

    "V4_ConvNeXtTiny",

    "V5_ConvNeXtTiny",

    "V5_SwinTiny",

    "V5_DenseNet_D"
}

METHODS = {

    "CAM_A": {
        "V5_DenseNet_D"
    },

    "CAM_B": {
        "V5_DenseNet_B"
    },

    "CAM_C": CD_MODELS,

    "CAM_D": CD_MODELS,

    "CAM_E": B_MODELS,

    "CAM_F": {
        "V5_DenseNet_D"
    },

    "CAM_G": {
        "V5_DenseNet_D"
    },

    "CAM_BD": (
        CD_MODELS
        | {"V5_DenseNet_B"}
    ),

    "CAM_EF": (
        B_MODELS
        | {"V5_DenseNet_D"}
    ),

    "CLASSIFIER_MIX_B": B_MODELS,

    "CLASSIFIER_MIX_G": {

        "V5_ConvNeXtTiny",

        "V5_EfficientNetV2S"
    },

    "ALL_CAM_METHODS": (

        B_MODELS

        | CD_MODELS

        | {"V5_DenseNet_B"}
    )
}

records = []

manifest = additional.copy()

for method, required_models in METHODS.items():

    eligible = manifest.sha256.map(

        lambda digest:

            required_models.issubset(

                model_eligibility.get(
                    digest, set()
                )
            )
    )

    manifest[method + "_eligible"] = eligible

    frame = manifest[eligible]

    records.append({

        "method": method,

        "required_models": len(required_models),

        "eligible_images": len(frame),

        "positive": int(
            frame.label.eq(1).sum()
        ),

        "negative": int(
            frame.label.eq(0).sum()
        ),

        "patient_groups": int(
            frame.global_patient_group.nunique()
        )
    })

summary = pd.DataFrame(records)

print("\nMETHOD-SPECIFIC ELIGIBILITY")

print(summary.to_string(index=False))


# ==================================================
# Individual model coverage.
# ==================================================

coverage = []

for model in sorted(jobs.model_id.unique()):

    digests = set(

        jobs.loc[
            jobs.model_id.eq(model),
            "sha256"
        ]
    )

    frame = additional[
        additional.sha256.isin(digests)
    ]

    coverage.append({

        "model_id": model,

        "images": len(frame),

        "positive": int(
            frame.label.eq(1).sum()
        ),

        "negative": int(
            frame.label.eq(0).sum()
        ),

        "patient_groups": int(
            frame.global_patient_group.nunique()
        )
    })

coverage = pd.DataFrame(coverage)

print("\nINDIVIDUAL MODEL COVERAGE")

print(coverage.to_string(index=False))


# ==================================================
# Existing detector and anatomy evidence.
#
# Coverage is not training-exposure verification.
# ==================================================

det_lock_path = (

    RESULTS / "detector_mix_v1"

    / "final_component"

    / "_FROZEN.json"
)

det_lock = read_json(det_lock_path)

assert det_lock["status"] == "FROZEN"

assert sha256_file(det_lock_path) == (

    "4219692cb2938753b2d0146bfee38fec79008c3a5bba59d38418a5f7bd3d7155"
)

DETECTORS = [

    "YOLO11s_V5_C",

    "YOLO26s_V5_C",

    "YOLOv8s_V5_C",

    "FasterRCNN_V5_A"
]

detector_records = []

all_detector_coverage = set(additional.sha256)

for model in DETECTORS:

    item = det_lock["artifact_hashes"][

        "live_individual_" + model
    ]

    path = verify(item)

    digests = set()

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            if line.strip():

                record = json.loads(line)

                digests.add(
                    record["sha256"]
                )

    overlap = (
        digests & set(additional.sha256)
    )

    all_detector_coverage &= digests

    detector_records.append({

        "model": model,

        "frozen_live_prediction_images":
            len(digests),

        "additional_cached_images":
            len(overlap)
    })

detector_summary = pd.DataFrame(
    detector_records
)

print("\nFROZEN DETECTOR CACHE COVERAGE")

print(detector_summary.to_string(index=False))


# ==================================================
# Anatomy cache coverage.
# ==================================================

anatomy_dir = (

    RESULTS / "detector_mix_v1"

    / "anatomy_integration"

    / "inference"

    / "masks"
)

anatomy_digests = {

    path.stem

    for path in anatomy_dir.glob("*.npz")
}

additional_anatomy = (

    anatomy_digests

    & set(additional.sha256)
)

print("\nANATOMY CACHE COVERAGE")

print(
    "Additional cached anatomy images:",
    len(additional_anatomy)
)

print(
    "Additional images with all four frozen detector predictions:",
    len(all_detector_coverage)
)


# ==================================================
# Save artifacts.
# ==================================================

summary_path = OUT / "method_eligibility_summary.csv"

coverage_path = OUT / "individual_model_coverage.csv"

manifest_path = OUT / "extended_model_eligibility.csv"

detector_path = OUT / "detector_cache_coverage.csv"

for frame, path in [

    (summary, summary_path),

    (coverage, coverage_path),

    (manifest, manifest_path),

    (detector_summary, detector_path)

]:

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )


# ==================================================
# Final report.
# ==================================================

lookup = summary.set_index("method")

report = {

    "status":

        "FUSION_V6_EXTENDED_MODEL_ELIGIBILITY_COMPLETE",

    "additional_images": len(additional),

    "additional_positive_images":

        int(additional.label.eq(1).sum()),

    "additional_negative_images":

        int(additional.label.eq(0).sum()),

    "model_specific_eligibility_pairs":

        len(jobs),

    "cam_a_eligible":

        int(lookup.loc["CAM_A", "eligible_images"]),

    "cam_b_eligible":

        int(lookup.loc["CAM_B", "eligible_images"]),

    "cam_e_eligible":

        int(lookup.loc["CAM_E", "eligible_images"]),

    "cam_ef_eligible":

        int(lookup.loc["CAM_EF", "eligible_images"]),

    "classifier_mix_b_eligible":

        int(lookup.loc[
            "CLASSIFIER_MIX_B",
            "eligible_images"
        ]),

    "classifier_mix_g_eligible":

        int(lookup.loc[
            "CLASSIFIER_MIX_G",
            "eligible_images"
        ]),

    "all_cam_methods_eligible":

        int(lookup.loc[
            "ALL_CAM_METHODS",
            "eligible_images"
        ]),

    "additional_frozen_detector_cache_coverage":

        len(all_detector_coverage),

    "additional_anatomy_cache_coverage":

        len(additional_anatomy),

    "primary_exact_overlap": 0,

    "primary_group_overlap": 0,

    "full_pipeline_eligibility_verified": False,

    "detector_training_exposure_verified": False,

    "anatomy_training_exposure_verified": False,

    "independent_evaluation_confirmed": False,

    "new_gpu_inference": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "fusion_algorithm_selected": False,

    "method_summary": entry(summary_path),

    "individual_model_coverage": entry(coverage_path),

    "eligibility_manifest": entry(manifest_path),

    "detector_cache_coverage": entry(detector_path),

    "source_jobs": entry(jobs_path),

    "previous_audit": entry(audit_path)
}

(OUT / "extended_model_eligibility_report.json").write_text(

    json.dumps(report, indent=2, allow_nan=False),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

