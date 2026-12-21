import json
import hashlib
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fusion_v6_final import FusionV6, json_safe

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
FINAL = FUSION / "final_component"

OUT = FINAL / "live_gpu_verification"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 20261216
N_IMAGES = 12

PROBABILITY_TOLERANCE = 0.005
BBOX_IOU_TOLERANCE = 0.95
ZONE_SCORE_TOLERANCE = 0.05

print("=" * 75)
print("FULL FUSION V6 - LIVE GPU VERIFICATION")
print("=" * 75)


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


def save_json(path, data):
    path.write_text(
        json.dumps(
            json_safe(data),
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def bbox_iou(a, b):

    if a is None and b is None:
        return 1.0

    if a is None or b is None:
        return 0.0

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    left = np.maximum(a[:2], b[:2])
    right = np.minimum(a[2:], b[2:])

    intersection = np.maximum(
        right-left, 0
    ).prod()

    area_a = np.prod(a[2:]-a[:2])
    area_b = np.prod(b[2:]-b[:2])

    union = area_a+area_b-intersection

    return float(intersection/union) if union > 0 else 0.0


def memory_snapshot():

    free, total = torch.cuda.mem_get_info(0)

    return {
        "allocated_gb":
            torch.cuda.memory_allocated(0)/1024**3,

        "reserved_gb":
            torch.cuda.memory_reserved(0)/1024**3,

        "free_gb":
            free/1024**3,

        "total_gb":
            total/1024**3
    }


# ==================================================
# Verify cached results and frozen dependencies.
# ==================================================

full348_path = (
    FINAL / "cached_full348_verification"
    / "cached_full348_verification_report.json"
)

primary_path = (
    FINAL / "cached_primary154_verification"
    / "cached_primary154_verification_report.json"
)

full348 = read_json(full348_path)
primary = read_json(primary_path)

assert full348["status"] == (
    "FULL_FUSION_V6_CACHED_FULL348_VERIFIED"
)

assert primary["status"] == (
    "FULL_FUSION_V6_CACHED_PRIMARY154_VERIFIED"
)

assert full348["mismatches"] == 0
assert primary["mismatches"] == 0

config_path = verify(primary["configuration"])
component_path = verify(primary["component"])

verify(full348["configuration"])
verify(full348["component"])

print("FULL348 cached verification: PASS")
print("PRIMARY154 cached verification: PASS")
print("Component integrity: PASS")


# ==================================================
# GPU preflight.
# ==================================================

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device="cuda:0")
torch.cuda.synchronize(0)

del probe

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))

print("CUDA initialization: PASS")

print("\nGPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

initial_memory = memory_snapshot()

print(
    "Initial free GPU memory GB:",
    round(initial_memory["free_gb"], 3)
)


# ==================================================
# Load PRIMARY154 manifest.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

manifest = pd.read_csv(
    verify(prep["validation_manifest"]),
    keep_default_na=False
)

results = pd.read_csv(
    verify(
        primary["outputs"]["primary154_image_results"]
    ),
    keep_default_na=False
)

manifest = manifest[
    ["sha256", "image_path"]
].merge(
    results,
    on="sha256",
    validate="one_to_one"
)

assert len(manifest) == 154

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(manifest.sha256)
    & set(protected.sha256)
)

print("Protected TEST separation: PASS")


# ==================================================
# Select a deterministic engineering smoke sample.
#
# Includes:
# - both classification errors;
# - positive examples of all anatomical zones;
# - representative true negative examples.
#
# Not a statistical performance sample.
# ==================================================

rng = np.random.default_rng(SEED)

chosen = []

errors = manifest[
    manifest.label.ne(manifest.prediction)
]

chosen.extend(errors.sha256.tolist())

for zone in ["Distal", "Proximal", "Shaft"]:

    eligible = manifest[
        manifest.gt_class.eq(zone)
        & ~manifest.sha256.isin(chosen)
    ]

    take = min(2, len(eligible))

    if take:

        selected = rng.choice(
            eligible.sha256.to_numpy(),
            size=take,
            replace=False
        )

        chosen.extend(selected.tolist())

negative = manifest[
    manifest.label.eq(0)
    & manifest.prediction.eq(0)
    & ~manifest.sha256.isin(chosen)
]

remaining = N_IMAGES-len(chosen)

if remaining > 0:

    selected = rng.choice(
        negative.sha256.to_numpy(),
        size=remaining,
        replace=False
    )

    chosen.extend(selected.tolist())

assert len(chosen) == N_IMAGES
assert len(set(chosen)) == N_IMAGES

sample = manifest.set_index("sha256").loc[
    chosen
].reset_index()

sample_path = OUT / "live_smoke_sample.csv"

sample.to_csv(
    sample_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nSMOKE SAMPLE")

print(
    sample.groupby(
        ["gt_class", "prediction"]
    ).size().to_string()
)


# ==================================================
# Load cached reference predictions.
# ==================================================

references = {}

prediction_path = verify(
    primary["outputs"]["predictions"]
)

with prediction_path.open(
    encoding="utf-8-sig"
) as file:

    for line in file:

        if line.strip():

            item = json.loads(line)

            references[item["sha256"]] = (
                item["prediction"]
            )

assert set(sample.sha256) <= set(references)

print("\nCached reference registry: PASS")


# ==================================================
# Initialize Fusion V6.
# ==================================================

model = None
records = []
errors = []
live_predictions = []

load_memory = None
model_load_seconds = None

try:

    print("\nLoading all Fusion V6 GPU components...")

    t0 = time.perf_counter()

    model = FusionV6(
        config_path=config_path,
        device="cuda:0",
        verify_hashes=True,
        load_models=True
    )

    torch.cuda.synchronize()

    model_load_seconds = time.perf_counter()-t0
    load_memory = memory_snapshot()

    print("All component objects initialized: PASS")

    print(
        "Model initialization seconds:",
        round(model_load_seconds, 3)
    )

    print(
        "Allocated GPU memory GB:",
        round(load_memory["allocated_gb"], 3)
    )

    print(
        "Free GPU memory GB:",
        round(load_memory["free_gb"], 3)
    )

    # ==============================================
    # Execute complete live inference.
    # ==============================================

    for index, row in enumerate(
        sample.itertuples(index=False), 1
    ):

        try:

            path = Path(row.image_path)

            assert path.is_file(), path

            assert sha256_file(path) == row.sha256

            reference = references[row.sha256]

            torch.cuda.synchronize()

            t0 = time.perf_counter()

            live = model.predict(
                str(path),
                return_arrays=False
            )

            torch.cuda.synchronize()

            wall_ms = (
                time.perf_counter()-t0
            )*1000

            probability_difference = abs(
                live["fracture_probability"]
                - reference["fracture_probability"]
            )

            bbox_agreement = bbox_iou(
                live["bbox"],
                reference["bbox"]
            )

            zone_score_difference = max(
                abs(
                    live["zone_scores"][zone]
                    - reference["zone_scores"][zone]
                )
                for zone in [
                    "Distal", "Proximal", "Shaft"
                ]
            )

            live_detection_score = (
                live["detection_confidence"]
            )

            reference_detection_score = (
                reference["detection_confidence"]
            )

            if (
                live_detection_score is not None
                and reference_detection_score is not None
            ):

                detection_score_difference = abs(
                    live_detection_score
                    - reference_detection_score
                )

            else:

                detection_score_difference = None

            checks = {

                "classifier_decision":

                    live["fractureDetected"]
                    == reference["fractureDetected"],

                "classifier_probability":

                    probability_difference
                    <= PROBABILITY_TOLERANCE,

                "bbox_agreement":

                    bbox_agreement
                    >= BBOX_IOU_TOLERANCE,

                "anatomy_availability":

                    live["anatomy_available"]
                    == reference["anatomy_available"],

                "zone_prediction":

                    live["zone_evidence"]
                    == reference["zone_evidence"],

                "zone_scores":

                    zone_score_difference
                    <= ZONE_SCORE_TOLERANCE,

                "no_classifier_hard_gate":

                    live["classifier_hard_gate_applied"]
                    is False,

                "no_diagnostic_override":

                    live["automatic_diagnostic_override"]
                    is False,

                "negative_output_policy":

                    (
                        live["detected_zone"] is None
                        and live["localization_evidence_status"]
                        == "UNCONFIRMED_LOCALIZATION_EVIDENCE"
                    )
                    if not live["fractureDetected"]
                    else (
                        live["detected_zone"]
                        == live["zone_evidence"]
                    )
            }

            failed_checks = [
                name for name, passed in checks.items()
                if not passed
            ]

            timing = live.get("timing", {})
            memory = memory_snapshot()

            records.append({

                "sha256": row.sha256,

                "gt_class": row.gt_class,

                "label": int(row.label),

                "cached_probability":
                    reference["fracture_probability"],

                "live_probability":
                    live["fracture_probability"],

                "probability_difference":
                    probability_difference,

                "cached_decision":
                    int(reference["fractureDetected"]),

                "live_decision":
                    int(live["fractureDetected"]),

                "bbox_agreement_iou":
                    bbox_agreement,

                "detection_score_difference":
                    detection_score_difference,

                "cached_zone":
                    reference["zone_evidence"],

                "live_zone":
                    live["zone_evidence"],

                "zone_score_difference":
                    zone_score_difference,

                "classifier_ms":
                    timing.get("classifier_ms"),

                "anatomy_ms":
                    timing.get("anatomy_ms"),

                "detector_ms":
                    timing.get("detector_ms"),

                "gradcam_ms":
                    timing.get("gradcam_ms"),

                "fusion_ms":
                    timing.get("fusion_ms"),

                "wall_ms": wall_ms,

                "gpu_allocated_gb":
                    memory["allocated_gb"],

                "gpu_reserved_gb":
                    memory["reserved_gb"],

                "all_checks_passed":
                    int(not failed_checks),

                "failed_checks":
                    ";".join(failed_checks)
            })

            live_predictions.append({

                "sha256": row.sha256,

                "prediction": json_safe(live),

                "checks": checks
            })

            print(

                f"IMAGE {index:02d}/{N_IMAGES}"

                f" | cls_diff={probability_difference:.5f}"

                f" | bbox_iou={bbox_agreement:.5f}"

                f" | zone={live['zone_evidence']}"

                f" | ms={wall_ms:.1f}"

                f" | GPU={memory['allocated_gb']:.2f}GB"

                f" | {'PASS' if not failed_checks else 'MISMATCH'}",

                flush=True
            )

        except Exception as exc:

            errors.append({

                "sha256": row.sha256,

                "error": repr(exc),

                "traceback": traceback.format_exc()
            })

            print("INFERENCE ERROR:", repr(exc))

            if isinstance(
                exc,
                torch.cuda.OutOfMemoryError
            ):

                break

except Exception as exc:

    errors.append({

        "stage": "MODEL_INITIALIZATION",

        "error": repr(exc),

        "traceback": traceback.format_exc()
    })

    print("INITIALIZATION ERROR:", repr(exc))

finally:

    peak_allocated_gb = (
        torch.cuda.max_memory_allocated(0)/1024**3
    )

    peak_reserved_gb = (
        torch.cuda.max_memory_reserved(0)/1024**3
    )

    if model is not None:
        model.close()

    torch.cuda.empty_cache()


# ==================================================
# Save verification results.
# ==================================================

results = pd.DataFrame(records)

results_path = OUT / "live_smoke_results.csv"

results.to_csv(
    results_path,
    index=False,
    encoding="utf-8-sig"
)

predictions_path = OUT / "live_predictions.jsonl"

with predictions_path.open(
    "w", encoding="utf-8"
) as file:

    for item in live_predictions:

        file.write(
            json.dumps(
                json_safe(item),
                allow_nan=False
            ) + "\n"
        )

errors_path = OUT / "live_errors.json"

save_json(errors_path, errors)

verify(primary["component"])
verify(primary["configuration"])

completed = len(results)

passed_images = (
    int(results.all_checks_passed.sum())
    if completed else 0
)

passed = (
    completed == N_IMAGES
    and passed_images == N_IMAGES
    and not errors
)

# First image is a cold inference.
# Exclude it from warm latency statistics.

warm = (
    results.iloc[1:]
    if completed > 1
    else results
)

timing_summary = {}

if len(warm):

    for column in [

        "classifier_ms",
        "anatomy_ms",
        "detector_ms",
        "gradcam_ms",
        "fusion_ms",
        "wall_ms"

    ]:

        timing_summary[column] = {

            "mean":
                float(warm[column].mean()),

            "median":
                float(warm[column].median()),

            "max":
                float(warm[column].max())
        }

    print("\nWARM INFERENCE TIMING")

    print(
        pd.DataFrame(timing_summary)
        .T.round(3).to_string()
    )

if completed:

    print("\nREPRODUCTION SUMMARY")

    print(
        "Maximum classifier probability difference:",
        results.probability_difference.max()
    )

    print(
        "Minimum cached/live BBox IoU:",
        results.bbox_agreement_iou.min()
    )

    print(
        "Maximum zone score difference:",
        results.zone_score_difference.max()
    )

    print(
        "Passed images:",
        passed_images,
        "/",
        N_IMAGES
    )

    failed = results[
        results.all_checks_passed.eq(0)
    ]

    if len(failed):

        print("\nMISMATCH DETAILS")

        print(
            failed[[
                "sha256",
                "failed_checks"
            ]].to_string(index=False)
        )

report = {

    "status":

        "FULL_FUSION_V6_LIVE_GPU_SMOKE_VERIFIED"

        if passed

        else "FULL_FUSION_V6_LIVE_GPU_SMOKE_INCOMPLETE",

    "expected_images": N_IMAGES,

    "completed_images": completed,

    "passed_images": passed_images,

    "mismatched_images":
        completed-passed_images,

    "inference_errors": len(errors),

    "gpu":
        torch.cuda.get_device_name(0),

    "peak_allocated_gb":
        peak_allocated_gb,

    "peak_reserved_gb":
        peak_reserved_gb,

    "model_initialization_seconds":
        model_load_seconds,

    "initial_free_gpu_gb":
        initial_memory["free_gb"],

    "classifier_probability_tolerance":
        PROBABILITY_TOLERANCE,

    "bbox_agreement_iou_tolerance":
        BBOX_IOU_TOLERANCE,

    "zone_score_tolerance":
        ZONE_SCORE_TOLERANCE,

    "maximum_probability_difference":

        float(results.probability_difference.max())
        if completed else None,

    "minimum_bbox_agreement_iou":

        float(results.bbox_agreement_iou.min())
        if completed else None,

    "maximum_zone_score_difference":

        float(results.zone_score_difference.max())
        if completed else None,

    "warm_inference_timing":
        timing_summary,

    "engineering_smoke_only": True,

    "gt_supplied_to_fusion": False,

    "protected_test_images_used": False,

    "model_weights_modified": False,

    "full_live_validation_completed": False,

    "fusion_component_frozen": False,

    "component": entry(component_path),

    "configuration": entry(config_path),

    "primary154_verification": entry(primary_path),

    "outputs": {

        "sample": entry(sample_path),

        "results": entry(results_path),

        "predictions": entry(predictions_path),

        "errors": entry(errors_path)
    },

    "runtime_seconds":
        time.perf_counter()-START
}

save_json(
    OUT / "live_gpu_verification_report.json",
    report
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

if errors:

    print("\nFIRST ERROR")

    print(errors[0]["traceback"])


