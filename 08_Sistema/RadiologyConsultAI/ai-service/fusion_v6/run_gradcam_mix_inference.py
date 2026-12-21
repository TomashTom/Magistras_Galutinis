import gc
import json
import time
import hashlib
import argparse
import math

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from classifier_mix_models import load_model

from gradcam_mix_core import (
    HeterogeneousCAM,
    EIGENCAM_STATS,
    CAM_METHODS
)

from gradcam_mix_metrics import (
    evaluate_heatmap,
    xywh_to_xyxy,
    boxes_to_mask
)

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"
GRAD = EXP / "results/gradcam_mix_v1"
VAL = GRAD / "validation_final"

ANA = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration/inference"
)

OUT = GRAD / "inference"
MAPS = OUT / "maps"
META = OUT / "metadata"

for directory in [OUT, MAPS, META]:
    directory.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit",
    type=int,
    default=0
)

parser.add_argument(
    "--include-negative",
    action="store_true"
)

args = parser.parse_args()

assert args.limit >= 0

RESOLUTION = 256

started = time.perf_counter()

print("=" * 90)
print("HETEROGENEOUS GRAD-CAM MIX - MASS INFERENCE")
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


def json_safe(value):

    if isinstance(value, dict):

        return {
            k: json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [json_safe(v) for v in value]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

    return value


def write_json_atomic(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            json_safe(data),
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


# ==================================================
# Verify frozen inputs and technical reports.
# ==================================================

lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

lock_hash = sha256_file(lock_path)

core_hash = sha256_file(
    EXP / "gradcam_mix_core.py"
)

metrics_hash = sha256_file(
    EXP / "gradcam_mix_metrics.py"
)

preprocessing_hash = sha256_file(
    EXP / "classifier_mix_models.py"
)

verification = read_json(
    GRAD / "core_verification"
    / "core_verification_report.json"
)

geometry = read_json(
    GRAD / "geometry_verification"
    / "geometry_verification_report.json"
)

metrics_verification = read_json(
    GRAD / "metrics_verification"
    / "metrics_verification_report.json"
)

assert verification["status"] == (
    "GRADCAM_CORE_VERIFIED"
)

assert verification["core_sha256"] == core_hash

assert verification["validation_lock_sha256"] == (
    lock_hash
)

assert geometry["status"] == (
    "GRADCAM_GEOMETRY_VERIFIED"
)

assert geometry["core_sha256"] == core_hash

assert geometry["classifier_preprocessing_sha256"] == (
    preprocessing_hash
)

assert metrics_verification["status"] == (
    "GRADCAM_METRICS_VERIFIED"
)

assert metrics_verification["metrics_sha256"] == (
    metrics_hash
)

assert torch.cuda.is_available()

for name, dependency in lock["dependencies"].items():

    path = Path(dependency["path"])

    assert sha256_file(path) == dependency["sha256"]

    assert read_json(path)["status"] == "FROZEN"

    print(f"{name.upper()} dependency: PASS")

print("Core verification: PASS")
print("Geometry verification: PASS")
print("Metrics verification: PASS")
print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# Frozen inference jobs.
# ==================================================

entry = (
    lock["inference_jobs"]
    if args.include_negative
    else lock["positive_jobs"]
)

job_path = Path(entry["path"])

assert sha256_file(job_path) == entry["sha256"]

jobs = pd.read_csv(
    job_path,
    dtype={"sha256": str}
)

assert not jobs.duplicated([
    "model_id", "sha256"
]).any()

assert jobs.job_id.is_unique

assert len(jobs) == (
    12417 if args.include_negative else 5039
)

protected_path = (
    CLS / "optimization_validation"
    / "protected_test_identities.csv"
)

assert sha256_file(protected_path) == (
    lock["protected_metadata_sha256"]
)

protected = pd.read_csv(
    protected_path,
    dtype={"sha256": str}
)

assert not (
    set(jobs.sha256) & set(protected.sha256)
)

inventory_path = (
    CLS / "inventory/classifier_model_inventory.csv"
)

assert sha256_file(inventory_path) == (
    lock["classifier_inventory_sha256"]
)

inventory = pd.read_csv(
    inventory_path
).set_index("model_id")

print("Frozen jobs: PASS")
print("Protected test overlap: 0")
print("Planned jobs:", len(jobs))


# ==================================================
# Resolve model input sizes and reference predictions.
# ==================================================

prediction_path = (
    CLS / "inference_corrected"
    / "all_classifier_predictions.csv"
)

previous = pd.read_csv(
    prediction_path,
    usecols=[
        "model_id",
        "sha256",
        "image_size",
        "probability"
    ],
    dtype={"sha256": str}
)

sizes = {}

for model_id, frame in previous.groupby("model_id"):

    values = frame.image_size.dropna().unique()

    assert len(values) == 1, model_id

    sizes[model_id] = int(values[0])

assert set(jobs.model_id) <= set(sizes)
assert set(sizes.values()) <= {320, 384}

probability_reference = {}

for row in previous.itertuples(index=False):

    key = (row.model_id, row.sha256)

    if key in probability_reference:

        assert np.isclose(
            probability_reference[key],
            row.probability,
            atol=1e-5,
            rtol=0
        )

    probability_reference[key] = float(
        row.probability
    )

print("Model preprocessing sizes: PASS")


# ==================================================
# Cached anatomy and GT annotations.
# ==================================================

anatomy_cache = {}
gt_cache = {}
verified_images = set()

anatomy_dependency_hash = (
    lock["dependencies"]["anatomy"]["sha256"]
)


def get_anatomy_mask(digest):

    if digest in anatomy_cache:
        return anatomy_cache[digest]

    path = ANA / "masks" / f"{digest}.npz"

    diag_path = (
        ANA / "diagnostics" / f"{digest}.json"
    )

    assert path.is_file(), str(path)
    assert diag_path.is_file(), str(diag_path)

    diag = read_json(diag_path)

    assert diag["sha256"] == digest
    assert diag["method"] == "MIX_E"

    assert diag["component_lock_sha256"] == (
        anatomy_dependency_hash
    )

    assert sha256_file(path) == (
        diag["mask_file_sha256"]
    )

    with np.load(path, allow_pickle=False) as data:

        mask = data["union_mask"].astype(np.uint8)

    image = Image.fromarray(mask * 255)

    resized = image.resize(
        (RESOLUTION, RESOLUTION),
        resample=Image.Resampling.NEAREST
    )

    result = np.asarray(resized) > 0

    anatomy_cache[digest] = result

    return result


def get_ground_truth(job):

    digest = job.sha256

    if digest not in gt_cache:

        boxes = xywh_to_xyxy(
            json.loads(job.evaluation_boxes_json)
        )

        assert bool(len(boxes)) == bool(job.label)

        mask = boxes_to_mask(
            boxes,
            (RESOLUTION, RESOLUTION)
        )

        gt_cache[digest] = (boxes, mask)

    return gt_cache[digest]


# ==================================================
# Resume mechanism.
# ==================================================

expected_maps = {
    f"{layer}__{method}"
    for layer in ["L1", "L2", "L3"]
    for method in CAM_METHODS
}

assert len(expected_maps) == 15


def paths_for(job):

    folder = MAPS / job.model_id

    folder.mkdir(exist_ok=True)

    return (
        folder / f"{job.sha256}.npz",
        META / f"{job.job_id}.json"
    )


def is_complete(job):

    map_path, meta_path = paths_for(job)

    if not map_path.is_file():
        return False

    if not meta_path.is_file():
        return False

    try:

        meta = read_json(meta_path)

        valid = (
            meta["status"] == "COMPLETE"

            and meta["job_id"] == job.job_id

            and meta["model_id"] == job.model_id

            and meta["sha256"] == job.sha256

            and meta["core_sha256"] == core_hash

            and meta["metrics_sha256"] == metrics_hash

            and meta["validation_lock_sha256"] == lock_hash

            and meta["preprocessing_sha256"] == preprocessing_hash

            and meta["anatomy_lock_sha256"] == anatomy_dependency_hash

            and meta["checkpoint_sha256"] == str(
                inventory.loc[job.model_id, "sha256"]
            )

            and meta["resolution"] == RESOLUTION

            and meta["map_file_sha256"] == sha256_file(
                map_path
            )

            and len(meta["metrics"]) == 15

            and set(meta["map_names"]) == expected_maps
        )

        return valid

    except Exception:

        return False


def resolve_path(value):

    path = Path(value)

    if path.is_absolute():
        return path

    for directory in [EXP, EXP.parent]:

        candidate = directory / path

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(path)


pending = [
    job
    for job in jobs.itertuples(index=False)
    if not is_complete(job)
]

initial_complete = len(jobs) - len(pending)

if args.limit > 0:

    pending = pending[:args.limit]

print("Already completed:", initial_complete)
print("Pending in this run:", len(pending))

done = 0
errors = []

pending_by_model = {}

for job in pending:

    pending_by_model.setdefault(
        job.model_id, []
    ).append(job)


# ==================================================
# Model-wise GPU inference.
# ==================================================

for model_id, model_jobs in pending_by_model.items():

    row = inventory.loc[model_id]

    weights_path = resolve_path(row.weights)

    assert sha256_file(weights_path) == row.sha256

    gc.collect()
    torch.cuda.empty_cache()

    model, state_hash = load_model(
        row.architecture,
        weights_path,
        device="cuda:0",
        state_dict_key=row.state_dict_key,
        expected_sha256=row.sha256
    )

    size = sizes[model_id]

    cam = HeterogeneousCAM(
        model=model,
        architecture=row.architecture,
        model_id=model_id,
        image_size=size
    )

    print(
        f"\nMODEL: {model_id}"
        f" | jobs={len(model_jobs)}"
        f" | size={size}",
        flush=True
    )

    try:

        for job in model_jobs:

            try:

                path = Path(job.image_path)

                image_key = (
                    str(path.resolve()),
                    job.sha256
                )

                if image_key not in verified_images:

                    assert sha256_file(path) == job.sha256

                    verified_images.add(image_key)

                with Image.open(path) as im:

                    assert im.getexif().get(274, 1) == 1

                    image = im.convert("RGB")

                assert image.size == (
                    job.width, job.height
                )

                result = cam.predict(
                    image,
                    output_size=(RESOLUTION, RESOLUTION)
                )

                assert set(result["maps"]) == expected_maps

                reference = probability_reference.get(
                    (model_id, job.sha256)
                )

                probability_difference = (
                    abs(result["probability"] - reference)
                    if reference is not None
                    else None
                )

                boxes, gt_mask = get_ground_truth(job)

                anatomy_mask = get_anatomy_mask(
                    job.sha256
                )

                metrics = []
                stored = {}

                for key, heatmap in result["maps"].items():

                    assert heatmap.shape == (
                        RESOLUTION, RESOLUTION
                    )

                    assert np.isfinite(heatmap).all()

                    assert heatmap.min() >= 0

                    assert heatmap.max() <= 1.000001

                    heatmap = heatmap.astype(np.float32)

                    stored[key] = heatmap

                    layer, method = key.split("__")

                    values = evaluate_heatmap(
                        heatmap,
                        boxes,
                        anatomy_mask=anatomy_mask,
                        gt_mask=gt_mask
                    )

                    if int(job.label) == 0:

                        for field in [
                            "top1_hit",
                            "top3_hit",
                            "top5_hit",
                            "energy_inside_gt",
                            "energy_enrichment",
                            "distance_to_gt",
                            "distance_to_gt_center",
                            "pixel_ap"
                        ]:

                            values[field] = None

                    metrics.append({
                        "layer": layer,
                        "method": method,
                        **values
                    })

                map_path, meta_path = paths_for(job)

                temporary_map = map_path.with_suffix(
                    ".tmp"
                )

                with temporary_map.open("wb") as file:

                    np.savez_compressed(
                        file,
                        **stored
                    )

                temporary_map.replace(map_path)

                meta = {
                    "status": "COMPLETE",
                    "job_id": job.job_id,
                    "model_id": model_id,
                    "architecture": row.architecture,
                    "sha256": job.sha256,
                    "source": job.source,
                    "label": int(job.label),
                    "cohorts": job.cohorts,
                    "resolution": RESOLUTION,

                    "coordinate_frame":
                        "NORMALIZED_ORIGINAL_IMAGE",

                    "image_size": size,
                    "probability": result["probability"],
                    "logit": result["logit"],

                    "reference_probability":
                        reference,

                    "probability_difference":
                        probability_difference,

                    "geometry": result["geometry"],

                    "layer_info": result["layer_info"],

                    "gradient_ms": result["gradient_ms"],

                    "map_ms": result["map_ms"],

                    "total_ms": result["total_ms"],

                    "metrics": metrics,

                    "map_names": sorted(stored),

                    "map_file": str(map_path),

                    "map_file_sha256":
                        sha256_file(map_path),

                    "checkpoint_sha256": row.sha256,

                    "state_dict_sha256": state_hash,

                    "core_sha256": core_hash,

                    "metrics_sha256": metrics_hash,

                    "validation_lock_sha256": lock_hash,

                    "preprocessing_sha256":
                        preprocessing_hash,

                    "anatomy_lock_sha256":
                        anatomy_dependency_hash
                }

                write_json_atomic(meta_path, meta)

                done += 1

                if args.limit > 0 or done % 100 == 0:

                    print(
                        f"Progress: "
                        f"{initial_complete + done}/{len(jobs)}"
                        f" | new={done}"
                        f" | errors={len(errors)}",
                        flush=True
                    )

            except Exception as error:

                errors.append({
                    "job_id": job.job_id,
                    "model_id": model_id,
                    "sha256": job.sha256,
                    "error": repr(error)
                })

                print(
                    "ERROR:",
                    job.job_id,
                    repr(error),
                    flush=True
                )

                # Avoid repeating the same failure
                # thousands of times.

                if len(errors) >= 5:

                    break

    finally:

        cam.close()

        del cam, model

        gc.collect()
        torch.cuda.empty_cache()

    if len(errors) >= 5:

        print("Stopped after 5 errors.")
        break


# ==================================================
# Collect completed outputs.
# ==================================================

metric_records = []
completed_records = []

total_map_bytes = 0

for job in jobs.itertuples(index=False):

    if not is_complete(job):
        continue

    map_path, meta_path = paths_for(job)

    meta = read_json(meta_path)

    total_map_bytes += map_path.stat().st_size

    common = {
        "job_id": meta["job_id"],
        "model_id": meta["model_id"],
        "architecture": meta["architecture"],
        "sha256": meta["sha256"],
        "source": meta["source"],
        "label": meta["label"],
        "cohorts": meta["cohorts"],
        "probability": meta["probability"],
        "logit": meta["logit"]
    }

    completed_records.append({
        **common,

        "probability_difference":
            meta["probability_difference"],

        "gradient_ms": meta["gradient_ms"],

        "map_ms": meta["map_ms"],

        "total_ms": meta["total_ms"]
    })

    for metric in meta["metrics"]:

        metric_records.append({
            **common,
            **metric
        })

completed = pd.DataFrame(completed_records)
metrics = pd.DataFrame(metric_records)

suffix = (
    "all" if args.include_negative else "positive"
)

completed.to_csv(
    OUT / f"completed_jobs_{suffix}.csv",
    index=False,
    encoding="utf-8-sig"
)

metrics.to_csv(
    OUT / f"cam_metrics_{suffix}.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    errors,
    columns=[
        "job_id",
        "model_id",
        "sha256",
        "error"
    ]
).to_csv(
    OUT / f"errors_{suffix}.csv",
    index=False,
    encoding="utf-8-sig"
)

assert len(metrics) == 15 * len(completed)

print("\nINFERENCE COVERAGE")

maximum_probability_difference = None
probability_reference_count = 0
probability_difference_above_1e5 = 0

if len(completed):

    assert completed.job_id.is_unique

    print(
        completed.groupby("architecture").agg(
            models=("model_id", "nunique"),
            completed=("job_id", "size"),
            mean_cam_ms=("total_ms", "mean")
        ).round(3).to_string()
    )

    differences = pd.to_numeric(
        completed.probability_difference,
        errors="coerce"
    ).dropna()

    probability_reference_count = len(differences)

    if len(differences):

        maximum_probability_difference = float(
            differences.max()
        )

        probability_difference_above_1e5 = int(
            differences.gt(1e-5).sum()
        )

    positive = metrics[metrics.label.eq(1)]

    if len(positive):

        summary = positive.groupby("method").agg(
            maps=("job_id", "size"),
            top1=("top1_hit", "mean"),
            top3=("top3_hit", "mean"),
            top5=("top5_hit", "mean"),
            energy_inside=("energy_inside_gt", "mean"),
            pixel_ap=("pixel_ap", "mean"),
            empty_rate=("empty_map", "mean")
        ).reset_index()

        summary.to_csv(
            OUT / f"preliminary_method_summary_{suffix}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print("\nPRELIMINARY CAM METHOD SUMMARY")

        print(
            summary.round(6).to_string(index=False)
        )

complete = len(completed) == len(jobs)

report = {

    "status": (
        "GRADCAM_INFERENCE_COMPLETE"
        if complete
        else "GRADCAM_INFERENCE_PARTIAL"
    ),

    "planned_jobs": len(jobs),

    "completed_jobs": len(completed),

    "previously_completed": initial_complete,

    "newly_completed": done,

    "remaining_jobs": len(jobs) - len(completed),

    "saved_cam_maps": len(metrics),

    "errors_this_run": len(errors),

    "resolution": RESOLUTION,

    "storage_dtype": "float32",

    "compressed_map_storage_mib":
        total_map_bytes / 1024**2,

    "probability_reference_checks":
        probability_reference_count,

    "maximum_probability_difference":
        maximum_probability_difference,

    "probability_differences_above_1e5":
        probability_difference_above_1e5,

    "eigencam_statistics_this_run":
        EIGENCAM_STATS,

    "resume_supported": True,

    "test_images_used": False,

    "model_weights_modified": False,

    "gradcam_component_frozen": False,

    "core_sha256": core_hash,

    "metrics_sha256": metrics_hash,

    "validation_lock_sha256": lock_hash,

    "runtime_seconds":
        time.perf_counter() - started
}

write_json_atomic(
    OUT / f"inference_report_{suffix}.json",
    report
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        json_safe(report),
        indent=2,
        allow_nan=False
    )
)

print("\nRESULTS:", OUT)

if errors:

    raise SystemExit(1)

