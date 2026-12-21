import gc
import os
import json
import time
import hashlib
import argparse
import traceback

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

import torch
import torchvision

from torchvision.transforms import functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn

from ultralytics import YOLO

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
PLAN = ROOT / "inference_plan"
VAL = ROOT / "validation_final"
OUT = ROOT / "inference"

CACHE = OUT / "model_predictions"
LOGS = OUT / "logs"

CACHE.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--family",
    default="ALL",
    choices=[
        "ALL",
        "YOLOV8",
        "YOLO11",
        "YOLO26",
        "FASTER_RCNN"
    ]
)

parser.add_argument(
    "--model",
    default=None
)

parser.add_argument(
    "--smoke-test",
    action="store_true"
)

args = parser.parse_args()

if args.smoke_test:
    CACHE = OUT / "smoke_test_predictions"
    CACHE.mkdir(parents=True, exist_ok=True)

CONF_FLOOR = 0.001

YOLO_NMS_IOU = 0.70
YOLO_MAX_DET = 300

DEVICE = torch.device("cuda:0")

assert torch.cuda.is_available(), (
    "CUDA GPU is not available"
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

torch.backends.cudnn.benchmark = False

torch.set_float32_matmul_precision("highest")

print("=" * 90)
print("DETECTOR MIX - GPU INFERENCE")
print("=" * 90)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

print(
    "GPU memory MiB:",
    round(
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**2,
        2
    )
)

print("Precision: FP32")
print("Confidence floor:", CONF_FLOOR)
print("Smoke test:", args.smoke_test)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def state_dict_sha256(state):

    h = hashlib.sha256()

    for name in sorted(state):

        tensor = (
            state[name]
            .detach()
            .cpu()
            .contiguous()
        )

        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))

        h.update(
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

    return h.hexdigest()


def synchronize():

    torch.cuda.synchronize()


def clean_gpu():

    gc.collect()
    torch.cuda.empty_cache()


registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv",
    dtype=str
).fillna("")

plan = pd.read_csv(
    PLAN / "unique_detector_inference_jobs.csv",
    dtype=str
).fillna("")

plan_report = json.loads(
    (PLAN / "inference_plan_report.json")
    .read_text(encoding="utf-8-sig")
)

lock_path = VAL / "_FROZEN.json"

assert sha256_file(lock_path) == (
    plan_report["frozen_validation_sha256"]
)

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"

for config in lock["comparison_groups"].values():

    assert sha256_file(
        config["path"]
    ) == config["sha256"]

assert len(registry) == 47
assert len(plan) == 33285

assert not plan.duplicated([
    "model_id", "sha256"
]).any()

protected = pd.read_csv(
    EXP / "results/classifier_mix_v1/optimization_validation/protected_test_identities.csv",
    dtype=str
)

identities = pd.read_csv(
    ROOT / "duplicate_decisions_final/final_detector_identity_registry.csv",
    dtype=str
).fillna("")

blocked = set(
    identities.loc[
        identities.blocked_from_optimization
        .str.lower().eq("true"),
        "sha256"
    ]
)

assert not (
    set(plan.sha256)
    & set(protected.sha256)
)

assert not (
    set(plan.sha256)
    & blocked
)

print("\nFrozen VALID integrity: PASS")
print("Protected image safety: PASS")


# ==================================================
# Select requested models.
# ==================================================

selected = registry.copy()

if args.family != "ALL":

    selected = selected[
        selected.architecture_family == args.family
    ]

if args.model is not None:

    selected = selected[
        selected.model_id == args.model
    ]

assert not selected.empty

if args.smoke_test and args.model is None:

    selected = selected.groupby(
        "architecture_family",
        sort=False
    ).head(1)

selected = selected.sort_values([
    "architecture_family",
    "model_id"
])

print("\nSelected models:", len(selected))


# ==================================================
# Faster R-CNN configuration.
# ==================================================

def faster_config(model_id):

    modern = (
        model_id.startswith("FasterRCNN_V4_")
        or model_id.startswith("FasterRCNN_V5_")
    )

    ab = model_id.startswith(
        "IND_DETECTION_"
    )

    side = (
        800
        if modern and model_id.endswith("_B")
        else 640
    )

    return {
        "side": side,
        "modern": modern,
        "ab": ab,

        "pre_resize": modern,
        "exif_transpose": modern,

        "internal_score_threshold":
            0.001 if modern or ab else 0.05,

        "internal_nms_threshold":
            0.70 if ab else 0.50,

        "detections_per_image": 100
    }


def load_faster(row):

    config = faster_config(
        row.model_id
    )

    checkpoint = torch.load(
        row.weights_path,
        map_location="cpu",
        weights_only=False
    )

    state_key = row.checkpoint_state_key

    if state_key in checkpoint:

        state = checkpoint[state_key]

    elif "model_state_dict" in checkpoint:

        state = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state = checkpoint[
            "state_dict"
        ]

    else:

        state = checkpoint

    if isinstance(state, torch.nn.Module):

        state = state.state_dict()

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,

        num_classes=2,

        min_size=config["side"],
        max_size=config["side"],

        box_score_thresh=config[
            "internal_score_threshold"
        ],

        box_nms_thresh=config[
            "internal_nms_threshold"
        ],

        box_detections_per_img=config[
            "detections_per_image"
        ]
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()
    model.float()

    del checkpoint, state

    return model, config


# ==================================================
# Image reading.
# ==================================================

verified_images = set()


def read_image(row):

    path = Path(
        row.image_path
    ).resolve()

    assert path.is_relative_to(
        MAIN.resolve()
    )

    assert path.is_file()

    key = (
        row.sha256,
        str(path)
    )

    if key not in verified_images:

        assert sha256_file(path) == row.sha256

        verified_images.add(key)

    with Image.open(path) as im:

        assert im.getexif().get(
            274, 1
        ) == 1

        image = im.convert("RGB")

    assert image.width == int(row.width)
    assert image.height == int(row.height)

    return image


# ==================================================
# Faster R-CNN prediction.
# ==================================================

@torch.inference_mode()
def predict_faster(model, image, config):

    original_width, original_height = image.size

    if config["exif_transpose"]:

        image = ImageOps.exif_transpose(image)

    if config["pre_resize"]:

        scale = min(
            1.0,
            config["side"] / max(image.size)
        )

        new_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale))
        )

        if image.size != new_size:

            image = image.resize(new_size)

    input_width, input_height = image.size

    tensor = TF.to_tensor(
        image
    ).to(
        DEVICE,
        dtype=torch.float32
    )

    synchronize()

    started = time.perf_counter()

    prediction = model([tensor])[0]

    synchronize()

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    boxes = (
        prediction["boxes"]
        .detach().cpu().numpy()
    )

    scores = (
        prediction["scores"]
        .detach().cpu().numpy()
    )

    labels = (
        prediction["labels"]
        .detach().cpu().numpy()
    )

    selected = (
        (labels == 1)
        & (scores >= CONF_FLOOR)
    )

    boxes = boxes[selected].copy()
    scores = scores[selected]

    if len(boxes):

        boxes[:, [0, 2]] *= (
            original_width / input_width
        )

        boxes[:, [1, 3]] *= (
            original_height / input_height
        )

    return boxes, scores, elapsed


# ==================================================
# YOLO prediction.
# ==================================================

@torch.inference_mode()
def predict_yolo(model, image, imgsz):

    rgb = np.asarray(image)

    bgr = np.ascontiguousarray(
        rgb[:, :, ::-1]
    )

    synchronize()

    started = time.perf_counter()

    result = model.predict(
        source=bgr,

        imgsz=imgsz,

        conf=CONF_FLOOR,

        iou=YOLO_NMS_IOU,

        max_det=YOLO_MAX_DET,

        device=0,

        quantize=32,

        augment=False,

        agnostic_nms=False,

        verbose=False,

        save=False
    )[0]

    synchronize()

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):

        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            elapsed
        )

    boxes = (
        result.boxes.xyxy
        .detach().cpu().numpy()
    )

    scores = (
        result.boxes.conf
        .detach().cpu().numpy()
    )

    classes = (
        result.boxes.cls
        .detach().cpu().numpy()
    )

    assert np.all(classes == 0)

    return boxes, scores, elapsed


# ==================================================
# Validate predictions in original coordinates.
# ==================================================

def sanitize_predictions(
    boxes,
    scores,
    width,
    height
):

    boxes = np.asarray(
        boxes,
        dtype=np.float64
    ).reshape(-1, 4)

    scores = np.asarray(
        scores,
        dtype=np.float64
    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    assert (
        (scores >= 0)
        & (scores <= 1)
    ).all()

    if not len(boxes):

        return boxes, scores

    boxes[:, [0, 2]] = np.clip(
        boxes[:, [0, 2]],
        0,
        width
    )

    boxes[:, [1, 3]] = np.clip(
        boxes[:, [1, 3]],
        0,
        height
    )

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & (scores >= CONF_FLOOR)
    )

    boxes = boxes[valid]
    scores = scores[valid]

    order = np.argsort(
        -scores,
        kind="stable"
    )

    return boxes[order], scores[order]


# ==================================================
# Cache integrity and resumable output.
# ==================================================

def read_cache(path, expected_config):

    if not path.exists():

        return {}

    records = {}

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)

            assert row["config"] == expected_config, (
                f"Cache configuration mismatch: {path}"
            )

            assert row["sha256"] not in records

            records[row["sha256"]] = row

    return records


def append_record(path, record):

    with path.open(
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(
                record,
                allow_nan=False
            ) + "\n"
        )

        f.flush()


execution_summary = []
failures = []

start_all = time.perf_counter()


# ==================================================
# Main model loop.
# ==================================================

for index, model_row in enumerate(
    selected.itertuples(index=False),
    1
):

    model_id = model_row.model_id

    print("\n" + "=" * 90)

    print(
        f"MODEL {index}/{len(selected)}: "
        f"{model_id}"
    )

    print("=" * 90)

    jobs = plan[
        plan.model_id == model_id
    ].copy()

    if args.smoke_test:

        jobs = jobs.head(5)

    assert len(jobs) > 0

    faster = (
        model_row.architecture_family
        == "FASTER_RCNN"
    )

    config = {
        "model_id": model_id,

        "checkpoint_sha256":
            model_row.checkpoint_sha256,

        "architecture_family":
            model_row.architecture_family,

        "precision": "FP32",

        "confidence_floor":
            CONF_FLOOR,

        "frozen_validation_sha256":
            plan_report["frozen_validation_sha256"],

        "torch_version": str(torch.__version__),

        "torchvision_version":
            str(torchvision.__version__)
    }

    if faster:

        config.update(
            faster_config(model_id)
        )

    else:

        imgsz = int(
            float(model_row.imgsz)
        )

        config.update({
            "imgsz": imgsz,

            "nms_iou": YOLO_NMS_IOU,

            "max_det": YOLO_MAX_DET
        })

    cache_path = (
        CACHE / f"{model_id}.jsonl"
    )

    model = None

    try:

        existing = read_cache(
            cache_path,
            config
        )

        expected_hashes = set(
            jobs.sha256
        )

        assert set(existing) <= expected_hashes

        pending = jobs[
            ~jobs.sha256.isin(existing)
        ]

        print("Images:", len(jobs))
        print("Cached:", len(existing))
        print("Pending:", len(pending))

        if pending.empty:

            print("Status: ALREADY COMPLETE")

            execution_summary.append({
                "model_id": model_id,

                "architecture_family":
                    model_row.architecture_family,

                "expected_images": len(jobs),

                "completed_images":
                    len(existing),

                "new_images": 0,

                "status": "COMPLETE"
            })

            continue

        assert sha256_file(
            model_row.weights_path
        ) == model_row.checkpoint_sha256

        if faster:

            model, faster_cfg = load_faster(
                model_row
            )

        else:

            model = YOLO(
                model_row.weights_path,
                task="detect"
            )

        print("Model loaded: PASS")
        print("Configuration:", config)

        first_row = next(
            pending.itertuples(index=False)
        )

        warmup_image = read_image(
            first_row
        )

        if faster:

            predict_faster(
                model,
                warmup_image,
                faster_cfg
            )

        else:

            predict_yolo(
                model,
                warmup_image,
                imgsz
            )

        del warmup_image

        synchronize()

        torch.cuda.reset_peak_memory_stats()

        timings = []
        new_count = 0
        total_boxes = 0

        model_start = time.perf_counter()

        for job in pending.itertuples(index=False):

            image = read_image(job)

            if faster:

                boxes, scores, elapsed = (
                    predict_faster(
                        model,
                        image,
                        faster_cfg
                    )
                )

            else:

                boxes, scores, elapsed = (
                    predict_yolo(
                        model,
                        image,
                        imgsz
                    )
                )

            boxes, scores = sanitize_predictions(
                boxes,
                scores,
                image.width,
                image.height
            )

            record = {
                "job_id": job.job_id,

                "model_id": model_id,

                "sha256": job.sha256,

                "width": image.width,

                "height": image.height,

                "coordinate_frame":
                    "RAW_IMAGE_XYXY_PIXELS",

                "boxes": boxes.tolist(),

                "scores": scores.tolist(),

                "detection_count": len(boxes),

                "max_confidence": (
                    float(scores.max())
                    if len(scores) else 0.0
                ),

                "inference_ms": elapsed,

                "config": config
            }

            append_record(
                cache_path,
                record
            )

            new_count += 1
            total_boxes += len(boxes)

            timings.append(elapsed)

            del image, boxes, scores

            if (
                new_count % 100 == 0
                or new_count == len(pending)
            ):

                completed = (
                    len(existing)
                    + new_count
                )

                print(
                    f"Progress: {completed}/{len(jobs)}"
                    f" | Mean: {np.mean(timings):.2f} ms"
                    f" | New boxes: {total_boxes}",
                    flush=True
                )

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        model_elapsed = (
            time.perf_counter() - model_start
        )

        final_cache = read_cache(
            cache_path,
            config
        )

        assert set(final_cache) == expected_hashes

        result = {
            "model_id": model_id,

            "architecture_family":
                model_row.architecture_family,

            "expected_images": len(jobs),

            "completed_images": len(final_cache),

            "new_images": new_count,

            "mean_inference_ms":
                float(np.mean(timings)),

            "median_inference_ms":
                float(np.median(timings)),

            "p95_inference_ms":
                float(np.percentile(timings, 95)),

            "peak_gpu_memory_mib":
                float(peak_memory),

            "wall_time_seconds":
                model_elapsed,

            "total_cached_boxes": sum(
                x["detection_count"]
                for x in final_cache.values()
            ),

            "images_without_predictions": sum(
                x["detection_count"] == 0
                for x in final_cache.values()
            ),

            "status": "COMPLETE"
        }

        execution_summary.append(result)

        print("\nMODEL SUMMARY")

        print(
            json.dumps(
                result,
                indent=2
            )
        )

    except Exception as exc:

        error = {
            "model_id": model_id,

            "architecture_family":
                model_row.architecture_family,

            "error": str(exc),

            "traceback":
                traceback.format_exc()
        }

        failures.append(error)

        print("\nMODEL FAILED")
        print(error["traceback"])

        (LOGS / f"{model_id}_error.json").write_text(
            json.dumps(error, indent=2),
            encoding="utf-8"
        )

    finally:

        del model
        clean_gpu()


# ==================================================
# Final execution report.
# ==================================================

summary = pd.DataFrame(
    execution_summary
)

prefix = (
    "smoke_test"
    if args.smoke_test
    else "inference"
)

summary.to_csv(
    OUT / f"{prefix}_execution_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

completed = set(
    summary.model_id
) if not summary.empty else set()

expected = set(
    selected.model_id
)

total_completed = (
    int(summary.completed_images.sum())
    if not summary.empty
    else 0
)

report = {
    "status": (
        "COMPLETE"
        if completed == expected
        else "INCOMPLETE"
    ),

    "smoke_test": args.smoke_test,

    "selected_models": len(selected),

    "completed_models": len(completed),

    "failed_models": len(failures),

    "completed_model_image_predictions":
        total_completed,

    "runtime_seconds":
        time.perf_counter() - start_all,

    "device": str(DEVICE),

    "precision": "FP32",

    "confidence_floor": CONF_FLOOR,

    "verified_unique_image_paths":
        len(verified_images),

    "test_images_used": False,

    "test_metrics_computed": False,

    "new_training_performed": False,

    "model_weights_modified": False,

    "test_datasets_modified": False,

    "failures": failures
}

(OUT / f"{prefix}_execution_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 90)
print("FINAL INFERENCE SUMMARY")
print("=" * 90)

if not summary.empty:

    print(
        summary.reindex(columns=[
            "model_id",
            "expected_images",
            "completed_images",
            "mean_inference_ms",
            "peak_gpu_memory_mib",
            "status"
        ]).to_string(index=False)
    )

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)


