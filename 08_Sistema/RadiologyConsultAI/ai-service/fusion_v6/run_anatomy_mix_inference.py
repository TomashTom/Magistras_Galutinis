from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from ultralytics import YOLO

import prepare_anatomy_mix_inventory as inv


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

VALID = ROOT / "validation_final"
INVENTORY = ROOT / "inventory"
OUT = ROOT / "inference"

CACHE = OUT / "prediction_cache"

IMGSZ = 640
CONF = 0.25
NMS_IOU = 0.70
DEVICE = 0

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

GROUPS = {
    "ALL": [
        "A1_V1",
        "A2_V2",
        "A3_V3",
        "A4_V4",
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
    ],

    "MODERN": [
        "A4_V4",
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
    ],

    "V5": [
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
    ],

    "LEGACY": [
        "A1_V1",
        "A2_V2",
        "A3_V3",
    ],
}


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def safe_div(a, b):

    return float(a / b) if b else np.nan


def synchronize():

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def validate_file(path, expected):

    path = inv.safe_path(Path(path))

    if not path.is_file():
        raise FileNotFoundError(path)

    if sha(path) != expected:

        raise RuntimeError(
            f"File changed: {path}"
        )

    return path


def load_manifests():

    lock_path = VALID / "_FROZEN.json"

    if not lock_path.is_file():

        raise RuntimeError(
            "Frozen validation manifests required."
        )

    lock = json.loads(
        lock_path.read_text(encoding="utf-8")
    )

    if lock["status"] != "FROZEN":
        raise RuntimeError("Validation not frozen")

    expected = {
        row["group"]: row["manifest_sha256"]
        for row in lock["groups"]
    }

    groups = {}

    for group in GROUPS:

        path = VALID / f"{group}_validation.csv"

        validate_file(
            path,
            expected[group]
        )

        df = pd.read_csv(path)

        if df.identity.duplicated().any():

            raise RuntimeError(
                f"Duplicate identities: {group}"
            )

        groups[group] = df

    return groups


def read_image(path):

    with Image.open(path) as source:

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    return np.asarray(image).copy()


def read_ground_truth(path, height, width):

    masks = np.zeros(
        (3, height, width),
        dtype=np.uint8
    )

    text = Path(path).read_text(
        encoding="utf-8-sig"
    )

    for line in text.splitlines():

        if not line.strip():
            continue

        values = line.split()

        cls = int(values[0])

        if cls not in NAMES:
            raise RuntimeError(
                f"Unknown class: {cls}"
            )

        coords = np.asarray(
            values[1:],
            dtype=float
        ).reshape(-1, 2)

        if len(coords) < 3:

            raise RuntimeError(
                f"Invalid polygon: {path}"
            )

        if not np.isfinite(coords).all():

            raise RuntimeError(
                f"Invalid coordinates: {path}"
            )

        if ((coords < 0) | (coords > 1)).any():

            raise RuntimeError(
                f"Coordinates outside image: {path}"
            )

        coords[:, 0] *= width
        coords[:, 1] *= height

        coords = np.round(
            coords
        ).astype(np.int32)

        coords[:, 0] = np.clip(
            coords[:, 0], 0, width - 1
        )

        coords[:, 1] = np.clip(
            coords[:, 1], 0, height - 1
        )

        cv2.fillPoly(
            masks[cls],
            [coords],
            1
        )

    return masks.astype(bool)


def get_cache_path(model_id, image_hash):

    return (
        CACHE
        / model_id
        / f"{image_hash}.npz"
    )


def predict(model, image):

    height, width = image.shape[:2]

    synchronize()
    start = time.perf_counter()

    result = model.predict(
        source=cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        ),
        imgsz=IMGSZ,
        conf=CONF,
        iou=NMS_IOU,
        device=DEVICE,
        retina_masks=True,
        verbose=False,
        save=False,
        augment=False,
    )[0]

    synchronize()

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    masks = np.zeros(
        (3, height, width),
        dtype=bool
    )

    confidence_maps = np.zeros(
        (3, height, width),
        dtype=np.uint8
    )

    class_confidence = np.zeros(
        3,
        dtype=np.float32
    )

    instances = np.zeros(
        3,
        dtype=np.int32
    )

    if result.masks is not None:

        predicted_masks = (
            result.masks.data
            .detach()
            .cpu()
            .numpy()
        )

        classes = (
            result.boxes.cls
            .detach()
            .cpu()
            .numpy()
            .astype(int)
        )

        scores = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        if not (
            len(predicted_masks)
            == len(classes)
            == len(scores)
        ):

            raise RuntimeError(
                "Mask/box count mismatch"
            )

        for mask, cls, conf in zip(
            predicted_masks,
            classes,
            scores
        ):

            if cls not in NAMES:
                raise RuntimeError(
                    f"Unexpected class {cls}"
                )

            if mask.shape != (height, width):

                raise RuntimeError(
                    "Unexpected retina mask geometry: "
                    f"{mask.shape} vs {(height, width)}"
                )

            binary = mask > 0.5

            masks[cls] |= binary

            confidence = int(
                round(float(conf) * 255)
            )

            confidence_maps[cls][binary] = (
                np.maximum(
                    confidence_maps[cls][binary],
                    confidence
                )
            )

            class_confidence[cls] = max(
                class_confidence[cls],
                float(conf)
            )

            instances[cls] += 1

    return {
        "masks": masks,
        "confidence_maps": confidence_maps,
        "class_confidence": class_confidence,
        "instances": instances,
        "elapsed_ms": elapsed,
    }


def save_prediction(path, prediction):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp,
        masks=prediction["masks"],
        confidence_maps=prediction[
            "confidence_maps"
        ],
        class_confidence=prediction[
            "class_confidence"
        ],
        instances=prediction["instances"],
        elapsed_ms=prediction["elapsed_ms"],
    )

    temp.replace(path)


def load_prediction(path):

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        return {
            key: data[key]
            for key in data.files
        }


def mask_metrics(gt, pred):

    gt = gt.astype(bool)
    pred = pred.astype(bool)

    tp = int((gt & pred).sum())

    fp = int((~gt & pred).sum())

    fn = int((gt & ~pred).sum())

    gt_pixels = int(gt.sum())
    pred_pixels = int(pred.sum())

    return {
        "gt_present": bool(gt_pixels),
        "pred_present": bool(pred_pixels),
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "iou": safe_div(
            tp, tp + fp + fn
        ),
        "dice": safe_div(
            2 * tp,
            2 * tp + fp + fn
        ),
        "precision": safe_div(
            tp, tp + fp
        ),
        "recall": safe_div(
            tp, tp + fn
        ),
    }


def zone_overlap(masks):

    total = masks.astype(
        np.uint8
    ).sum(axis=0)

    union = int((total > 0).sum())

    overlap = int((total > 1).sum())

    return safe_div(overlap, union)


def summarize(df):

    rows = []

    for (group, model), subset in df.groupby(
        ["group", "model"]
    ):

        zone_ious = []
        zone_dice = []

        present = subset[
            subset.gt_present
        ]

        absent = subset[
            ~subset.gt_present
        ]

        row = {
            "group": group,
            "model": model,
            "images": subset.case_id.nunique(),
            "zone_recall": safe_div(
                int(present.pred_present.sum()),
                len(present)
            ),
            "false_zone_rate": safe_div(
                int(absent.pred_present.sum()),
                len(absent)
            ),
            "missed_zones": int(
                (~present.pred_present).sum()
            ),
            "false_zones": int(
                absent.pred_present.sum()
            ),
            "pixel_precision_micro": safe_div(
                subset.tp_pixels.sum(),
                subset.tp_pixels.sum()
                + subset.fp_pixels.sum()
            ),
            "pixel_recall_micro": safe_div(
                subset.tp_pixels.sum(),
                subset.tp_pixels.sum()
                + subset.fn_pixels.sum()
            ),
        }

        for zone in NAMES.values():

            zone_data = present[
                present.zone == zone
            ]

            mean_iou = zone_data.iou.mean()
            mean_dice = zone_data.dice.mean()

            row[f"{zone}_iou"] = mean_iou
            row[f"{zone}_dice"] = mean_dice

            zone_ious.append(mean_iou)
            zone_dice.append(mean_dice)

        row["macro_iou"] = float(
            np.nanmean(zone_ious)
        )

        row["macro_dice"] = float(
            np.nanmean(zone_dice)
        )

        image_rows = subset.drop_duplicates(
            "case_id"
        )

        row["mean_zone_overlap"] = (
            image_rows.zone_overlap.mean()
        )

        row["mean_inference_ms"] = (
            image_rows.elapsed_ms.mean()
        )

        rows.append(row)

    return pd.DataFrame(rows)


def main():

    print("=" * 100)
    print("ANATOMY MIX - INDIVIDUAL MODEL INFERENCE")
    print("=" * 100)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU unavailable"
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print("Image size:", IMGSZ)
    print("Confidence:", CONF)
    print("NMS IoU:", NMS_IOU)

    groups = load_manifests()

    models = pd.read_csv(
        INVENTORY / "model_inventory.csv"
    )

    if not (models.status == "OK").all():

        raise RuntimeError(
            "Model inventory invalid"
        )

    weights = {}

    for row in models.itertuples(index=False):

        weights[row.model] = validate_file(
            row.weights,
            row.weights_sha256
        )

    combined = pd.concat(
        groups.values(),
        ignore_index=True
    )

    for row in combined.drop_duplicates(
        ["image_path", "annotation_path"]
    ).itertuples(index=False):

        validate_file(
            row.image_path,
            row.image_sha256
        )

        validate_file(
            row.annotation_path,
            row.annotation_sha256
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {
        "imgsz": IMGSZ,
        "confidence": CONF,
        "nms_iou": NMS_IOU,
        "retina_masks": True,
        "augment": False,
        "device": DEVICE,
        "groups": GROUPS,
        "weights_sha256": {
            name: sha(path)
            for name, path in weights.items()
        },
        "validation_lock_sha256":
            sha(VALID / "_FROZEN.json"),
        "torch_version": torch.__version__,
        "test_accessed": False,
    }

    config_path = OUT / "inference_config.json"

    if config_path.exists():

        old = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        if old != config:

            raise RuntimeError(
                "Inference configuration changed. "
                "Existing cache cannot be reused."
            )

    else:

        config_path.write_text(
            json.dumps(config, indent=2),
            encoding="utf-8"
        )

    expected_predictions = 0
    tasks = {}

    for model_id in weights:

        frames = [
            groups[group]
            for group, members in GROUPS.items()
            if model_id in members
        ]

        tasks[model_id] = (
            pd.concat(
                frames,
                ignore_index=True
            )
            .drop_duplicates("image_sha256")
        )

        expected_predictions += len(
            tasks[model_id]
        )

    print("\nPLANNED UNIQUE PREDICTIONS")

    for model_id, cases in tasks.items():

        print(
            model_id,
            "| Images:",
            len(cases)
        )

    print("Total:", expected_predictions)

    # =================================================
    # Stage 1 - Generate and cache predictions
    # =================================================

    for model_id, cases in tasks.items():

        print("\n" + "=" * 100)
        print("MODEL:", model_id)
        print("=" * 100)

        pending = [
            row
            for row in cases.itertuples(index=False)
            if not get_cache_path(
                model_id,
                row.image_sha256
            ).exists()
        ]

        print("Required:", len(cases))
        print("Cached:", len(cases) - len(pending))
        print("Pending:", len(pending))

        if not pending:
            continue

        model = YOLO(
            str(weights[model_id])
        )

        actual_names = {
            int(k): str(v)
            for k, v in model.names.items()
        }

        if actual_names != NAMES:

            raise RuntimeError(
                f"Class mapping changed: {actual_names}"
            )

        # GPU warmup - no test data.

        predict(
            model,
            np.zeros(
                (640, 640, 3),
                dtype=np.uint8
            )
        )

        for index, row in enumerate(
            pending, 1
        ):

            image = read_image(
                inv.safe_path(
                    Path(row.image_path)
                )
            )

            prediction = predict(
                model,
                image
            )

            save_prediction(
                get_cache_path(
                    model_id,
                    row.image_sha256
                ),
                prediction
            )

            if (
                index % 10 == 0
                or index == len(pending)
            ):

                print(
                    f"{model_id}: "
                    f"{index}/{len(pending)}",
                    flush=True
                )

        del model
        torch.cuda.empty_cache()

    # =================================================
    # Stage 2 - Evaluate frozen validation references
    # =================================================

    records = []

    for group, cases in groups.items():

        print("\nEVALUATING GROUP:", group)

        for row in cases.itertuples(index=False):

            image = read_image(
                row.image_path
            )

            height, width = image.shape[:2]

            gt = read_ground_truth(
                row.annotation_path,
                height,
                width
            )

            for model_id in GROUPS[group]:

                prediction = load_prediction(
                    get_cache_path(
                        model_id,
                        row.image_sha256
                    )
                )

                masks = prediction["masks"]

                if masks.shape != gt.shape:

                    raise RuntimeError(
                        f"Prediction geometry mismatch: "
                        f"{row.case_id} {model_id}"
                    )

                overlap = zone_overlap(masks)

                for cls, zone in NAMES.items():

                    metrics = mask_metrics(
                        gt[cls],
                        masks[cls]
                    )

                    records.append({
                        "group": group,
                        "case_id": row.case_id,
                        "identity": row.identity,
                        "image_sha256":
                            row.image_sha256,
                        "annotation_sha256":
                            row.annotation_sha256,
                        "patient_known":
                            row.patient_known,
                        "patients": row.patients,
                        "model": model_id,
                        "zone": zone,
                        "confidence": float(
                            prediction[
                                "class_confidence"
                            ][cls]
                        ),
                        "instances": int(
                            prediction[
                                "instances"
                            ][cls]
                        ),
                        "zone_overlap": overlap,
                        "elapsed_ms": float(
                            prediction["elapsed_ms"]
                        ),
                        **metrics,
                    })

    detail = pd.DataFrame(records)

    expected_rows = sum(
        len(groups[group])
        * len(members)
        * 3
        for group, members in GROUPS.items()
    )

    if len(detail) != expected_rows:

        raise RuntimeError(
            "Evaluation row count mismatch"
        )

    detail.to_csv(
        OUT / "per_image_per_zone.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = summarize(detail)

    summary = summary.sort_values(
        ["group", "macro_iou"],
        ascending=[True, False]
    )

    summary.to_csv(
        OUT / "individual_model_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    known = summarize(
        detail[detail.patient_known]
    )

    known.to_csv(
        OUT / "known_patient_sensitivity_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 100)
    print("INDIVIDUAL MODEL COMPARISON")
    print("=" * 100)

    columns = [
        "group",
        "model",
        "images",
        "macro_iou",
        "macro_dice",
        "Distal_iou",
        "Proximal_iou",
        "Shaft_iou",
        "zone_recall",
        "false_zone_rate",
    ]

    table = summary[columns].copy()

    for col in columns[3:]:

        table[col] = (
            table[col] * 100
        ).round(2)

    print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("BEST INDIVIDUAL MODELS BY GROUP")
    print("=" * 100)

    for group in GROUPS:

        subset = summary[
            summary.group == group
        ]

        print("\nGROUP:", group)

        for metric in [
            "macro_iou",
            "Distal_iou",
            "Proximal_iou",
            "Shaft_iou",
        ]:

            best = subset.loc[
                subset[metric].idxmax()
            ]

            print(
                metric,
                "|",
                best.model,
                "|",
                round(best[metric] * 100, 2),
                "%"
            )

    completion = {
        "status": "COMPLETED",
        "models": len(weights),
        "groups": len(GROUPS),
        "unique_model_image_predictions":
            expected_predictions,
        "evaluation_rows": len(detail),
        "test_accessed": False,
    }

    (OUT / "_COMPLETED.json").write_text(
        json.dumps(
            completion,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("ANATOMY INFERENCE COMPLETED")
    print("=" * 100)

    print(
        "Unique model-image predictions:",
        expected_predictions
    )

    print(
        "Per-image/per-zone rows:",
        len(detail)
    )

    print("RESULTS:", OUT)
    print("Original datasets unchanged.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

