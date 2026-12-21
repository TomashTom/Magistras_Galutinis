from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image
from ultralytics import YOLO

import analyze_v5_anatomy_quality as q


ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "data/anatomy_segmentation_v5_refined"

OLD_REVIEW = ROOT / "results/anatomy_v5_annotation_review"

OUT = ROOT / "results/anatomy_v5_annotation_review_v2"

MODEL_ROOT = ROOT / "models/anatomy_yolo"

MODELS = {
    "V4": (
        MODEL_ROOT
        / "anatomy_yolov8s_seg_v4_expanded"
        / "weights/best.pt"
    ),
    "V5_Original": (
        MODEL_ROOT
        / "anatomy_yolov8s_seg_v5_original"
        / "weights/best.pt"
    ),
    "V5_Refined": (
        MODEL_ROOT
        / "anatomy_yolov8s_seg_v5_refined"
        / "weights/best.pt"
    ),
}

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

REVIEW_COUNT = 60
DISTAL_QUOTA = 40


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def safe_mean(values):

    values = list(values)

    return float(np.mean(values)) if values else 0.0


def load_manifest():

    manifest = pd.read_csv(
        DATASET / "source_manifest.csv"
    )

    train = manifest[
        manifest["split"] == "train"
    ].copy()

    if len(train) != 484:

        raise RuntimeError(
            f"Unexpected TRAIN size: {len(train)}"
        )

    if train.original_sha256.duplicated().any():

        raise RuntimeError(
            "Duplicate manifest identifiers"
        )

    progress = json.loads(
        (OLD_REVIEW / "editor_progress.json")
        .read_text(encoding="utf-8")
    )

    train["previously_reviewed"] = (
        train.original_sha256.isin(progress)
    )

    train["previous_status"] = (
        train.original_sha256.map(
            lambda key:
                progress.get(key, {}).get(
                    "status", "NOT_REVIEWED"
                )
        )
    )

    return train


def compare_masks(a, b):

    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)

    union = np.logical_or(a, b).sum()

    if union == 0:

        return 1.0

    intersection = np.logical_and(a, b).sum()

    return float(
        intersection / union
    )


def polygon_complexity(polygons, cls):

    counts = [
        len(points)
        for label, points in polygons
        if label == cls
    ]

    return {
        "polygon_count": len(counts),
        "vertex_count": sum(counts),
        "low_vertex_polygons": sum(
            n <= 4 for n in counts
        ),
    }


def analyze_zone(
    cls,
    gt,
    predictions,
    confidences,
    polygons,
):

    gt = np.asarray(
        gt,
        dtype=bool
    )

    masks = {
        name: np.asarray(
            predictions[name][cls],
            dtype=bool
        )
        for name in MODELS
    }

    present = bool(gt.any())

    agreement = {
        name: compare_masks(gt, mask)
        for name, mask in masks.items()
    }

    pairwise = [
        compare_masks(
            masks[a],
            masks[b]
        )
        for a, b in itertools.combinations(
            MODELS,
            2
        )
    ]

    model_consensus = safe_mean(pairwise)

    votes = np.sum(
        np.stack(list(masks.values())),
        axis=0
    )

    consensus_mask = votes >= 2

    union_mask = votes >= 1

    disagreement_mask = (
        (votes > 0) & (votes < 3)
    )

    uncertainty = float(
        disagreement_mask.sum()
        / max(int(union_mask.sum()), 1)
    )

    consensus_iou = compare_masks(
        gt,
        consensus_mask
    )

    missing_predictions = sum(
        present and not mask.any()
        for mask in masks.values()
    )

    extra_predictions = sum(
        not present and mask.any()
        for mask in masks.values()
    )

    complexity = polygon_complexity(
        polygons,
        cls
    )

    reasons = []

    # Model disagreement is a review signal,
    # not proof of annotation error.

    if present:

        score = (
            35.0 * (1.0 - consensus_iou)
            + 20.0 * (
                1.0 - safe_mean(
                    agreement.values()
                )
            )
            + 20.0 * uncertainty
            + 5.0 * missing_predictions
            + 5.0 * min(
                complexity["low_vertex_polygons"],
                2
            )
        )

        if consensus_iou < 0.60:
            reasons.append("low_consensus_iou")

        if uncertainty > 0.30:
            reasons.append("model_disagreement")

        if missing_predictions:
            reasons.append("missing_predictions")

        if complexity["low_vertex_polygons"]:
            reasons.append("simple_polygon")

    else:

        # An absent annotation may be correct
        # when the anatomical zone is not visible.

        score = 0.0

        if extra_predictions >= 2:

            score = (
                15.0
                + 15.0 * model_consensus
            )

            reasons.append(
                "possible_missing_annotation"
            )

    return {
        "class_id": cls,
        "class_name": NAMES[cls],
        "gt_present": int(present),
        "gt_area_pct": float(
            gt.mean() * 100
        ),
        "iou_v4": agreement["V4"],
        "iou_v5_original": agreement["V5_Original"],
        "iou_v5_refined": agreement["V5_Refined"],
        "mean_model_iou": safe_mean(
            agreement.values()
        ),
        "consensus_iou": consensus_iou,
        "model_pairwise_iou": model_consensus,
        "disagreement_fraction": uncertainty,
        "missing_predictions": missing_predictions,
        "extra_predictions": extra_predictions,
        "confidence_v4": float(
            confidences["V4"][cls]
        ),
        "confidence_v5_original": float(
            confidences["V5_Original"][cls]
        ),
        "confidence_v5_refined": float(
            confidences["V5_Refined"][cls]
        ),
        **complexity,
        "zone_score": min(score, 100.0),
        "reasons": ";".join(reasons),
    }


def build_review_queue(images):

    remaining = images[
        ~images.previously_reviewed
    ].copy()

    # Distal-focused review.

    distal = remaining[
        remaining.distal_present == 1
    ].sort_values(
        ["distal_score", "review_score", "sha256"],
        ascending=[False, False, True]
    )

    first = distal.head(
        DISTAL_QUOTA
    ).copy()

    first["selection_reason"] = (
        "DISTAL_PRIORITY"
    )

    remaining = remaining[
        ~remaining.sha256.isin(first.sha256)
    ]

    # Other anatomy problems.

    second = remaining.sort_values(
        ["review_score", "sha256"],
        ascending=[False, True]
    ).head(
        REVIEW_COUNT - len(first)
    ).copy()

    second["selection_reason"] = (
        "GENERAL_PRIORITY"
    )

    queue = pd.concat(
        [first, second],
        ignore_index=True
    )

    queue.insert(
        0,
        "editor_rank",
        range(1, len(queue) + 1)
    )

    return queue


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if OUT.exists() and not args.smoke:

        raise RuntimeError(
            "Output directory already exists"
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable"
        )

    train = load_manifest()

    print("=" * 100)
    print("V5 ANATOMY REFINEMENT V2 ANALYSIS")
    print("=" * 100)

    print("TRAIN:", len(train))

    print(
        "Previously reviewed:",
        int(train.previously_reviewed.sum())
    )

    print(
        "Not reviewed:",
        int((~train.previously_reviewed).sum())
    )

    print("\nMODELS")

    networks = {}
    checkpoints = {}

    for name, path in MODELS.items():

        if not path.is_file():

            raise FileNotFoundError(path)

        checkpoints[name] = sha(path)

        print(name, "|", path)
        print("SHA256:", checkpoints[name])

        networks[name] = YOLO(
            str(path)
        )

        actual_names = {
            int(k): str(v)
            for k, v in networks[name].names.items()
        }

        if actual_names != NAMES:

            raise RuntimeError(
                f"Unexpected classes in {name}: "
                f"{actual_names}"
            )

    if args.smoke:

        subset = pd.concat([
            train[train.previously_reviewed].head(2),
            train[~train.previously_reviewed].head(3),
        ])

    else:

        subset = train

    image_rows = []
    zone_rows = []

    for index, row in enumerate(
        subset.itertuples(index=False),
        1
    ):

        image_path = Path(row.image_path)

        label_path = Path(
            row.annotation_path
        )

        if not image_path.resolve().is_relative_to(
            (DATASET / "images/train").resolve()
        ):

            raise RuntimeError(
                "Non-TRAIN image detected"
            )

        if not label_path.resolve().is_relative_to(
            (DATASET / "labels/train").resolve()
        ):

            raise RuntimeError(
                "Non-TRAIN annotation detected"
            )

        if sha(image_path) != row.actual_sha256:

            raise RuntimeError(
                "Image hash mismatch"
            )

        polygons = q.read_polygons(
            label_path
        )

        gt_masks, polygon_stats = (
            q.annotation_masks(polygons)
        )

        with Image.open(image_path) as source:

            image = source.convert("RGB")

        predictions = {}
        confidences = {}

        for name, model in networks.items():

            masks, conf = q.predict_masks(
                model,
                image
            )

            predictions[name] = masks
            confidences[name] = conf

        current_zones = []

        for cls in NAMES:

            result = analyze_zone(
                cls,
                gt_masks[cls],
                predictions,
                confidences,
                polygons
            )

            result.update({
                "sha256": row.original_sha256,
                "source": row.source,
                "origin": row.origin,
                "previously_reviewed": (
                    row.previously_reviewed
                ),
                "previous_status": (
                    row.previous_status
                ),
            })

            current_zones.append(result)
            zone_rows.append(result)

        by_class = {
            z["class_id"]: z
            for z in current_zones
        }

        present_zones = [
            z for z in current_zones
            if z["gt_present"]
        ]

        if not present_zones:

            raise RuntimeError(
                "Empty annotation"
            )

        overlap = float(
            q.zone_overlap(gt_masks)
        )

        intersections = sum(
            x["self_intersection"]
            for x in polygon_stats
        )

        mean_score = safe_mean(
            z["zone_score"]
            for z in present_zones
        )

        max_score = max(
            z["zone_score"]
            for z in current_zones
        )

        # Image-level priority score.

        review_score = (
            0.60 * max_score
            + 0.40 * mean_score
            + min(overlap * 100, 10.0)
            + 15.0 * intersections
        )

        reasons = [
            z["class_name"] + ":" + z["reasons"]
            for z in current_zones
            if z["reasons"]
        ]

        image_rows.append({
            "sha256": row.original_sha256,
            "image_path": str(image_path),
            "annotation_path": str(label_path),
            "source": row.source,
            "origin": row.origin,
            "previously_reviewed": (
                row.previously_reviewed
            ),
            "previous_status": (
                row.previous_status
            ),
            "distal_present": by_class[0]["gt_present"],
            "distal_score": by_class[0]["zone_score"],
            "proximal_score": by_class[1]["zone_score"],
            "shaft_score": by_class[2]["zone_score"],
            "mean_mask_iou": safe_mean(
                z["mean_model_iou"]
                for z in present_zones
            ),
            "mean_consensus_iou": safe_mean(
                z["consensus_iou"]
                for z in present_zones
            ),
            "mean_disagreement": safe_mean(
                z["disagreement_fraction"]
                for z in present_zones
            ),
            "zone_overlap_pct": overlap * 100,
            "self_intersections": intersections,
            "polygon_count": len(polygons),
            "review_score": min(review_score, 100.0),
            "reasons": " | ".join(reasons),
        })

        if index % 20 == 0 or index == len(subset):

            print(
                f"Processed {index}/{len(subset)}",
                flush=True
            )

    images = pd.DataFrame(
        image_rows
    )

    zones = pd.DataFrame(
        zone_rows
    )

    images = images.sort_values(
        ["review_score", "sha256"],
        ascending=[False, True]
    )

    images["priority"] = pd.cut(
        images["review_score"],
        bins=[-1, 25, 45, 65, 101],
        labels=["P4", "P3", "P2", "P1"]
    ).astype(str)

    images["score"] = images[
        "review_score"
    ]

    print("\n" + "=" * 100)
    print("ANATOMICAL ZONE SUMMARY")
    print("=" * 100)

    present = zones[
        zones.gt_present == 1
    ]

    summary = (
        present.groupby("class_name")
        .agg(
            images=("sha256", "nunique"),
            iou_v4=("iou_v4", "mean"),
            iou_v5_original=(
                "iou_v5_original", "mean"
            ),
            iou_v5_refined=(
                "iou_v5_refined", "mean"
            ),
            consensus_iou=(
                "consensus_iou", "mean"
            ),
            disagreement=(
                "disagreement_fraction", "mean"
            ),
            mean_priority=(
                "zone_score", "mean"
            ),
        )
        .reset_index()
    )

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nPRIORITIES")

    print(
        pd.crosstab(
            images.priority,
            images.previously_reviewed
        ).to_string()
    )

    print(
        "\nSelf-intersecting polygons:",
        images.self_intersections.sum()
    )

    queue = build_review_queue(
        images
    )

    print("\n" + "=" * 100)
    print("SELECTED REVIEW CASES")
    print("=" * 100)

    print("Selected:", len(queue))

    print(
        queue.selection_reason
        .value_counts()
        .to_string()
    )

    columns = [
        "editor_rank",
        "source",
        "priority",
        "distal_score",
        "proximal_score",
        "shaft_score",
        "mean_mask_iou",
        "review_score",
    ]

    print(
        queue[columns]
        .head(20)
        .round(4)
        .to_string(index=False)
    )

    if args.smoke:

        print("\nSMOKE TEST PASSED")
        print("No files created.")
        return

    if len(queue) != REVIEW_COUNT:

        raise RuntimeError(
            "Unexpected review queue size"
        )

    if queue.previously_reviewed.any():

        raise RuntimeError(
            "Previously reviewed images selected"
        )

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    images.to_csv(
        OUT / "review_queue.csv",
        index=False,
        encoding="utf-8-sig"
    )

    zones.to_csv(
        OUT / "per_class_quality.csv",
        index=False,
        encoding="utf-8-sig"
    )

    queue.to_csv(
        OUT / "editor_review_queue.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUT / "zone_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    config = {
        "dataset": str(DATASET),
        "images_analyzed": len(images),
        "selected_for_review": len(queue),
        "previously_reviewed": int(
            images.previously_reviewed.sum()
        ),
        "not_previously_reviewed": int(
            (~images.previously_reviewed).sum()
        ),
        "distal_priority_count": int(
            (
                queue.selection_reason
                == "DISTAL_PRIORITY"
            ).sum()
        ),
        "model_checkpoint_sha256": checkpoints,
        "annotation_quality_note": (
            "Model predictions are review indicators, "
            "not anatomical ground truth."
        ),
        "test_accessed": False,
    }

    (OUT / "quality_summary.json").write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nRESULTS:", OUT)
    print("ANALYSIS COMPLETED")
    print("No annotations modified.")
    print("VALID and TEST not accessed.")


if __name__ == "__main__":
    main()
