from pathlib import Path
import argparse
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image
from ultralytics import YOLO

EXP = Path(__file__).resolve().parent

DATA = EXP / "data/anatomy_segmentation_v5_final"

OUT = EXP / "results/anatomy_v5_annotation_review"

WEIGHTS = (
    EXP / "models/anatomy_yolo"
    / "anatomy_yolov8s_seg_v4_expanded"
    / "weights/best.pt"
)

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff",
    ".webp",
}

GRID = 640
SEED = 42


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_polygons(path):

    polygons = []

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        cls = int(values[0])

        points = np.array(
            list(map(float, values[1:])),
            dtype=np.float64,
        ).reshape(-1, 2)

        if (
            cls not in NAMES
            or len(points) < 3
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points > 1).any()
        ):
            raise RuntimeError(
                f"Invalid polygon: {path}"
            )

        if np.allclose(points[0], points[-1]):
            points = points[:-1]

        if len(points) < 3:
            raise RuntimeError(
                f"Degenerate polygon: {path}"
            )

        polygons.append((cls, points))

    return polygons


def orientation(a, b, c):

    return (
        (b[0] - a[0]) * (c[1] - a[1])
        - (b[1] - a[1]) * (c[0] - a[0])
    )


def on_segment(a, b, c, eps=1e-10):

    return (
        min(a[0], b[0]) - eps <= c[0]
        <= max(a[0], b[0]) + eps
        and
        min(a[1], b[1]) - eps <= c[1]
        <= max(a[1], b[1]) + eps
    )


def segments_intersect(a, b, c, d):

    eps = 1e-10

    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)

    if (
        o1 * o2 < -eps
        and o3 * o4 < -eps
    ):
        return True

    for o, x, y, z in [
        (o1, a, b, c),
        (o2, a, b, d),
        (o3, c, d, a),
        (o4, c, d, b),
    ]:

        if abs(o) <= eps and on_segment(x, y, z):
            return True

    return False


def self_intersection(points):

    n = len(points)

    for i in range(n):

        a = points[i]
        b = points[(i + 1) % n]

        for j in range(i + 1, n):

            if (
                j == i
                or j == (i + 1) % n
                or (j + 1) % n == i
            ):
                continue

            c = points[j]
            d = points[(j + 1) % n]

            if segments_intersect(a, b, c, d):
                return True

    return False


def rasterize_polygon(points):

    mask = np.zeros(
        (GRID, GRID),
        dtype=np.uint8
    )

    pixels = np.round(
        points * (GRID - 1)
    ).astype(np.int32)

    cv2.fillPoly(mask, [pixels], 1)

    return mask.astype(bool)


def annotation_masks(polygons):

    masks = {
        cls: np.zeros(
            (GRID, GRID),
            dtype=bool
        )
        for cls in NAMES
    }

    stats = []

    for cls, points in polygons:

        mask = rasterize_polygon(points)

        masks[cls] |= mask

        stats.append({
            "class_id": cls,
            "vertices": len(points),
            "area_fraction": float(mask.mean()),
            "self_intersection": int(
                self_intersection(points)
            ),
        })

    return masks, stats


def predict_masks(model, image):

    result = model.predict(
        source=image,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        retina_masks=True,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )[0]

    masks = {
        cls: np.zeros(
            (GRID, GRID),
            dtype=bool
        )
        for cls in NAMES
    }

    confidence = {
        cls: 0.0
        for cls in NAMES
    }

    if result.masks is None:
        return masks, confidence

    classes = (
        result.boxes.cls
        .detach().cpu().numpy()
        .astype(int)
    )

    scores = (
        result.boxes.conf
        .detach().cpu().numpy()
    )

    predicted = (
        result.masks.data
        .detach().cpu().numpy()
    )

    if len(predicted) != len(classes):
        raise RuntimeError("Mask/class mismatch")

    for mask, cls, score in zip(
        predicted, classes, scores
    ):

        if cls not in NAMES:
            continue

        resized = cv2.resize(
            mask.astype(np.float32),
            (GRID, GRID),
            interpolation=cv2.INTER_NEAREST,
        ) > 0.5

        masks[cls] |= resized

        confidence[cls] = max(
            confidence[cls],
            float(score)
        )

    return masks, confidence


def iou(a, b):

    union = int((a | b).sum())

    if union == 0:
        return np.nan

    return float((a & b).sum() / union)


def zone_overlap(masks):

    pairs = []

    for a in NAMES:
        for b in NAMES:

            if a >= b:
                continue

            denominator = min(
                int(masks[a].sum()),
                int(masks[b].sum()),
            )

            if denominator == 0:
                continue

            pairs.append(
                float(
                    (masks[a] & masks[b]).sum()
                    / denominator
                )
            )

    return max(pairs, default=0.0)


def priority(score):

    if score >= 65:
        return "P1"

    if score >= 40:
        return "P2"

    if score >= 20:
        return "P3"

    return "P4"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if OUT.exists() and not args.smoke:
        raise RuntimeError(
            f"Output exists: {OUT}"
        )

    manifest = pd.read_csv(
        DATA / "source_manifest.csv"
    )

    train = manifest[
        manifest["split"] == "train"
    ].copy()

    if len(train) != 484:
        raise RuntimeError(
            f"Unexpected TRAIN size: {len(train)}"
        )

    if train["original_sha256"].duplicated().any():
        raise RuntimeError("Duplicate original hashes")

    model = YOLO(str(WEIGHTS))

    subset = (
        train.head(5)
        if args.smoke else train
    )

    rows = []
    objects = []

    train_dir = (
        DATA / "images/train"
    ).resolve()

    label_dir = (
        DATA / "labels/train"
    ).resolve()

    print("=" * 90)
    print("V5 ANATOMY ANNOTATION QUALITY REVIEW")
    print("=" * 90)
    print("TRAIN images:", len(subset))
    print("VALID and TEST will not be accessed.")

    for index, row in enumerate(
        subset.itertuples(index=False), 1
    ):

        image_path = Path(row.image_path).resolve()

        label_path = Path(
            row.annotation_path
        ).resolve()

        if not image_path.is_relative_to(train_dir):
            raise RuntimeError("Non-TRAIN image detected")

        if not label_path.is_relative_to(label_dir):
            raise RuntimeError("Non-TRAIN label detected")

        if sha256_file(image_path) != row.actual_sha256:
            raise RuntimeError(
                f"Image hash changed: {image_path}"
            )

        polygons = read_polygons(label_path)

        gt_masks, polygon_stats = annotation_masks(
            polygons
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        pred_masks, confidence = predict_masks(
            model, image
        )

        class_ious = []
        missing = 0
        extra = 0
        area_errors = []

        reasons = []

        for cls, name in NAMES.items():

            gt = gt_masks[cls]
            pred = pred_masks[cls]

            gt_area = float(gt.mean())
            pred_area = float(pred.mean())

            score_iou = iou(gt, pred)

            if gt.any():

                class_ious.append(score_iou)

                area_errors.append(
                    abs(gt_area - pred_area)
                    / max(gt_area, pred_area, 1e-12)
                )

                if not pred.any():

                    missing += 1
                    reasons.append(
                        f"{name}:missing_prediction"
                    )

                elif score_iou < 0.30:

                    reasons.append(
                        f"{name}:low_IoU"
                    )

            elif pred.any():

                extra += 1
                reasons.append(
                    f"{name}:extra_prediction"
                )

            objects.append({
                "sha256": row.original_sha256,
                "class_id": cls,
                "class_name": name,
                "annotation_present": int(gt.any()),
                "prediction_present": int(pred.any()),
                "iou": score_iou,
                "annotation_area": gt_area,
                "prediction_area": pred_area,
                "prediction_confidence": confidence[cls],
            })

        mean_iou = (
            float(np.mean(class_ious))
            if class_ious else 0.0
        )

        overlap = zone_overlap(gt_masks)

        intersections = sum(
            p["self_intersection"]
            for p in polygon_stats
        )

        low_vertices = sum(
            p["vertices"] <= 4
            for p in polygon_stats
        )

        tiny_polygons = sum(
            p["area_fraction"] < 0.001
            for p in polygon_stats
        )

        if intersections:
            reasons.append("self_intersection")

        if overlap > 0.15:
            reasons.append("zone_overlap")

        if low_vertices:
            reasons.append("few_vertices")

        if tiny_polygons:
            reasons.append("tiny_polygon")

        mean_area_error = (
            float(np.mean(area_errors))
            if area_errors else 0.0
        )

        # Heuristic review score, not a medical metric.
        review_score = (
            35 * (1 - mean_iou)
            + 15 * missing
            + 5 * extra
            + 20 * min(intersections, 2)
            + 15 * overlap
            + 10 * mean_area_error
            + 5 * min(low_vertices, 2)
            + 10 * min(tiny_polygons, 2)
        )

        review_score = min(
            100.0,
            review_score
        )

        rows.append({
            "sha256": row.original_sha256,
            "actual_sha256": row.actual_sha256,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "origin": row.origin,
            "source": row.source,
            "mean_mask_iou": mean_iou,
            "missing_prediction_classes": missing,
            "extra_prediction_classes": extra,
            "polygon_count": len(polygons),
            "mean_vertices": float(
                np.mean([
                    p["vertices"]
                    for p in polygon_stats
                ])
            ) if polygon_stats else 0.0,
            "self_intersections": intersections,
            "low_vertex_polygons": low_vertices,
            "tiny_polygons": tiny_polygons,
            "max_zone_overlap": overlap,
            "mean_area_error": mean_area_error,
            "review_score": review_score,
            "priority": priority(review_score),
            "reasons": ";".join(reasons),
            "status": "PENDING",
        })

        if index % 25 == 0 or index == len(subset):

            print(
                f"Processed {index}/{len(subset)}",
                flush=True
            )

    df = pd.DataFrame(rows).sort_values(
        ["review_score", "sha256"],
        ascending=[False, True],
    )

    df.insert(
        0,
        "review_rank",
        range(1, len(df) + 1)
    )

    print("\n" + "=" * 90)
    print("PRIORITY SUMMARY")
    print("=" * 90)

    print(
        df["priority"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nQUALITY SUMMARY")

    print("Mean mask IoU:", round(df.mean_mask_iou.mean(), 4))

    print(
        "Images with self-intersections:",
        int((df.self_intersections > 0).sum())
    )

    print(
        "Images with missing predicted zones:",
        int((df.missing_prediction_classes > 0).sum())
    )

    print(
        "Images with low-vertex polygons:",
        int((df.low_vertex_polygons > 0).sum())
    )

    print("\nTOP 20 REVIEW CANDIDATES")

    columns = [
        "review_rank",
        "sha256",
        "priority",
        "review_score",
        "mean_mask_iou",
        "reasons",
    ]

    print(
        df.head(20)[columns]
        .round(3)
        .to_string(index=False)
    )

    if args.smoke:

        print("\nSMOKE SUCCESS")
        print("No files created.")
        return

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    df.to_csv(
        OUT / "review_queue.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(objects).to_csv(
        OUT / "per_class_quality.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "train_images": len(df),
        "mean_mask_iou": float(
            df.mean_mask_iou.mean()
        ),
        "priority_counts": {
            str(k): int(v)
            for k, v in df.priority.value_counts().items()
        },
        "anatomy_checkpoint_sha256": sha256_file(
            WEIGHTS
        ),
        "review_score_type": "heuristic",
        "validation_accessed": False,
        "test_accessed": False,
    }

    (OUT / "quality_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nRESULTS:", OUT)
    print("QUALITY ANALYSIS COMPLETED")
    print("Original annotations unchanged.")
    print("VALID and TEST not accessed.")


if __name__ == "__main__":
    main()
