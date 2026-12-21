from pathlib import Path
import argparse
import hashlib
import json

import cv2
import numpy as np
import pandas as pd

from PIL import Image
from ultralytics import YOLO

import analyze_v5_anatomy_quality as q

EXP = Path(__file__).resolve().parent

ORIGINAL = EXP / "data/anatomy_segmentation_v5_final"
REFINED = EXP / "data/anatomy_segmentation_v5_refined"

REVIEW = EXP / "results/anatomy_v5_annotation_review"

OUT = EXP / "results/anatomy_v5_refinement_comparison"

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(df, groups):

    result = (
        df.groupby(groups)
        .agg(
            images=("sha256", "nunique"),
            original_iou=("original_iou", "mean"),
            refined_iou=("refined_iou", "mean"),
            iou_change=("iou_change", "mean"),
            annotation_iou=("annotation_iou", "mean"),
            changed_pixels_pct=("changed_pixels_pct", "mean"),
            original_area_pct=("original_area_pct", "mean"),
            refined_area_pct=("refined_area_pct", "mean"),
        )
        .reset_index()
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if OUT.exists() and not args.smoke:
        raise RuntimeError("Output already exists")

    manifest = pd.read_csv(
        ORIGINAL / "source_manifest.csv"
    )

    train = manifest[
        manifest["split"] == "train"
    ].copy()

    if len(train) != 484:
        raise RuntimeError("Unexpected TRAIN size")

    previous_config = json.loads(
        (REVIEW / "quality_summary.json")
        .read_text(encoding="utf-8")
    )

    if sha(q.WEIGHTS) != previous_config[
        "anatomy_checkpoint_sha256"
    ]:
        raise RuntimeError("V4 model checkpoint changed")

    train["corrected"] = train["annotation_path"].map(
        lambda p: sha(Path(p)) != sha(
            REFINED / Path(p).relative_to(ORIGINAL)
        )
    )

    if int(train["corrected"].sum()) != 58:
        raise RuntimeError("Unexpected corrected annotation count")

    print("=" * 90)
    print("V5 ANATOMY REFINEMENT QUALITY COMPARISON")
    print("=" * 90)

    print("TRAIN images:", len(train))
    print("Corrected:", int(train.corrected.sum()))
    print("Unchanged:", int((~train.corrected).sum()))

    model = YOLO(str(q.WEIGHTS))

    if args.smoke:

        subset = pd.concat([
            train[train.corrected].head(5),
            train[~train.corrected].head(2),
        ])

    else:

        subset = train

    image_rows = []
    class_rows = []

    for index, row in enumerate(
        subset.itertuples(index=False), 1
    ):

        image_path = Path(row.image_path)

        label_a = Path(row.annotation_path)

        label_b = (
            REFINED
            / label_a.relative_to(ORIGINAL)
        )

        if not image_path.resolve().is_relative_to(
            (ORIGINAL / "images/train").resolve()
        ):
            raise RuntimeError("Non-TRAIN image detected")

        if not label_a.resolve().is_relative_to(
            (ORIGINAL / "labels/train").resolve()
        ):
            raise RuntimeError("Non-TRAIN label detected")

        if not label_b.resolve().is_relative_to(
            (REFINED / "labels/train").resolve()
        ):
            raise RuntimeError("Non-TRAIN refined label detected")

        if sha(image_path) != row.actual_sha256:
            raise RuntimeError("Image hash changed")

        polys_a = q.read_polygons(label_a)
        polys_b = q.read_polygons(label_b)

        masks_a, stats_a = q.annotation_masks(polys_a)
        masks_b, stats_b = q.annotation_masks(polys_b)

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        predictions, confidence = q.predict_masks(
            model,
            image
        )

        current_rows = []

        for cls, name in NAMES.items():

            a = masks_a[cls]
            b = masks_b[cls]
            pred = predictions[cls]

            if not a.any() and not b.any():
                continue

            iou_a = q.iou(a, pred)
            iou_b = q.iou(b, pred)

            annotation_iou = q.iou(a, b)

            changed_pixels = float(
                (a ^ b).sum()
                / max(int((a | b).sum()), 1)
                * 100
            )

            result = {
                "sha256": row.original_sha256,
                "corrected": int(row.corrected),
                "source": row.source,
                "origin": row.origin,
                "class_id": cls,
                "class_name": name,
                "original_iou": iou_a,
                "refined_iou": iou_b,
                "iou_change": iou_b - iou_a,
                "annotation_iou": annotation_iou,
                "changed_pixels_pct": changed_pixels,
                "original_area_pct": float(a.mean() * 100),
                "refined_area_pct": float(b.mean() * 100),
                "prediction_confidence": confidence[cls],
            }

            class_rows.append(result)
            current_rows.append(result)

        if not current_rows:
            raise RuntimeError("Missing annotated classes")

        current = pd.DataFrame(current_rows)

        image_rows.append({
            "sha256": row.original_sha256,
            "corrected": int(row.corrected),
            "source": row.source,
            "origin": row.origin,
            "original_iou": current.original_iou.mean(),
            "refined_iou": current.refined_iou.mean(),
            "iou_change": current.iou_change.mean(),
            "annotation_iou": current.annotation_iou.mean(),
            "changed_pixels_pct": current.changed_pixels_pct.mean(),
            "original_overlap_pct": q.zone_overlap(masks_a) * 100,
            "refined_overlap_pct": q.zone_overlap(masks_b) * 100,
            "original_self_intersections": sum(
                x["self_intersection"] for x in stats_a
            ),
            "refined_self_intersections": sum(
                x["self_intersection"] for x in stats_b
            ),
        })

        if index % 25 == 0 or index == len(subset):

            print(
                f"Processed {index}/{len(subset)}",
                flush=True
            )

    images = pd.DataFrame(image_rows)
    classes = pd.DataFrame(class_rows)

    unchanged = images[images.corrected == 0]

    if not np.allclose(
        unchanged.original_iou,
        unchanged.refined_iou,
        equal_nan=True,
        atol=1e-10
    ):
        raise RuntimeError("Unchanged annotation mismatch")

    previous = pd.read_csv(
        REVIEW / "review_queue.csv"
    )

    check = images.merge(
        previous[["sha256", "mean_mask_iou"]],
        on="sha256",
        validate="one_to_one"
    )

    if len(check) != len(images):
        raise RuntimeError("Previous review manifest mismatch")

    difference = (
        check.original_iou
        - check.mean_mask_iou
    ).abs()

    print("\nBASELINE REPRODUCTION")
    print("Cases:", len(check))
    print("Mean difference:", difference.mean())
    print("Max difference:", difference.max())

    if difference.max() > 1e-6:
        raise RuntimeError("Original IoU baseline mismatch")

    print("\n" + "=" * 90)
    print("OVERALL IMAGE-LEVEL RESULTS")
    print("=" * 90)

    groups = {
        "ALL_IMAGES": images,
        "CORRECTED_ONLY": images[images.corrected == 1],
        "UNCHANGED_ONLY": unchanged,
    }

    summary_rows = []

    for name, group in groups.items():

        summary_rows.append({
            "group": name,
            "images": len(group),
            "original_iou_pct": group.original_iou.mean() * 100,
            "refined_iou_pct": group.refined_iou.mean() * 100,
            "change_pp": group.iou_change.mean() * 100,
            "annotation_iou_pct": group.annotation_iou.mean() * 100,
            "changed_pixels_pct": group.changed_pixels_pct.mean(),
            "original_overlap_pct": group.original_overlap_pct.mean(),
            "refined_overlap_pct": group.refined_overlap_pct.mean(),
        })

    summary = pd.DataFrame(summary_rows)

    print(
        summary.round(4).to_string(index=False)
    )

    corrected = images[
        images.corrected == 1
    ].copy()

    print("\nCORRECTED IMAGES")

    tolerance = 1e-8

    print(
        "V4 agreement improved:",
        int((corrected.iou_change > tolerance).sum())
    )

    print(
        "V4 agreement decreased:",
        int((corrected.iou_change < -tolerance).sum())
    )

    print(
        "V4 agreement unchanged:",
        int((corrected.iou_change.abs() <= tolerance).sum())
    )

    print(
        "Mean annotation IoU:",
        round(corrected.annotation_iou.mean() * 100, 4)
    )

    print(
        "Mean changed pixels:",
        round(corrected.changed_pixels_pct.mean(), 4)
    )

    print("\nGEOMETRY")

    print(
        "Original self-intersecting polygons:",
        images.original_self_intersections.sum()
    )

    print(
        "Refined self-intersecting polygons:",
        images.refined_self_intersections.sum()
    )

    print("\n" + "=" * 90)
    print("PER-CLASS RESULTS - ALL IMAGES")
    print("=" * 90)

    per_class_all = summarize(
        classes,
        ["class_name"]
    )

    print(
        per_class_all.round(4).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("PER-CLASS RESULTS - CORRECTED IMAGES")
    print("=" * 90)

    per_class_corrected = summarize(
        classes[classes.corrected == 1],
        ["class_name"]
    )

    print(
        per_class_corrected.round(4).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("MOST CHANGED ANNOTATIONS")
    print("=" * 90)

    columns = [
        "sha256",
        "source",
        "original_iou",
        "refined_iou",
        "annotation_iou",
        "changed_pixels_pct",
    ]

    print(
        corrected.sort_values(
            "changed_pixels_pct",
            ascending=False
        ).head(15)[columns]
        .round(4)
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

    images.to_csv(
        OUT / "per_image_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    classes.to_csv(
        OUT / "per_class_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUT / "comparison_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    per_class_all.to_csv(
        OUT / "per_class_all_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    per_class_corrected.to_csv(
        OUT / "per_class_corrected_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nRESULTS:", OUT)
    print("QUALITY COMPARISON COMPLETED")
    print("Annotations unchanged.")
    print("VALID and TEST not accessed.")


if __name__ == "__main__":
    main()
