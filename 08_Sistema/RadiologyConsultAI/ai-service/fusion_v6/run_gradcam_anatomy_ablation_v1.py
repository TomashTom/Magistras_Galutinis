from pathlib import Path
import json
import argparse

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from ultralytics import YOLO

import run_v4_v5_gradcam_anatomy_fusion as af
import run_v4_v5_gradcam_layer_selection as old

EXP = Path(__file__).resolve().parent

PREVIOUS = (
    EXP / "results/gradcam_v4_v5_anatomy_fusion_v1"
)

OUT = (
    EXP / "results/gradcam_anatomy_ablation_v1"
)

METHODS = [
    "Random_Full_Canvas",
    "Random_Image",
    "Random_Anatomy",
    "Anatomy_Centroid",
    "Anatomy_Distance_Center",
    "Standard_GradCAM",
    "Hard_Anatomy_GradCAM",
    "Soft_Anatomy_GradCAM",
]


def image_content_mask(image, size):

    mask = Image.new("L", image.size, 255)

    padded = ImageOps.pad(
        mask,
        (size, size),
        method=Image.Resampling.NEAREST,
        color=0,
        centering=(0.5, 0.5),
    )

    return np.asarray(padded) > 0


def random_hit_probability(region, bbox):

    count = int(region.sum())

    if count == 0:
        return 0.0

    return float((region & bbox).sum() / count)


def centroid_hit(mask, bbox):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return 0.0

    x = int(round(xs.mean()))
    y = int(round(ys.mean()))

    return float(bbox[y, x])


def distance_center_hit(mask, bbox):

    if not mask.any():
        return 0.0

    distance = cv2.distanceTransform(
        mask.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )

    y, x = np.unravel_index(
        int(np.argmax(distance)),
        distance.shape,
    )

    return float(bbox[y, x])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found")

    if OUT.exists() and not args.smoke:
        raise RuntimeError("Output already exists")

    print("=" * 90)
    print("GRAD-CAM ANATOMY ABLATION EXPERIMENT")
    print("=" * 90)

    anatomy_model = YOLO(
        str(af.ANATOMY_WEIGHTS)
    )

    rows = []

    for version, model in af.EXPERIMENTS:

        folder = PREVIOUS / version / model

        manifest = pd.read_csv(
            folder / "evaluation_manifest.csv"
        )

        previous = pd.read_csv(
            folder / "anatomy_cam_per_image.csv"
        )

        previous_masks = pd.read_csv(
            folder / "anatomy_mask_quality.csv"
        ).set_index("sha256")

        config = json.loads(
            (folder / "_COMPLETED.json")
            .read_text(encoding="utf-8")
        )

        size = int(config["image_size"])

        if af.sha256_file(af.ANATOMY_WEIGHTS) != config["anatomy_sha256"]:
            raise RuntimeError("Anatomy checkpoint changed")

        if manifest["sha256"].duplicated().any():
            raise RuntimeError("Duplicate manifest hashes")

        if len(manifest) != config["evaluation_images"]:
            raise RuntimeError("Manifest size mismatch")

        pivot = previous.pivot(
            index="sha256",
            columns="method",
            values="top1",
        )

        subset = (
            manifest.head(5)
            if args.smoke else manifest
        )

        print("\n" + "=" * 90)
        print(version.upper(), model)
        print("Images:", len(subset))
        print("=" * 90)

        for i, row in enumerate(
            subset.itertuples(index=False), 1
        ):

            with Image.open(row.image_path) as source:
                image = source.convert("RGB")

            boxes = old.load_boxes(row.label_path)

            bbox = old.bbox_mask(
                image, boxes, size
            )

            content = image_content_mask(
                image, size
            )

            anatomy = af.predict_anatomy(
                anatomy_model,
                image,
                size,
            )

            empty = not anatomy.any()

            saved_mask = previous_masks.loc[row.sha256]

            coverage = (
                float((bbox & anatomy).sum())
                / max(int(bbox.sum()), 1)
            )

            if empty != bool(saved_mask["anatomy_empty"]):
                raise RuntimeError("Mask availability changed")

            if not np.isclose(
                anatomy.mean(),
                saved_mask["anatomy_area"],
                atol=1e-8,
                rtol=0,
            ):
                raise RuntimeError("Anatomy mask area changed")

            if not np.isclose(
                coverage,
                saved_mask["bbox_coverage"],
                atol=1e-8,
                rtol=0,
            ):
                raise RuntimeError("Anatomy BBox coverage changed")

            # Anatomy-only methods return zero
            # when no anatomy mask is available.

            values = {
                "Random_Full_Canvas": float(bbox.mean()),

                "Random_Image": random_hit_probability(
                    content, bbox
                ),

                "Random_Anatomy": random_hit_probability(
                    anatomy, bbox
                ),

                "Anatomy_Centroid": centroid_hit(
                    anatomy, bbox
                ),

                "Anatomy_Distance_Center": distance_center_hit(
                    anatomy, bbox
                ),

                "Standard_GradCAM": float(
                    pivot.loc[
                        row.sha256,
                        "GradCAM_Fusion_3_4"
                    ]
                ),

                "Hard_Anatomy_GradCAM": float(
                    pivot.loc[
                        row.sha256,
                        "GradCAM_Fusion_3_4_HardAnatomy"
                    ]
                ),

                "Soft_Anatomy_GradCAM": float(
                    pivot.loc[
                        row.sha256,
                        "GradCAM_Fusion_3_4_Soft_0.1"
                    ]
                ),
            }

            for method, value in values.items():

                rows.append({
                    "version": version,
                    "model": model,
                    "sha256": row.sha256,
                    "method": method,
                    "hit_or_probability": value,
                    "anatomy_empty": int(empty),
                    "bbox_group": af.bbox_group(
                        float(bbox.mean())
                    ),
                    "anatomy_area": float(anatomy.mean()),
                    "bbox_area": float(bbox.mean()),
                    "bbox_coverage": coverage,
                })

            if i % 25 == 0 or i == len(subset):

                print(
                    f"{version}: {i}/{len(subset)}",
                    flush=True,
                )

    df = pd.DataFrame(rows)

    def summarize(data, groups):

        summary = (
            data.groupby(groups)
            .agg(
                images=("sha256", "nunique"),
                pointing_accuracy=(
                    "hit_or_probability", "mean"
                ),
            )
            .reset_index()
        )

        summary["pointing_accuracy_pct"] = (
            summary["pointing_accuracy"] * 100
        )

        return summary

    overall = summarize(
        df,
        ["version", "method"],
    )

    available = summarize(
        df[df["anatomy_empty"] == 0],
        ["version", "method"],
    )

    by_size = summarize(
        df,
        ["version", "bbox_group", "method"],
    )

    print("\n" + "=" * 90)
    print("ALL IMAGES")
    print("=" * 90)

    print(
        overall.round(4).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("ONLY IMAGES WITH ANATOMY MASK")
    print("=" * 90)

    print(
        available.round(4).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("RESULTS BY BBOX SIZE")
    print("=" * 90)

    print(
        by_size.round(4).to_string(index=False)
    )

    if args.smoke:

        print("\nSMOKE SUCCESS")
        print("No files created.")
        return

    OUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    df.to_csv(
        OUT / "ablation_per_image.csv",
        index=False,
        encoding="utf-8-sig",
    )

    overall.to_csv(
        OUT / "ablation_overall.csv",
        index=False,
        encoding="utf-8-sig",
    )

    available.to_csv(
        OUT / "ablation_anatomy_available.csv",
        index=False,
        encoding="utf-8-sig",
    )

    by_size.to_csv(
        OUT / "ablation_by_bbox_size.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nRESULTS:", OUT)
    print("ABLATION COMPLETED")
    print("TEST515 NOT USED")


if __name__ == "__main__":
    main()
