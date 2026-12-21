from pathlib import Path
import sys
import json
import argparse
import hashlib

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from torchvision import transforms
from ultralytics import YOLO

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

import run_v4_v5_gradcam_layer_selection as old
import run_v4_v5_gradcam_improved as improved

from src.data.densenet_dataset import (
    ResizeWithPadding,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

OUT = EXP / "results/gradcam_v4_v5_anatomy_fusion_v1"

ANATOMY_WEIGHTS = (
    EXP / "models/anatomy_yolo"
    / "anatomy_yolov8s_seg_v4_expanded"
    / "weights/best.pt"
)

ANATOMY_DATASET = (
    EXP / "data/anatomy_segmentation_v4_expanded"
)

EXPERIMENTS = [
    ("v4", "DenseNet_V3F"),
    ("v5", "DenseNet_V3D"),
]

BASE_METHODS = [
    "GradCAM_denseblock3",
    "GradCAM_denseblock4",
    "GradCAM_Fusion_3_4",
]

LAYER_METHODS = [
    "LayerCAM_denseblock3",
    "LayerCAM_denseblock4",
    "LayerCAM_Fusion_3_4",
]

MARGINS = [5, 10, 20]
SOFT_WEIGHTS = [0.1, 0.25, 0.5]

# Fixed radius in the 320 x 320 coordinate system.
PEAK_RADIUS = 24

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def blocked_hashes():

    hashes = set()

    for split in ["train", "val"]:

        folder = ANATOMY_DATASET / "images" / split

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                hashes.add(sha256_file(p))

    return hashes


def predict_anatomy(model, image, size):

    result = model.predict(
        source=image,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        retina_masks=True,
        device=0,
        verbose=False,
    )[0]

    width, height = image.size

    if result.masks is None:
        return np.zeros((size, size), dtype=bool)

    masks = result.masks.data.detach().cpu().numpy()

    if masks.shape[1:] != (height, width):
        raise RuntimeError(
            f"Unexpected mask shape: {masks.shape}"
        )

    union = np.any(masks > 0.5, axis=0)

    mask_image = Image.fromarray(
        union.astype(np.uint8) * 255
    )

    mask_image = ImageOps.pad(
        mask_image,
        (size, size),
        method=Image.Resampling.NEAREST,
        color=0,
        centering=(0.5, 0.5),
    )

    return np.asarray(mask_image) > 0


def dilate_mask(mask, radius):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1),
    )

    return cv2.dilate(
        mask.astype(np.uint8),
        kernel,
        iterations=1,
    ).astype(bool)


def apply_anatomy(cam, mask, outside_weight):

    if not mask.any():
        return cam.copy(), True

    weights = np.where(
        mask,
        1.0,
        outside_weight,
    ).astype(np.float32)

    result = cam * weights

    if result.sum() <= 1e-12:
        return cam.copy(), True

    return result, False


def find_peaks(cam, count=5, radius=PEAK_RADIUS):

    work = cam.copy().astype(np.float32)

    yy, xx = np.ogrid[
        :work.shape[0],
        :work.shape[1]
    ]

    peaks = []

    for _ in range(count):

        y, x = np.unravel_index(
            int(np.argmax(work)),
            work.shape,
        )

        score = float(work[y, x])

        if score <= 1e-12:
            break

        peaks.append(
            (int(y), int(x), score)
        )

        suppress = (
            (yy - y) ** 2 +
            (xx - x) ** 2
        ) <= radius ** 2

        work[suppress] = 0

    return peaks


def top_k_hit(peaks, bbox, k):

    return int(any(
        bbox[y, x]
        for y, x, _ in peaks[:k]
    ))


def bbox_group(area):

    if area < 0.01:
        return "Small_lt_1pct"

    if area < 0.05:
        return "Medium_1_to_5pct"

    return "Large_ge_5pct"


def make_methods(maps, anatomy, size):

    variants = {}

    radius_scale = size / 320.0

    expanded_masks = {
        margin: dilate_mask(
            anatomy,
            max(1, round(margin * radius_scale))
        )
        for margin in MARGINS
    }

    for base in BASE_METHODS:

        cam = maps[base]

        variants[base] = (cam, False)

        variants[f"{base}_HardAnatomy"] = (
            apply_anatomy(cam, anatomy, 0.0)
        )

        for margin in MARGINS:

            variants[
                f"{base}_Expanded_{margin}px"
            ] = apply_anatomy(
                cam,
                expanded_masks[margin],
                0.0,
            )

        for weight in SOFT_WEIGHTS:

            variants[
                f"{base}_Soft_{weight}"
            ] = apply_anatomy(
                cam,
                anatomy,
                weight,
            )

    for method in LAYER_METHODS:
        variants[method] = (maps[method], False)

    return variants


def run_experiment(
    version,
    name,
    anatomy_model,
    blocked,
    smoke,
):

    cases, manifest_sha, val_sha = (
        old.load_cases(version)
    )

    clean = cases[
        ~cases["sha256"]
        .astype(str)
        .str.lower()
        .isin(blocked)
    ].copy()

    config_path = old.config_path(version, name)
    model_path = old.checkpoint_path(version, name)

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    size = int(config["image_size"])

    folder = OUT / version / name

    if not smoke and folder.exists():
        raise RuntimeError(
            f"Existing output folder: {folder}"
        )

    print("\n" + "=" * 90)
    print(version.upper(), name)
    print("=" * 90)

    print("Original positives:", len(cases))
    print("Excluded:", len(cases) - len(clean))
    print("Evaluation images:", len(clean))
    print("Input size:", size)

    device = torch.device("cuda")

    model = old.load_network(
        model_path, device
    )

    analyzer = improved.CAMMethods(model)

    preprocess = transforms.Compose([
        ResizeWithPadding(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    subset = (
        clean.head(5)
        if smoke else clean
    )

    rows = []
    mask_rows = []

    try:

        for i, row in enumerate(
            subset.itertuples(index=False), 1
        ):

            with Image.open(row.image_path) as source:
                image = source.convert("RGB")

            boxes = old.load_boxes(row.label_path)

            bbox = old.bbox_mask(
                image, boxes, size
            )

            anatomy = predict_anatomy(
                anatomy_model,
                image,
                size,
            )

            area = float(bbox.mean())

            coverage = (
                float((bbox & anatomy).sum())
                / max(int(bbox.sum()), 1)
            )

            mask_rows.append({
                "version": version,
                "sha256": row.sha256,
                "anatomy_empty": int(not anatomy.any()),
                "anatomy_area": float(anatomy.mean()),
                "bbox_area_fraction": area,
                "bbox_coverage": coverage,
                "bbox_group": bbox_group(area),
            })

            tensor = preprocess(image).unsqueeze(0).to(
                device
            )

            maps, probability = analyzer.calculate(
                tensor, size
            )

            methods = make_methods(
                maps, anatomy, size
            )

            for method, (cam, fallback) in methods.items():

                metrics = old.metrics(cam, bbox)

                peaks = find_peaks(
                    cam,
                    count=5,
                    radius=max(
                        1,
                        round(PEAK_RADIUS * size / 320)
                    ),
                )

                distance = (
                    improved.distance_to_bbox(cam, bbox)
                    if peaks else np.nan
                )

                rows.append({
                    "version": version,
                    "model": name,
                    "sha256": row.sha256,
                    "method": method,
                    "fracture_probability": probability,
                    "pointing": metrics["pointing"],
                    "top1": top_k_hit(peaks, bbox, 1),
                    "top3": top_k_hit(peaks, bbox, 3),
                    "top5": top_k_hit(peaks, bbox, 5),
                    "num_peaks": len(peaks),
                    "energy_inside": metrics["energy_inside"],
                    "enrichment": metrics["enrichment"],
                    "distance_to_bbox_px": distance,
                    "empty_cam": metrics["empty_cam"],
                    "fallback": int(fallback),
                    "bbox_area_fraction": area,
                    "bbox_group": bbox_group(area),
                    "anatomy_bbox_coverage": coverage,
                    "anatomy_empty": int(not anatomy.any()),
                })

            del tensor, maps, methods

            if i % 25 == 0 or i == len(subset):
                print(
                    f"{version}/{name}: {i}/{len(subset)}",
                    flush=True
                )

    finally:

        analyzer.close()
        del analyzer, model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    masks = pd.DataFrame(mask_rows)

    if not np.array_equal(
        df["pointing"].to_numpy(),
        df["top1"].to_numpy()
    ):
        raise RuntimeError("Top1 / pointing mismatch")

    if (
        (df["top1"] > df["top3"]).any()
        or (df["top3"] > df["top5"]).any()
    ):
        raise RuntimeError("Invalid Top-K results")

    if not smoke:

        folder.mkdir(
            parents=True,
            exist_ok=False
        )

        df.to_csv(
            folder / "anatomy_cam_per_image.csv",
            index=False,
            encoding="utf-8-sig",
        )

        masks.to_csv(
            folder / "anatomy_mask_quality.csv",
            index=False,
            encoding="utf-8-sig",
        )

        clean.to_csv(
            folder / "evaluation_manifest.csv",
            index=False,
            encoding="utf-8-sig",
        )

        signature = {
            "version": version,
            "model": name,
            "model_sha256": sha256_file(model_path),
            "anatomy_sha256": sha256_file(
                ANATOMY_WEIGHTS
            ),
            "manifest_sha256": manifest_sha,
            "classification_val_sha256": val_sha,
            "anatomy_blocked_sha256": hashlib.sha256(
                "\n".join(sorted(blocked)).encode()
            ).hexdigest(),
            "image_size": size,
            "original_images": len(cases),
            "evaluation_images": len(clean),
            "excluded_exact_overlap": len(cases) - len(clean),
            "margins": MARGINS,
            "soft_weights": SOFT_WEIGHTS,
            "peak_radius_at_320": PEAK_RADIUS,
            "anatomy_conf": 0.25,
            "anatomy_iou": 0.7,
            "test_used": False,
        }

        (folder / "_COMPLETED.json").write_text(
            json.dumps(signature, indent=2),
            encoding="utf-8",
        )

    print(
        "Empty anatomy masks:",
        masks["anatomy_empty"].sum()
    )

    print(
        "Mean BBox coverage:",
        round(masks["bbox_coverage"].mean() * 100, 2)
    )

    return df, masks


def summarize(df, grouping):

    result = (
        df.groupby(grouping)
        .agg(
            images=("sha256", "nunique"),
            top1=("top1", "mean"),
            top3=("top3", "mean"),
            top5=("top5", "mean"),
            energy_inside=("energy_inside", "mean"),
            enrichment=("enrichment", "mean"),
            mean_distance_px=("distance_to_bbox_px", "mean"),
            valid_distance_cases=("distance_to_bbox_px", "count"),
            fallback_pct=("fallback", "mean"),
            empty_cam_pct=("empty_cam", "mean"),
            mean_peaks=("num_peaks", "mean"),
        )
        .reset_index()
    )

    for col in [
        "top1", "top3", "top5",
        "fallback_pct", "empty_cam_pct"
    ]:
        result[col] *= 100

    return result


def compare_baseline(df):

    previous_root = (
        EXP / "results/gradcam_v4_v5_improved_v2"
    )

    for version, name in EXPERIMENTS:

        previous = pd.read_csv(
            previous_root
            / version
            / name
            / "improved_cam_per_image.csv"
        )

        current = df[
            (df["version"] == version)
            & (df["model"] == name)
            & df["method"].isin(
                BASE_METHODS + LAYER_METHODS
            )
        ]

        merged = current.merge(
            previous[
                ["sha256", "method", "pointing"]
            ],
            on=["sha256", "method"],
            suffixes=("_new", "_old"),
            validate="one_to_one",
        )

        if len(merged) != len(current):
            raise RuntimeError("Baseline cases mismatch")

        mismatches = (
            merged["pointing_new"]
            != merged["pointing_old"]
        ).sum()

        print(
            f"{version.upper()} baseline check:"
            f" {len(merged)} rows,"
            f" {mismatches} mismatches"
        )

        if mismatches:
            raise RuntimeError(
                "Baseline reproduction failed"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found")

    if not args.smoke and OUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUT}"
        )

    print("=" * 95)
    print("V4 / V5 ANATOMY GRAD-CAM EXPERIMENT")
    print("=" * 95)

    print("GPU:", torch.cuda.get_device_name(0))

    blocked = blocked_hashes()

    print("Blocked anatomy hashes:", len(blocked))

    anatomy_model = YOLO(
        str(ANATOMY_WEIGHTS)
    )

    frames = []
    masks = []

    for version, name in EXPERIMENTS:

        df, mask_df = run_experiment(
            version,
            name,
            anatomy_model,
            blocked,
            args.smoke,
        )

        frames.append(df)
        masks.append(mask_df)

    df = pd.concat(
        frames,
        ignore_index=True
    )

    masks = pd.concat(
        masks,
        ignore_index=True
    )

    compare_baseline(df)

    summary = summarize(
        df,
        ["version", "model", "method"]
    )

    size_summary = summarize(
        df,
        ["version", "model", "method", "bbox_group"]
    )

    summary = summary.sort_values(
        ["version", "top1"],
        ascending=[True, False]
    )

    print("\n" + "=" * 95)
    print("METHOD COMPARISON")
    print("=" * 95)

    print(
        summary[
            [
                "version",
                "method",
                "images",
                "top1",
                "top3",
                "top5",
                "fallback_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    if args.smoke:
        print("\nSMOKE SUCCESS")
        print("No result files created.")
        return

    summary.to_csv(
        OUT / "V4_V5_anatomy_method_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    size_summary.to_csv(
        OUT / "V4_V5_comparison_by_bbox_size.csv",
        index=False,
        encoding="utf-8-sig",
    )

    masks.to_csv(
        OUT / "V4_V5_anatomy_mask_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nRESULTS:", OUT)
    print("EXPERIMENT COMPLETED")
    print("TEST515 NOT USED")


if __name__ == "__main__":
    main()
