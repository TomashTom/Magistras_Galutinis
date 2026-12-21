from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

import run_v4_v5_gradcam_anatomy_fusion as af
import run_v4_v5_gradcam_improved as improved
import run_v4_v5_gradcam_layer_selection as old

from src.data.densenet_dataset import (
    ResizeWithPadding,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

EXP = Path(__file__).resolve().parent

PREVIOUS = (
    EXP / "results/gradcam_v4_v5_anatomy_fusion_v1"
)

OUT = EXP / "results/gradcam_distance_mix_v1"

LAYER_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
DISTANCE_WEIGHTS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def normalize(array):

    array = np.asarray(array, dtype=np.float32)

    maximum = float(array.max())

    if maximum <= 1e-12:
        return np.zeros_like(array)

    return array / maximum


def distance_map(anatomy):

    if not anatomy.any():
        return np.zeros(anatomy.shape, dtype=np.float32)

    distance = cv2.distanceTransform(
        anatomy.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )

    return normalize(distance)


def make_variants(maps, anatomy):

    variants = {}

    d3 = maps["GradCAM_denseblock3"]
    d4 = maps["GradCAM_denseblock4"]

    distance = distance_map(anatomy)

    standard = maps["GradCAM_Fusion_3_4"]

    soft, _ = af.apply_anatomy(
        standard, anatomy, 0.1
    )

    variants["Baseline_Standard"] = standard
    variants["Baseline_Soft_Anatomy"] = soft
    variants["Baseline_Distance_Only"] = distance

    for layer_weight in LAYER_WEIGHTS:

        cam = normalize(
            layer_weight * d3
            + (1.0 - layer_weight) * d4
        )

        soft_cam, _ = af.apply_anatomy(
            cam, anatomy, 0.1
        )

        soft_cam = normalize(soft_cam)

        variants[
            f"LayerMix_DB3_{layer_weight:.2f}"
        ] = cam

        variants[
            f"SoftLayerMix_DB3_{layer_weight:.2f}"
        ] = soft_cam

        for distance_weight in DISTANCE_WEIGHTS:

            name = (
                f"Add_DB3_{layer_weight:.2f}"
                f"_Distance_{distance_weight:.2f}"
            )

            if not anatomy.any():

                # Without anatomy, return the original CAM.
                variants[name] = cam
                continue

            mixed = normalize(
                (1.0 - distance_weight) * soft_cam
                + distance_weight * distance
            )

            variants[name] = mixed

        for distance_weight in [0.25, 0.5, 0.75, 1.0]:

            name = (
                f"Multiply_DB3_{layer_weight:.2f}"
                f"_Distance_{distance_weight:.2f}"
            )

            if not anatomy.any():

                variants[name] = cam
                continue

            factor = (
                (1.0 - distance_weight)
                + distance_weight * distance
            )

            mixed = normalize(soft_cam * factor)

            if mixed.sum() <= 1e-12:
                mixed = soft_cam

            variants[name] = mixed

    return variants


def run_experiment(version, name, anatomy_model, smoke):

    previous_folder = PREVIOUS / version / name

    manifest = pd.read_csv(
        previous_folder / "evaluation_manifest.csv"
    )

    previous = pd.read_csv(
        previous_folder / "anatomy_cam_per_image.csv"
    )

    config = json.loads(
        (previous_folder / "_COMPLETED.json")
        .read_text(encoding="utf-8")
    )

    size = int(config["image_size"])

    model_path = old.checkpoint_path(version, name)

    if af.sha256_file(model_path) != config["model_sha256"]:
        raise RuntimeError("Classification checkpoint changed")

    if af.sha256_file(af.ANATOMY_WEIGHTS) != config["anatomy_sha256"]:
        raise RuntimeError("Anatomy checkpoint changed")

    if len(manifest) != config["evaluation_images"]:
        raise RuntimeError("Evaluation manifest size changed")

    if manifest["sha256"].duplicated().any():
        raise RuntimeError("Duplicate images in manifest")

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

    subset = manifest.head(5) if smoke else manifest

    rows = []

    print("\n" + "=" * 95)
    print(version.upper(), name)
    print("Images:", len(subset))
    print("=" * 95)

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

            anatomy = af.predict_anatomy(
                anatomy_model,
                image,
                size,
            )

            tensor = preprocess(image).unsqueeze(0).to(
                device
            )

            maps, probability = analyzer.calculate(
                tensor, size
            )

            variants = make_variants(
                maps, anatomy
            )

            for method, heatmap in variants.items():

                metrics = old.metrics(heatmap, bbox)

                peaks = af.find_peaks(
                    heatmap,
                    count=5,
                    radius=max(
                        1,
                        round(af.PEAK_RADIUS * size / 320)
                    ),
                )

                distance = (
                    improved.distance_to_bbox(heatmap, bbox)
                    if peaks else np.nan
                )

                rows.append({
                    "version": version,
                    "model": name,
                    "sha256": row.sha256,
                    "method": method,
                    "top1": af.top_k_hit(peaks, bbox, 1),
                    "top3": af.top_k_hit(peaks, bbox, 3),
                    "top5": af.top_k_hit(peaks, bbox, 5),
                    "energy_inside": metrics["energy_inside"],
                    "enrichment": metrics["enrichment"],
                    "distance_px": distance,
                    "empty_cam": metrics["empty_cam"],
                    "anatomy_empty": int(not anatomy.any()),
                    "bbox_group": af.bbox_group(float(bbox.mean())),
                    "fracture_probability": probability,
                })

            del tensor, maps, variants

            if i % 25 == 0 or i == len(subset):

                print(
                    f"{version}: {i}/{len(subset)}",
                    flush=True
                )

    finally:

        analyzer.close()
        del analyzer, model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)

    checks = {
        "Baseline_Standard": "GradCAM_Fusion_3_4",
        "Baseline_Soft_Anatomy": "GradCAM_Fusion_3_4_Soft_0.1",
    }

    for new_method, old_method in checks.items():

        a = df[df["method"] == new_method][
            ["sha256", "top1"]
        ]

        b = previous[previous["method"] == old_method][
            ["sha256", "top1"]
        ]

        merged = a.merge(
            b,
            on="sha256",
            suffixes=("_new", "_old"),
            validate="one_to_one",
        )

        if len(merged) != len(a):
            raise RuntimeError("Baseline manifest mismatch")

        mismatches = (
            merged["top1_new"] != merged["top1_old"]
        ).sum()

        print(
            new_method,
            "| Cases:", len(merged),
            "| Mismatches:", mismatches
        )

        if mismatches:
            raise RuntimeError("Baseline reproduction failed")

    ablation = pd.read_csv(
        EXP / "results/gradcam_anatomy_ablation_v1"
        / "ablation_per_image.csv"
    )

    expected_distance = ablation[
        (ablation["version"] == version)
        & (ablation["method"] == "Anatomy_Distance_Center")
    ][["sha256", "hit_or_probability"]]

    actual_distance = df[
        df["method"] == "Baseline_Distance_Only"
    ][["sha256", "top1"]]

    merged = actual_distance.merge(
        expected_distance,
        on="sha256",
        validate="one_to_one",
    )

    if len(merged) != len(actual_distance):
        raise RuntimeError("Distance baseline manifest mismatch")

    mismatches = (
        merged["top1"] != merged["hit_or_probability"]
    ).sum()

    print(
        "Baseline_Distance_Only",
        "| Cases:", len(merged),
        "| Mismatches:", mismatches
    )

    if mismatches:
        raise RuntimeError("Distance baseline reproduction failed")

    return df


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
            mean_distance_px=("distance_px", "mean"),
            empty_cam=("empty_cam", "mean"),
        )
        .reset_index()
    )

    for col in ["top1", "top3", "top5"]:
        result[col] *= 100

    return result.sort_values(
        ["version", "top1"],
        ascending=[True, False]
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

    if OUT.exists() and not args.smoke:
        raise RuntimeError("Output already exists")

    print("=" * 95)
    print("GRAD-CAM + ANATOMY DISTANCE MIX")
    print("=" * 95)

    anatomy_model = YOLO(
        str(af.ANATOMY_WEIGHTS)
    )

    frames = []

    for version, name in af.EXPERIMENTS:

        frames.append(
            run_experiment(
                version,
                name,
                anatomy_model,
                args.smoke,
            )
        )

    df = pd.concat(frames, ignore_index=True)

    if (
        (df["top1"] > df["top3"]).any()
        or (df["top3"] > df["top5"]).any()
    ):
        raise RuntimeError("Invalid Top-K results")

    summary = summarize(
        df,
        ["version", "model", "method"],
    )

    by_size = summarize(
        df,
        ["version", "model", "method", "bbox_group"],
    )

    available = summarize(
        df[df["anatomy_empty"] == 0],
        ["version", "model", "method"],
    )

    for version in ["v4", "v5"]:

        current = summary[
            summary["version"] == version
        ]

        print("\n" + "=" * 95)
        print(version.upper(), "TOP 15 MIX METHODS")
        print("=" * 95)

        columns = [
            "method",
            "images",
            "top1",
            "top3",
            "top5",
            "energy_inside",
            "mean_distance_px",
        ]

        print(
            current.head(15)[columns]
            .round(3)
            .to_string(index=False)
        )

        print("\nBASELINES")

        print(
            current[
                current["method"].str.startswith("Baseline")
            ][columns]
            .round(3)
            .to_string(index=False)
        )

    print("\nUnique methods:", df["method"].nunique())
    print("Total result rows:", len(df))

    if args.smoke:

        print("\nSMOKE SUCCESS")
        print("No files created.")
        return

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    df.to_csv(
        OUT / "distance_mix_per_image.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT / "distance_mix_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    by_size.to_csv(
        OUT / "distance_mix_by_bbox_size.csv",
        index=False,
        encoding="utf-8-sig",
    )

    available.to_csv(
        OUT / "distance_mix_anatomy_available.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "layer_weights": LAYER_WEIGHTS,
        "distance_weights": DISTANCE_WEIGHTS,
        "multiplicative_distance_weights": [0.25, 0.5, 0.75, 1.0],
        "soft_anatomy_weight": 0.1,
        "unique_methods": int(df["method"].nunique()),
        "result_rows": len(df),
        "test_used": False,
    }

    (OUT / "experiment_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nRESULTS:", OUT)
    print("DISTANCE MIX COMPLETED")
    print("TEST515 NOT USED")


if __name__ == "__main__":
    main()
