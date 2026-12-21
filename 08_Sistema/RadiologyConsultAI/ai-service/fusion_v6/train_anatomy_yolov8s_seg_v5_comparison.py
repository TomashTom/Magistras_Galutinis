from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import ultralytics

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ultralytics import YOLO

import train_anatomy_yolov8s_seg_v4 as v4
import analyze_v5_anatomy_quality as quality


ROOT = Path(__file__).resolve().parent

ORIGINAL = ROOT / "data/anatomy_segmentation_v5_final"
REFINED = ROOT / "data/anatomy_segmentation_v5_refined"

REVIEW = ROOT / "results/anatomy_v5_annotation_review"

MODEL_ROOT = ROOT / "models/anatomy_yolo"

RESULTS_ROOT = ROOT / "results/anatomy_segmentation"

COMPARISON = RESULTS_ROOT / "v5_original_vs_refined"

BASE_MODEL = ROOT.parent / "yolov8s-seg.pt"

EXPERIMENTS = {
    "original": {
        "dataset": ORIGINAL,
        "run_name": "anatomy_yolov8s_seg_v5_original",
    },
    "refined": {
        "dataset": REFINED,
        "run_name": "anatomy_yolov8s_seg_v5_refined",
    },
}

SEED = 42

EXPECTED_TRAIN = 484
EXPECTED_VAL = 66
EXPECTED_CORRECTED = 58

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def inventory(folder, extensions):

    return {
        p.name: sha256_file(p)
        for p in sorted(folder.iterdir())
        if p.is_file()
        and p.suffix.lower() in extensions
    }


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def audit_datasets():

    print("=" * 100)
    print("V5 CONTROLLED EXPERIMENT - DATASET AUDIT")
    print("=" * 100)

    if not BASE_MODEL.is_file():
        raise FileNotFoundError(BASE_MODEL)

    for dataset in [ORIGINAL, REFINED]:

        if not (dataset / "data.yaml").is_file():
            raise FileNotFoundError(dataset)

    checked = {}

    for folder, extensions, expected in [
        ("images/train", EXTENSIONS, EXPECTED_TRAIN),
        ("images/val", EXTENSIONS, EXPECTED_VAL),
        ("labels/val", {".txt"}, EXPECTED_VAL),
    ]:

        a = inventory(
            ORIGINAL / folder,
            extensions
        )

        b = inventory(
            REFINED / folder,
            extensions
        )

        if len(a) != expected or len(b) != expected:

            raise RuntimeError(
                f"Unexpected count: {folder}"
            )

        if a != b:

            raise RuntimeError(
                f"Dataset integrity mismatch: {folder}"
            )

        checked[folder] = len(a)

        print(
            folder,
            "| Files:", len(a),
            "| Identical: YES"
        )

    original_labels = inventory(
        ORIGINAL / "labels/train",
        {".txt"}
    )

    refined_labels = inventory(
        REFINED / "labels/train",
        {".txt"}
    )

    if len(original_labels) != EXPECTED_TRAIN:
        raise RuntimeError("Unexpected original TRAIN size")

    if set(original_labels) != set(refined_labels):
        raise RuntimeError("TRAIN label names differ")

    changed = [
        name for name in original_labels
        if original_labels[name] != refined_labels[name]
    ]

    if len(changed) != EXPECTED_CORRECTED:

        raise RuntimeError(
            f"Unexpected changed labels: {len(changed)}"
        )

    invalid_counts = {}

    for variant, dataset in [
        ("original", ORIGINAL),
        ("refined", REFINED)
    ]:

        invalid = []

        for path in sorted(
            (dataset / "labels/train").glob("*.txt")
        ):

            polygons = quality.read_polygons(path)

            if not polygons:
                raise RuntimeError(f"Empty label: {path}")

            problems = []

            for cls, points in polygons:

                if quality.self_intersection(points):
                    problems.append("self-intersection")

                area = abs(
                    cv2.contourArea(
                        points.astype(np.float32)
                    )
                )

                if area < 1e-6:
                    problems.append("small area")

            if problems:
                invalid.append(path.name)

        invalid_counts[variant] = len(invalid)

        print(
            variant,
            "| Invalid annotation images:",
            len(invalid)
        )

    if invalid_counts["refined"] != 0:

        raise RuntimeError(
            "Refined dataset contains invalid polygons"
        )

    progress = json.loads(
        (REVIEW / "editor_progress.json")
        .read_text(encoding="utf-8")
    )

    warnings = [
        key for key, value in progress.items()
        if value.get("status") == "WARNING"
    ]

    if warnings:

        raise RuntimeError(
            "Unresolved annotation warnings"
        )

    print("Changed TRAIN annotations:", len(changed))
    print("Initial checkpoint SHA256:", sha256_file(BASE_MODEL))
    print("DATASET AUDIT: PASSED")

    return {
        "train_images": EXPECTED_TRAIN,
        "valid_images": EXPECTED_VAL,
        "changed_train_labels": len(changed),
        "changed_label_files": changed,
        "original_invalid_images": invalid_counts["original"],
        "refined_invalid_images": invalid_counts["refined"],
        "base_model": str(BASE_MODEL),
        "base_model_sha256": sha256_file(BASE_MODEL),
        "validation_identical": True,
        "training_images_identical": True,
        "test_accessed": False,
    }


def update_refined_metadata(audit):

    manifest = pd.read_csv(
        REFINED / "source_manifest.csv"
    )

    corrected = set(
        audit["changed_label_files"]
    )

    manifest["manual_refinement"] = (
        manifest["annotation_path"]
        .map(
            lambda value:
                int(Path(value).name in corrected)
        )
    )

    manifest["annotation_sha256"] = (
        manifest["annotation_path"]
        .map(
            lambda value:
                sha256_file(Path(value))
        )
    )

    manifest["annotation_version"] = (
        manifest["manual_refinement"]
        .map({
            0: "ORIGINAL",
            1: "MANUALLY_REFINED"
        })
    )

    if int(
        manifest["manual_refinement"].sum()
    ) != EXPECTED_CORRECTED:

        raise RuntimeError(
            "Manifest correction count mismatch"
        )

    manifest.to_csv(
        REFINED / "source_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    write_json(
        REFINED / "refinement_summary.json",
        audit
    )

    print("Refined dataset metadata updated.")


def train_variant(variant, audit):

    experiment = EXPERIMENTS[variant]

    dataset = experiment["dataset"]
    run_name = experiment["run_name"]

    data_yaml = dataset / "data.yaml"

    run_dir = MODEL_ROOT / run_name
    results_dir = RESULTS_ROOT / run_name

    completed = results_dir / "_COMPLETED.json"

    if completed.exists():

        if not (run_dir / "weights/best.pt").is_file():
            raise RuntimeError("Completed checkpoint missing")

        print(
            f"\n{variant.upper()} already completed."
        )

        return

    if run_dir.exists() or results_dir.exists():

        raise RuntimeError(
            "Existing incomplete run detected:\n"
            f"{run_dir}\n{results_dir}\n"
            "Previous experiment will not be overwritten."
        )

    results_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # Copy the actual V4 training arguments.
    # Only dataset and experiment output paths change.

    args = dict(v4.TRAIN_ARGS)

    args.update({
        "data": str(data_yaml),
        "project": str(MODEL_ROOT),
        "name": run_name,
        "exist_ok": False,
    })

    config = {
        "variant": variant,
        "base_model": str(BASE_MODEL),
        "base_model_sha256": audit["base_model_sha256"],
        "train_args": args,
        "pytorch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "comparison_note": (
            "Identical V4 training methodology. "
            "Original and refined V5 differ only "
            "in TRAIN annotations."
        ),
        "test_accessed": False,
    }

    write_json(
        results_dir / "training_config.json",
        config
    )

    print("\n" + "=" * 100)
    print("TRAINING:", variant.upper())
    print("=" * 100)

    print("Dataset:", data_yaml)
    print("Base model:", BASE_MODEL)
    print("Epochs:", args["epochs"])
    print("Seed:", args["seed"])
    print("Batch:", args["batch"])
    print("GPU:", torch.cuda.get_device_name(0))

    if sha256_file(BASE_MODEL) != audit[
        "base_model_sha256"
    ]:

        raise RuntimeError(
            "Initial checkpoint changed"
        )

    model = YOLO(str(BASE_MODEL))

    model.train(**args)

    best_path = run_dir / "weights/best.pt"
    last_path = run_dir / "weights/last.pt"

    if not best_path.is_file():
        raise FileNotFoundError(best_path)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\nFINAL VALIDATION:", variant.upper())

    model = YOLO(str(best_path))

    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args["imgsz"],
        batch=args["batch"],
        device=args["device"],
        workers=args["workers"],
        plots=True,
        project=str(results_dir),
        name="final_valid",
        exist_ok=False,
        verbose=True,
    )

    summary = v4.summarize_validation(metrics)

    write_json(
        results_dir / "final_valid_summary.json",
        summary
    )

    source_csv = run_dir / "results.csv"

    if not source_csv.is_file():
        raise FileNotFoundError(source_csv)

    shutil.copy2(
        source_csv,
        results_dir / "training_history.csv"
    )

    history = pd.read_csv(source_csv)

    history.columns = history.columns.str.strip()

    if "metrics/mAP50-95(M)" in history.columns:

        col = "metrics/mAP50-95(M)"

        idx = history[col].astype(float).idxmax()

        peak = {
            "epoch_of_max_mask_map50_95": int(
                history.loc[idx, "epoch"]
            ),
            "max_history_mask_map50_95": float(
                history.loc[idx, col]
            ),
        }

        write_json(
            results_dir / "training_peak.json",
            peak
        )

    write_json(
        completed,
        {
            "variant": variant,
            "best_model": str(best_path),
            "best_model_sha256": sha256_file(best_path),
            "last_model": str(last_path),
            "epochs_completed": len(history),
            "validation": summary,
            "test_accessed": False,
        }
    )

    print("\nVALID SUMMARY:", variant.upper())

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("BEST MODEL:", best_path)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def compare_models():

    rows = []
    histories = {}

    for variant, experiment in EXPERIMENTS.items():

        folder = (
            RESULTS_ROOT
            / experiment["run_name"]
        )

        if not (folder / "_COMPLETED.json").exists():

            print(
                "Comparison postponed until both "
                "variants are completed."
            )

            return

        data = json.loads(
            (folder / "_COMPLETED.json")
            .read_text(encoding="utf-8")
        )

        rows.append({
            "variant": variant,
            "epochs_completed": data["epochs_completed"],
            **data["validation"],
        })

        history = pd.read_csv(
            folder / "training_history.csv"
        )

        history.columns = (
            history.columns.str.strip()
        )

        histories[variant] = history

    COMPARISON.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame(rows)

    df.to_csv(
        COMPARISON / "v5_validation_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    metric_columns = [
        "mask_precision",
        "mask_recall",
        "mask_map50",
        "mask_map50_95",
    ]

    print("\n" + "=" * 100)
    print("V5 ORIGINAL VS REFINED - VALID RESULTS")
    print("=" * 100)

    display = df.copy()

    display[metric_columns] *= 100

    print(
        display[
            ["variant", "epochs_completed"]
            + metric_columns
        ]
        .round(3)
        .to_string(index=False)
    )

    indexed = df.set_index("variant")

    changes = []

    for metric in metric_columns:

        a = indexed.loc["original", metric]
        b = indexed.loc["refined", metric]

        changes.append({
            "metric": metric,
            "original_pct": a * 100,
            "refined_pct": b * 100,
            "change_pp": (b - a) * 100,
        })

    changes = pd.DataFrame(changes)

    print("\nREFINEMENT EFFECT")

    print(
        changes.round(4).to_string(index=False)
    )

    changes.to_csv(
        COMPARISON / "refinement_effect.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Publication-friendly metric comparison.

    x = np.arange(len(metric_columns))

    fig, ax = plt.subplots(figsize=(10, 5))

    for offset, variant in [
        (-0.18, "original"),
        (0.18, "refined"),
    ]:

        values = (
            indexed.loc[variant, metric_columns]
            .astype(float)
            .to_numpy() * 100
        )

        bars = ax.bar(
            x + offset,
            values,
            width=0.36,
            label=variant.capitalize()
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(
        x,
        [
            "Precision",
            "Recall",
            "mAP50",
            "mAP50-95",
        ]
    )

    ax.set_ylabel("Mask metric (%)")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        COMPARISON / "v5_mask_metrics_comparison.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Separate training-history figures.

    for column, filename, ylabel in [
        (
            "metrics/mAP50-95(M)",
            "v5_mask_map50_95_history.png",
            "Mask mAP50-95"
        ),
        (
            "metrics/mAP50(M)",
            "v5_mask_map50_history.png",
            "Mask mAP50"
        ),
        (
            "train/seg_loss",
            "v5_segmentation_loss_history.png",
            "Training segmentation loss"
        ),
    ]:

        fig, ax = plt.subplots(figsize=(10, 5))

        plotted = False

        for variant, history in histories.items():

            if column not in history.columns:
                continue

            ax.plot(
                history["epoch"],
                history[column],
                label=variant.capitalize()
            )

            plotted = True

        if plotted:

            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid(alpha=0.25)

            fig.tight_layout()

            fig.savefig(
                COMPARISON / filename,
                dpi=600,
                bbox_inches="tight"
            )

        plt.close(fig)

    print("\nCOMPARISON RESULTS:", COMPARISON)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        choices=["original", "refined", "both"],
        default="both"
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")

    audit = audit_datasets()

    print("\nPyTorch:", torch.__version__)
    print("Ultralytics:", ultralytics.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    print("\nINHERITED V4 TRAINING PARAMETERS")

    for key, value in v4.TRAIN_ARGS.items():

        print(f"{key}: {value}")

    if args.check_only:

        print("\nPRETRAINING CHECK: PASSED")
        print("No files modified.")
        print("No training started.")
        print("TEST50 and TEST515 not accessed.")

        return

    update_refined_metadata(audit)

    write_json(
        COMPARISON / "dataset_audit.json",
        audit
    )

    variants = (
        ["original", "refined"]
        if args.variant == "both"
        else [args.variant]
    )

    for variant in variants:

        train_variant(
            variant,
            audit
        )

    compare_models()

    print("\n" + "=" * 100)
    print("REQUESTED TRAINING COMPLETED")
    print("TEST50 AND TEST515 NOT USED")
    print("=" * 100)


if __name__ == "__main__":
    main()
