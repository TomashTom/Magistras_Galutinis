from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import train_anatomy_yolov8s_seg_v5_comparison as base
import analyze_v5_anatomy_quality as quality


ROOT = Path(__file__).resolve().parent

ORIGINAL = ROOT / "data/anatomy_segmentation_v5_final"

REFINED = ROOT / "data/anatomy_segmentation_v5_refined"

REFINED_V2 = ROOT / "data/anatomy_segmentation_v5_refined_v2"

REVIEW1 = ROOT / "results/anatomy_v5_annotation_review"

REVIEW2 = ROOT / "results/anatomy_v5_annotation_review_v2"

RESULTS_ROOT = ROOT / "results/anatomy_segmentation"

COMPARISON = RESULTS_ROOT / "v5_three_variants_comparison"

RUN_NAME = "anatomy_yolov8s_seg_v5_refined_v2"

BASE_MODEL = ROOT.parent / "yolov8s-seg.pt"

EXPECTED_BASE_HASH = (
    "0bac0770b55e5eb5b76a61bc535673288"
    "dcec36c2bc0cd25ee0d584c632f3413"
)

EXPECTED_TRAIN = 484
EXPECTED_VAL = 66

EXPECTED_FIRST_CHANGES = 58
EXPECTED_SECOND_CHANGES = 40
EXPECTED_TOTAL_CHANGES = 98

EXPECTED_REVIEWED = 157

VARIANTS = {
    "original": {
        "dataset": ORIGINAL,
        "run_name": "anatomy_yolov8s_seg_v5_original",
    },
    "refined": {
        "dataset": REFINED,
        "run_name": "anatomy_yolov8s_seg_v5_refined",
    },
    "refined_v2": {
        "dataset": REFINED_V2,
        "run_name": RUN_NAME,
    },
}


def sha(path):
    return base.sha256_file(path)


def audit():

    print("=" * 100)
    print("V5 REFINED V2 PRETRAINING AUDIT")
    print("=" * 100)

    if not BASE_MODEL.is_file():
        raise FileNotFoundError(BASE_MODEL)

    checkpoint_hash = sha(BASE_MODEL)

    if checkpoint_hash != EXPECTED_BASE_HASH:
        raise RuntimeError("Initial checkpoint changed")

    print("Initial checkpoint SHA256: PASSED")

    for dataset in [ORIGINAL, REFINED, REFINED_V2]:

        if not (dataset / "data.yaml").is_file():
            raise FileNotFoundError(dataset)

    for folder, extensions, expected in [
        ("images/train", base.EXTENSIONS, EXPECTED_TRAIN),
        ("images/val", base.EXTENSIONS, EXPECTED_VAL),
        ("labels/val", {".txt"}, EXPECTED_VAL),
    ]:

        a = base.inventory(
            ORIGINAL / folder,
            extensions
        )

        b = base.inventory(
            REFINED / folder,
            extensions
        )

        c = base.inventory(
            REFINED_V2 / folder,
            extensions
        )

        if not (
            a == b == c
            and len(a) == expected
        ):

            raise RuntimeError(
                f"Integrity mismatch: {folder}"
            )

        print(
            folder,
            "| Files:", len(a),
            "| Identical: YES"
        )

    labels = [
        base.inventory(
            dataset / "labels/train",
            {".txt"}
        )
        for dataset in [ORIGINAL, REFINED, REFINED_V2]
    ]

    a, b, c = labels

    if not (
        set(a) == set(b) == set(c)
        and len(a) == EXPECTED_TRAIN
    ):

        raise RuntimeError(
            "TRAIN labels differ in count or filenames"
        )

    first = {
        name for name in a
        if a[name] != b[name]
    }

    second = {
        name for name in b
        if b[name] != c[name]
    }

    total = {
        name for name in a
        if a[name] != c[name]
    }

    if len(first) != EXPECTED_FIRST_CHANGES:
        raise RuntimeError("Unexpected first-stage changes")

    if len(second) != EXPECTED_SECOND_CHANGES:
        raise RuntimeError("Unexpected second-stage changes")

    if len(total) != EXPECTED_TOTAL_CHANGES:
        raise RuntimeError("Unexpected total changes")

    if first & second:
        raise RuntimeError("First-stage labels changed again")

    print("First refinement:", len(first))
    print("Second refinement:", len(second))
    print("Total changed:", len(total))

    queue = pd.read_csv(
        REVIEW2 / "editor_review_queue.csv"
    )

    allowed = {
        Path(path).name
        for path in queue.annotation_path
    }

    if second - allowed:
        raise RuntimeError("Changes outside review queue")

    progress1 = json.loads(
        (REVIEW1 / "editor_progress.json")
        .read_text(encoding="utf-8")
    )

    progress2 = json.loads(
        (REVIEW2 / "editor_progress.json")
        .read_text(encoding="utf-8")
    )

    if set(progress2) != set(queue.sha256):
        raise RuntimeError("Review queue incomplete")

    if set(progress1) & set(progress2):
        raise RuntimeError("Repeated review cases")

    reviewed = len(
        set(progress1) | set(progress2)
    )

    if reviewed != EXPECTED_REVIEWED:
        raise RuntimeError("Unexpected reviewed count")

    for progress in [progress1, progress2]:

        if any(
            row["status"] == "WARNING"
            for row in progress.values()
        ):

            raise RuntimeError(
                "Unresolved annotation warnings"
            )

    print("Unique reviewed:", reviewed)

    invalid = []

    for label in sorted(
        (REFINED_V2 / "labels/train").glob("*.txt")
    ):

        polygons = quality.read_polygons(label)

        if not polygons:
            invalid.append(label.name)
            continue

        for cls, points in polygons:

            points = np.asarray(points, dtype=float)

            if (
                cls not in [0, 1, 2]
                or len(points) < 3
                or not np.isfinite(points).all()
                or (points < 0).any()
                or (points > 1).any()
                or quality.self_intersection(points)
                or abs(
                    cv2.contourArea(
                        points.astype(np.float32)
                    )
                ) < 1e-6
            ):

                invalid.append(label.name)
                break

    if invalid:

        raise RuntimeError(
            f"Invalid annotations: {invalid}"
        )

    print("Invalid annotations: 0")

    # Verify both previous experiments.

    for variant in ["original", "refined"]:

        name = VARIANTS[variant]["run_name"]

        folder = RESULTS_ROOT / name

        config = json.loads(
            (folder / "training_config.json")
            .read_text(encoding="utf-8")
        )

        if config["base_model_sha256"] != checkpoint_hash:

            raise RuntimeError(
                f"Different initial weights: {variant}"
            )

        expected_args = dict(base.v4.TRAIN_ARGS)

        actual_args = dict(
            config["train_args"]
        )

        ignored = {"data", "name", "project"}

        expected_args = {
            k: v
            for k, v in expected_args.items()
            if k not in ignored
        }

        actual_args = {
            k: v
            for k, v in actual_args.items()
            if k not in ignored
        }

        if expected_args != actual_args:

            raise RuntimeError(
                f"Training parameters differ: {variant}"
            )

        completed = json.loads(
            (folder / "_COMPLETED.json")
            .read_text(encoding="utf-8")
        )

        if sha(Path(completed["best_model"])) != completed[
            "best_model_sha256"
        ]:

            raise RuntimeError(
                f"Previous checkpoint changed: {variant}"
            )

        print(
            variant,
            "| Previous experiment verified"
        )

    print("PRETRAINING AUDIT: PASSED")

    return {
        "train_images": EXPECTED_TRAIN,
        "valid_images": EXPECTED_VAL,
        "first_stage_changes": len(first),
        "second_stage_changes": len(second),
        "total_changed_train_labels": len(total),
        "total_reviewed": reviewed,
        "first_stage_files": sorted(first),
        "second_stage_files": sorted(second),
        "changed_label_files": sorted(total),
        "invalid_images": 0,
        "base_model": str(BASE_MODEL),
        "base_model_sha256": checkpoint_hash,
        "validation_identical": True,
        "training_images_identical": True,
        "test_accessed": False,
    }


def update_metadata(report):

    manifest_path = (
        REFINED_V2 / "source_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    first = set(report["first_stage_files"])
    second = set(report["second_stage_files"])

    stage = []
    hashes = []
    polygon_counts = []

    for row in manifest.itertuples(index=False):

        label = Path(row.annotation_path).resolve()

        if not label.is_relative_to(
            REFINED_V2.resolve()
        ):

            raise RuntimeError(
                f"Manifest path outside V2: {label}"
            )

        if row.split == "train":

            if label.name in second:
                value = 2

            elif label.name in first:
                value = 1

            else:
                value = 0

        else:

            value = 0

        stage.append(value)

        hashes.append(sha(label))

        polygon_counts.append(
            len(quality.read_polygons(label))
        )

    manifest["refinement_stage"] = stage

    manifest["manual_refinement"] = (
        manifest.refinement_stage > 0
    ).astype(int)

    manifest["annotation_sha256"] = hashes

    manifest["polygon_count"] = polygon_counts

    manifest["annotation_version"] = (
        manifest.refinement_stage.map({
            0: "ORIGINAL",
            1: "MANUALLY_REFINED_STAGE_1",
            2: "MANUALLY_REFINED_STAGE_2",
        })
    )

    if int(
        manifest.manual_refinement.sum()
    ) != EXPECTED_TOTAL_CHANGES:

        raise RuntimeError(
            "Metadata refinement count mismatch"
        )

    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8-sig"
    )

    base.write_json(
        REFINED_V2 / "refinement_summary.json",
        report
    )

    print("Refined V2 metadata updated.")


def compare_all():

    import matplotlib.pyplot as plt

    rows = []
    histories = {}

    for variant, experiment in VARIANTS.items():

        folder = (
            RESULTS_ROOT
            / experiment["run_name"]
        )

        completed = json.loads(
            (folder / "_COMPLETED.json")
            .read_text(encoding="utf-8")
        )

        rows.append({
            "variant": variant,
            "epochs_completed": completed["epochs_completed"],
            **completed["validation"],
        })

        history = pd.read_csv(
            folder / "training_history.csv"
        )

        history.columns = history.columns.str.strip()

        histories[variant] = history

    df = pd.DataFrame(rows)

    COMPARISON.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        COMPARISON / "v5_three_variants_validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    metrics = [
        "mask_precision",
        "mask_recall",
        "mask_map50",
        "mask_map50_95",
    ]

    display = df.copy()

    display[metrics] *= 100

    print("\n" + "=" * 100)
    print("ALL THREE V5 VARIANTS - VALID")
    print("=" * 100)

    print(
        display[
            ["variant", "epochs_completed"]
            + metrics
        ]
        .round(4)
        .to_string(index=False)
    )

    indexed = df.set_index("variant")

    changes = []

    for metric in metrics:

        original = indexed.loc["original", metric]
        refined = indexed.loc["refined", metric]
        refined_v2 = indexed.loc["refined_v2", metric]

        changes.append({
            "metric": metric,
            "original_pct": original * 100,
            "refined_pct": refined * 100,
            "refined_v2_pct": refined_v2 * 100,
            "stage1_change_pp": (refined-original)*100,
            "stage2_change_pp": (refined_v2-refined)*100,
            "total_change_pp": (refined_v2-original)*100,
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

    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(11, 5.5))

    labels = {
        "original": "V5 Original",
        "refined": "V5 Refined",
        "refined_v2": "V5 Refined V2",
    }

    for offset, variant in zip(
        [-0.25, 0, 0.25],
        VARIANTS
    ):

        values = (
            indexed.loc[variant, metrics]
            .astype(float)
            .to_numpy() * 100
        )

        bars = ax.bar(
            x + offset,
            values,
            width=0.24,
            label=labels[variant]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(
        x,
        ["Precision", "Recall", "mAP50", "mAP50-95"]
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Mask metric (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        COMPARISON / "v5_three_variants_metrics.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)

    for column, filename, ylabel in [
        (
            "metrics/mAP50-95(M)",
            "mask_map50_95_history.png",
            "Mask mAP50-95"
        ),
        (
            "metrics/mAP50(M)",
            "mask_map50_history.png",
            "Mask mAP50"
        ),
        (
            "train/seg_loss",
            "segmentation_loss_history.png",
            "Training segmentation loss"
        ),
    ]:

        fig, ax = plt.subplots(figsize=(10, 5))

        for variant, history in histories.items():

            if column not in history.columns:
                continue

            ax.plot(
                history["epoch"],
                history[column],
                label=labels[variant]
            )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend()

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
        "--check-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    report = audit()

    print("\nTRAINING PARAMETERS")

    for key, value in base.v4.TRAIN_ARGS.items():

        if key not in ["data", "name", "project"]:

            print(f"{key}: {value}")

    if args.check_only:

        print("\nCHECK-ONLY: PASSED")
        print("No files modified.")
        print("No training started.")
        return

    update_metadata(report)

    base.write_json(
        COMPARISON / "dataset_audit.json",
        report
    )

    # Reuse the previously successful V5 training logic.

    base.EXPERIMENTS = dict(VARIANTS)

    base.train_variant(
        "refined_v2",
        report
    )

    compare_all()

    print("\n" + "=" * 100)
    print("V5 REFINED V2 EXPERIMENT COMPLETED")
    print("TEST50, TEST212 AND TEST515 NOT USED")
    print("=" * 100)


if __name__ == "__main__":
    main()

