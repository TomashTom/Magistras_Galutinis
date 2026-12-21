from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import ultralytics

import anatomy_mix_final as final
import run_anatomy_mix_inference as base
import run_anatomy_mix_adaptive_v1 as adaptive
import run_anatomy_mix_ablation as ablation
import evaluate_anatomy_mix_stability as stability


EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
INVENTORY = ROOT / "inventory"
STABILITY = ROOT / "stability_analysis"
ABLATION = ROOT / "ablation_study"
VISUAL = ROOT / "visual_audit"

OUT = final.FINAL_DIR

MODELS = final.MODEL_IDS

GROUP = "V5"

METHOD_MAPPING = {
    "MIX_E": "08_Without_Confidence",
    "MIX_A": "11_MIX_A",
    "MIX_B": "12_MIX_B",
    "MIX_C": "13_MIX_C",
    "EQUAL_WEIGHTS": "10_Equal_Weights",
}


def main():

    print("=" * 100)
    print("FINAL ANATOMY MIX COMPONENT FREEZE")
    print("=" * 100)

    if (OUT / "_FROZEN.json").exists():

        raise RuntimeError(
            "Final Anatomy MIX already frozen."
        )

    for folder in [
        INFERENCE,
        STABILITY,
        ABLATION,
        VISUAL,
    ]:

        if not (folder / "_COMPLETED.json").is_file():

            raise RuntimeError(
                f"Missing completed experiment: {folder}"
            )

    manifests = base.load_manifests()

    cases = manifests[GROUP]

    if len(cases) != 85:

        raise RuntimeError(
            "Expected frozen VALID85."
        )

    individual = pd.read_csv(
        INFERENCE / "per_image_per_zone.csv"
    )

    individual = individual[
        individual.group == GROUP
    ].copy()

    old_detail = pd.read_csv(
        ABLATION / "ablation_per_image_per_zone.csv"
    )

    old_detail = old_detail[
        old_detail.group == GROUP
    ].copy()

    old_summary = pd.read_csv(
        ABLATION / "ablation_summary.csv"
    )

    folds = pd.read_csv(
        STABILITY / "fold_manifest.csv"
    )

    folds = folds[
        folds.group == GROUP
    ]

    model_inventory = pd.read_csv(
        INVENTORY / "model_inventory.csv"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nVERIFYING MODEL WEIGHTS")

    frozen_models = {}

    for model_id in MODELS:

        rows = model_inventory[
            model_inventory.model == model_id
        ]

        if len(rows) != 1:

            raise RuntimeError(
                f"Invalid inventory: {model_id}"
            )

        row = rows.iloc[0]

        path = base.validate_file(
            row.weights,
            row.weights_sha256
        )

        frozen_models[model_id] = {
            "relative_weights_path": (
                path.relative_to(EXP).as_posix()
            ),
            "sha256": final.sha256_file(path),
        }

        print(
            model_id,
            "| SHA256:",
            frozen_models[model_id]["sha256"]
        )

    # ==================================================
    # Final deployment weights from full VALID85
    # ==================================================

    reliability = stability.calculate_reliability(
        individual,
        set(cases.case_id)
    )

    reliability = {
        model: reliability[model]
        for model in MODELS
    }

    print("\nFINAL RELIABILITY WEIGHTS")

    weight_table = (
        pd.DataFrame(reliability)
        .T.reset_index()
        .rename(columns={"index": "model"})
    )

    print(
        weight_table.round(6)
        .to_string(index=False)
    )

    weight_table.to_csv(
        OUT / "final_reliability_weights.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ==================================================
    # Reproduction with the original OOF weights
    # ==================================================

    print("\nCHECKING OUT-OF-FOLD REPRODUCTION")

    fold_lookup = {}

    for fold in folds.itertuples(index=False):

        calibration_ids = set(
            fold.calibration_cases.split(";")
        )

        evaluation_ids = set(
            fold.evaluation_cases.split(";")
        )

        if calibration_ids & evaluation_ids:

            raise RuntimeError(
                "Fold overlap."
            )

        fold_weights = (
            stability.calculate_reliability(
                individual,
                calibration_ids
            )
        )

        for case_id in evaluation_ids:

            if case_id in fold_lookup:

                raise RuntimeError(
                    "Repeated evaluation case."
                )

            fold_lookup[case_id] = fold_weights

    if set(fold_lookup) != set(cases.case_id):

        raise RuntimeError(
            "Incomplete fold coverage."
        )

    old_methods = {
        method["name"]: method
        for method in ablation.make_methods(GROUP)
    }

    audit = []

    full_valid_records = []

    for index, case in enumerate(
        cases.itertuples(index=False),
        1
    ):

        base.validate_file(
            case.image_path,
            case.image_sha256
        )

        base.validate_file(
            case.annotation_path,
            case.annotation_sha256
        )

        image = base.read_image(
            case.image_path
        )

        height, width = image.shape[:2]

        gt = base.read_ground_truth(
            case.annotation_path,
            height,
            width
        )

        predictions = {
            model: base.load_prediction(
                base.get_cache_path(
                    model,
                    case.image_sha256
                )
            )
            for model in MODELS
        }

        cache = {
            MODELS: adaptive.build_zone_cache(
                predictions,
                MODELS
            )
        }

        fold_weights = fold_lookup[
            case.case_id
        ]

        for method, old_name in METHOD_MAPPING.items():

            previous_masks = ablation.fuse(
                old_methods[old_name],
                predictions,
                cache,
                fold_weights,
            )

            current = final.fuse_cached(
                predictions,
                fold_weights,
                method
            )

            masks = current["masks"]

            different_pixels = int(
                (previous_masks != masks).sum()
            )

            if different_pixels:

                raise RuntimeError(
                    f"Mask reproduction failed: "
                    f"{case.case_id} {method}"
                )

            reference = old_detail[
                (old_detail.case_id == case.case_id)
                & (old_detail.model == old_name)
            ]

            if len(reference) != 3:

                raise RuntimeError(
                    "Missing ablation reference."
                )

            max_difference = 0.0

            for cls, zone in enumerate(final.ZONES):

                actual = base.mask_metrics(
                    gt[cls],
                    masks[cls]
                )

                old = reference[
                    reference.zone == zone
                ].iloc[0]

                for metric in [
                    "tp_pixels",
                    "fp_pixels",
                    "fn_pixels",
                ]:

                    if int(actual[metric]) != int(
                        old[metric]
                    ):

                        raise RuntimeError(
                            "Metric pixel count mismatch."
                        )

                for metric in ["iou", "dice"]:

                    a = actual[metric]
                    b = old[metric]

                    if pd.isna(a) and pd.isna(b):

                        continue

                    if pd.isna(a) or pd.isna(b):

                        raise RuntimeError(
                            "Metric NaN mismatch."
                        )

                    max_difference = max(
                        max_difference,
                        abs(a-b)
                    )

            if max_difference > 1e-8:

                raise RuntimeError(
                    "Metric reproduction failed."
                )

            audit.append({
                "case_id": case.case_id,
                "method": method,
                "different_pixels": different_pixels,
                "max_metric_difference": max_difference,
                "status": "PASSED",
            })

            # Evaluate the frozen full-VALID weights
            # separately from OOF results.

            result = final.fuse_cached(
                predictions,
                reliability,
                method
            )

            for cls, zone in enumerate(final.ZONES):

                full_valid_records.append({
                    "group": GROUP,
                    "case_id": case.case_id,
                    "model": method,
                    "zone": zone,
                    "zone_overlap":
                        result["zone_overlap"],
                    "elapsed_ms": sum(
                        float(
                            predictions[m]["elapsed_ms"]
                        )
                        for m in MODELS
                    ),
                    **base.mask_metrics(
                        gt[cls],
                        result["masks"][cls]
                    ),
                })

        if index % 10 == 0 or index == len(cases):

            print(
                "Validated:",
                index,
                "/",
                len(cases),
                flush=True
            )

    audit_df = pd.DataFrame(audit)

    audit_df.to_csv(
        OUT / "final_component_reproduction.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nREPRODUCTION AUDIT")

    print(
        audit_df.groupby("method")
        .agg(
            cases=("case_id", "size"),
            different_pixels=(
                "different_pixels", "sum"
            ),
            max_metric_difference=(
                "max_metric_difference", "max"
            )
        )
        .to_string()
    )

    # ==================================================
    # Full VALID calibration results vs OOF results
    # ==================================================

    detail = pd.DataFrame(
        full_valid_records
    )

    full_summary = base.summarize(
        detail
    )

    comparison = []

    for method, old_name in METHOD_MAPPING.items():

        oof = old_summary[
            (old_summary.group == GROUP)
            & (old_summary.model == old_name)
        ].iloc[0]

        full = full_summary[
            full_summary.model == method
        ].iloc[0]

        comparison.append({
            "method": method,
            "oof_macro_iou": oof.macro_iou,
            "full_valid_macro_iou": full.macro_iou,
            "oof_macro_dice": oof.macro_dice,
            "full_valid_macro_dice": full.macro_dice,
            "oof_zone_recall": oof.zone_recall,
            "full_valid_zone_recall": full.zone_recall,
            "oof_false_zone_rate": oof.false_zone_rate,
            "full_valid_false_zone_rate":
                full.false_zone_rate,
        })

    comparison = pd.DataFrame(comparison)

    comparison.to_csv(
        OUT / "oof_vs_frozen_weights.csv",
        index=False,
        encoding="utf-8-sig"
    )

    detail.to_csv(
        OUT / "full_valid_per_zone.csv",
        index=False,
        encoding="utf-8-sig"
    )

    full_summary.to_csv(
        OUT / "full_valid_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nOOF VS FULL VALID CALIBRATION")

    printable = comparison.copy()

    for column in printable.columns[1:]:

        printable[column] = (
            printable[column]*100
        ).round(4)

    print(
        printable.to_string(index=False)
    )

    # ==================================================
    # Freeze all selected algorithms and parameters
    # ==================================================

    config = {
        "status": "FROZEN",
        "component_version": "Anatomy_MIX_Final_V1",
        "architecture": "YOLOv8s-seg",
        "primary_method": "MIX_E",
        "conservative_method": "MIX_B",
        "comparison_methods": [
            "MIX_A",
            "MIX_C",
            "EQUAL_WEIGHTS",
        ],
        "primary_model": final.A7,
        "model_ids": list(MODELS),
        "models": frozen_models,
        "zones": list(final.ZONES),
        "methods": final.METHODS,
        "rescue_confidence": 0.35,
        "reliability_weights": reliability,
        "calibration": {
            "group": GROUP,
            "images": len(cases),
            "weight_source": "Full frozen VALID85",
            "selection_performed_on_valid": True,
            "full_valid_metrics_are_in_sample": True,
        },
        "inference": {
            "imgsz": 640,
            "confidence": 0.25,
            "nms_iou": 0.70,
            "retina_masks": True,
            "augment": False,
        },
        "component_sha256": final.sha256_file(
            EXP / "anatomy_mix_final.py"
        ),
        "validation_manifest_sha256": (
            final.sha256_file(
                base.VALID / "V5_validation.csv"
            )
        ),
        "validation_lock_sha256": (
            final.sha256_file(
                base.VALID / "_FROZEN.json"
            )
        ),
        "software": {
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "numpy": np.__version__,
        },
        "diagnostics": {
            "agreement_is_not_calibrated_reliability": True,
            "vote_maps_are_not_probabilities": True,
        },
        "test_accessed": False,
    }

    config_path = final.CONFIG_PATH

    config_path.write_text(
        json.dumps(
            config,
            indent=2
        ),
        encoding="utf-8"
    )

    lock = {
        "status": "FROZEN",
        "component": "Anatomy_MIX_Final_V1",
        "primary_method": "MIX_E",
        "conservative_method": "MIX_B",
        "configuration_sha256": (
            final.sha256_file(config_path)
        ),
        "component_sha256": (
            config["component_sha256"]
        ),
        "reproduced_cases": len(cases),
        "reproduced_methods": len(METHOD_MAPPING),
        "reproduction_checks": len(audit_df),
        "different_mask_pixels": int(
            audit_df.different_pixels.sum()
        ),
        "max_metric_difference": float(
            audit_df.max_metric_difference.max()
        ),
        "test_accessed": False,
    }

    (OUT / "_FROZEN.json").write_text(
        json.dumps(
            lock,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("FINAL ANATOMY MIX FROZEN")
    print("=" * 100)

    print("Primary method: MIX_E")
    print("Conservative method: MIX_B")
    print("Calibration images:", len(cases))
    print("Reproduction checks:", len(audit_df))
    print("Different mask pixels:", 0)
    print("Configuration:", config_path)
    print("RESULTS:", OUT)
    print("No model retraining.")
    print("No new neural network inference.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

