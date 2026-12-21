from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

import run_anatomy_mix_inference as base
import run_anatomy_mix_adaptive_v1 as adaptive
import evaluate_anatomy_mix_stability as stability
import run_anatomy_mix_ablation as ablation


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
STABILITY = ROOT / "stability_analysis"
ABLATION = ROOT / "ablation_study"

OUT = ROOT / "visual_audit"

GROUP = "V5"

A5 = "A5_V5_Original"
A6 = "A6_V5_Refined"
A7 = "A7_V5_Refined_V2"

METHOD_B = "12_MIX_B"
METHOD_C = "13_MIX_C"
METHOD_E = "08_Without_Confidence"

ZONES = ["Distal", "Proximal", "Shaft"]

ZONE_COLORS = np.asarray([
    [0.20, 0.55, 1.00],
    [1.00, 0.32, 0.25],
    [0.22, 0.85, 0.38],
])

MAX_CASES = 24


def image_scores(detail):

    rows = []

    for (case_id, method), subset in detail.groupby(
        ["case_id", "model"]
    ):

        present = subset[
            subset.gt_present
        ]

        absent = subset[
            ~subset.gt_present
        ]

        rows.append({
            "case_id": case_id,
            "model": method,
            "mean_iou": float(
                present.iou.mean()
            ),
            "mean_dice": float(
                present.dice.mean()
            ),
            "missed_zones": int(
                (~present.pred_present).sum()
            ),
            "false_zones": int(
                absent.pred_present.sum()
            ),
        })

    result = pd.DataFrame(rows)

    matrix = result.pivot(
        index="case_id",
        columns="model",
        values=[
            "mean_iou",
            "mean_dice",
            "missed_zones",
            "false_zones",
        ],
    )

    output = pd.DataFrame(
        index=matrix.index
    )

    methods = {
        "A5": "01_A5_Original",
        "A6": "02_A6_Refined",
        "A7": "03_A7_Refined_V2",
        "MIX_B": METHOD_B,
        "MIX_C": METHOD_C,
        "MIX_E": METHOD_E,
    }

    for name, method in methods.items():

        for metric in [
            "mean_iou",
            "mean_dice",
            "missed_zones",
            "false_zones",
        ]:

            output[f"{name}_{metric}"] = (
                matrix[(metric, method)]
            )

    output["E_vs_A7"] = (
        output.MIX_E_mean_iou
        - output.A7_mean_iou
    )

    output["E_vs_C"] = (
        output.MIX_E_mean_iou
        - output.MIX_C_mean_iou
    )

    output["recovered_zones"] = (
        output.A7_missed_zones
        - output.MIX_E_missed_zones
    )

    return output.reset_index()


def select_cases(scores):

    selected = []
    used = set()

    def add(frame, category, count):

        accepted = 0

        for row in frame.itertuples(
            index=False
        ):

            if row.case_id in used:
                continue

            if accepted >= count:
                break

            selected.append({
                "case_id": row.case_id,
                "category": category,
            })

            used.add(row.case_id)

            accepted += 1

    # Prioritize cases with recovered zones.

    add(
        scores[
            scores.recovered_zones > 0
        ].sort_values(
            ["recovered_zones", "E_vs_A7"],
            ascending=False
        ),
        "Recovered_Zones",
        5
    )

    add(
        scores[
            scores.E_vs_A7 > 0
        ].sort_values(
            "E_vs_A7",
            ascending=False
        ),
        "Largest_Improvement",
        6
    )

    add(
        scores[
            scores.E_vs_C > 1e-8
        ].sort_values(
            "E_vs_C",
            ascending=False
        ),
        "Improvement_Over_MIX_C",
        4
    )

    add(
        scores[
            scores.E_vs_A7 < 0
        ].sort_values("E_vs_A7"),
        "Degradation",
        4
    )

    add(
        scores.sort_values(
            "MIX_E_mean_iou"
        ),
        "Difficult_Cases",
        3
    )

    add(
        scores.sort_values(
            "MIX_E_mean_iou",
            ascending=False
        ),
        "Best_Segmentation",
        2
    )

    if len(selected) < MAX_CASES:

        remaining = scores.copy()

        remaining["absolute_change"] = (
            remaining.E_vs_A7.abs()
        )

        add(
            remaining.sort_values(
                "absolute_change",
                ascending=False
            ),
            "Additional_Informative_Cases",
            MAX_CASES-len(selected)
        )

    result = pd.DataFrame(selected)

    if result.case_id.duplicated().any():

        raise RuntimeError(
            "Duplicate selected cases."
        )

    return result.merge(
        scores,
        on="case_id",
        validate="one_to_one"
    )


def mask_overlay(image, masks):

    original = image.astype(
        np.float32
    ) / 255.0

    result = original.copy()

    alpha = 0.40

    for cls in range(3):

        selected = masks[cls].astype(bool)

        result[selected] = (
            result[selected] * (1.0-alpha)
            + ZONE_COLORS[cls] * alpha
        )

    return np.clip(result, 0, 1)


def error_overlay(image, gt, pred):

    result = image.astype(
        np.float32
    ) / 255.0

    correct = (
        gt & pred
    ).any(axis=0)

    false_positive = (
        ~gt & pred
    ).any(axis=0)

    false_negative = (
        gt & ~pred
    ).any(axis=0)

    # A pixel can contain multiple class-specific errors.
    # Yellow marks simultaneous FP and FN.

    confusion = (
        false_positive & false_negative
    )

    tp_only = (
        correct
        & ~false_positive
        & ~false_negative
    )

    fp_only = (
        false_positive
        & ~false_negative
    )

    fn_only = (
        false_negative
        & ~false_positive
    )

    colors = [
        (tp_only, [0.15, 0.85, 0.25]),
        (fp_only, [1.00, 0.20, 0.20]),
        (fn_only, [0.20, 0.45, 1.00]),
        (confusion, [1.00, 0.85, 0.10]),
    ]

    for selected, color in colors:

        result[selected] = (
            result[selected] * 0.45
            + np.asarray(color) * 0.55
        )

    return np.clip(result, 0, 1)


def zone_metrics(gt, prediction):

    return [
        base.mask_metrics(
            gt[cls],
            prediction[cls]
        )
        for cls in range(3)
    ]


def metrics_title(name, gt, prediction):

    values = zone_metrics(
        gt,
        prediction
    )

    text = []

    for zone, metric in zip(
        ZONES,
        values
    ):

        if not metric["gt_present"]:

            value = (
                "FP"
                if metric["pred_present"]
                else "Absent"
            )

        else:

            value = (
                f'{metric["iou"]*100:.1f}%'
            )

        text.append(
            f"{zone[0]}:{value}"
        )

    return (
        name
        + "\n"
        + " | ".join(text)
    )


def reproduce_case_metrics(
    case_id,
    outputs,
    gt,
    previous,
):

    mapping = {
        "A5": "01_A5_Original",
        "A6": "02_A6_Refined",
        "A7": "03_A7_Refined_V2",
        "MIX_B": METHOD_B,
        "MIX_C": METHOD_C,
        "MIX_E": METHOD_E,
    }

    maximum = 0.0

    for name, prediction in outputs.items():

        reference = previous[
            (previous.case_id == case_id)
            & (previous.model == mapping[name])
        ]

        if len(reference) != 3:

            raise RuntimeError(
                f"Missing reference: {case_id} {name}"
            )

        for cls, zone in enumerate(ZONES):

            actual = base.mask_metrics(
                gt[cls],
                prediction[cls]
            )

            old = reference[
                reference.zone == zone
            ].iloc[0]

            for metric in [
                "iou",
                "dice",
            ]:

                current_value = actual[metric]
                old_value = old[metric]

                if (
                    pd.isna(current_value)
                    and pd.isna(old_value)
                ):
                    continue

                if (
                    pd.isna(current_value)
                    or pd.isna(old_value)
                ):
                    raise RuntimeError(
                        f"NaN mismatch: {case_id} {name}"
                    )

                maximum = max(
                    maximum,
                    abs(
                        current_value-old_value
                    )
                )

            for metric in [
                "tp_pixels",
                "fp_pixels",
                "fn_pixels",
                "gt_pixels",
                "pred_pixels",
            ]:

                if int(actual[metric]) != int(
                    old[metric]
                ):

                    raise RuntimeError(
                        f"Pixel mismatch: "
                        f"{case_id} {name} {zone}"
                    )

    if maximum > 1e-8:

        raise RuntimeError(
            f"Metric reproduction failed: {case_id}"
        )

    return maximum


def create_figure(
    case,
    selection,
    image,
    gt,
    outputs,
    path,
):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 16)
    )

    axes = axes.ravel()

    axes[0].imshow(image)

    axes[0].set_title(
        "Original radiograph"
    )

    axes[1].imshow(
        mask_overlay(image, gt)
    )

    axes[1].set_title(
        "Ground truth"
    )

    display = [
        ("A5", "V5 Original"),
        ("A6", "V5 Refined"),
        ("A7", "V5 Refined V2"),
        ("MIX_B", "Anatomy MIX B"),
        ("MIX_C", "Anatomy MIX C"),
        ("MIX_E", "Anatomy MIX E"),
    ]

    for axis, (key, title) in zip(
        axes[2:8],
        display
    ):

        prediction = outputs[key]

        axis.imshow(
            mask_overlay(
                image,
                prediction
            )
        )

        axis.set_title(
            metrics_title(
                title,
                gt,
                prediction
            ),
            fontsize=10
        )

    axes[8].imshow(
        error_overlay(
            image,
            gt,
            outputs["MIX_E"]
        )
    )

    axes[8].set_title(
        "MIX E segmentation errors"
    )

    for axis in axes:

        axis.axis("off")

    fig.suptitle(
        f"{case.case_id}\n"
        f"{selection.category.replace('_', ' ')} | "
        f"A7 IoU: {selection.A7_mean_iou*100:.2f}% | "
        f"MIX E IoU: {selection.MIX_E_mean_iou*100:.2f}% | "
        f"Change: {selection.E_vs_A7*100:+.2f} pp",
        fontsize=15
    )

    zone_legend = [
        Patch(
            facecolor=ZONE_COLORS[i],
            label=zone
        )
        for i, zone in enumerate(ZONES)
    ]

    error_legend = [
        Patch(
            facecolor=[0.15, 0.85, 0.25],
            label="Correct"
        ),
        Patch(
            facecolor=[1.00, 0.20, 0.20],
            label="False positive"
        ),
        Patch(
            facecolor=[0.20, 0.45, 1.00],
            label="False negative"
        ),
        Patch(
            facecolor=[1.00, 0.85, 0.10],
            label="Simultaneous FP/FN"
        ),
    ]

    fig.legend(
        handles=zone_legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=3,
        title="Anatomical zones"
    )

    fig.legend(
        handles=error_legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        title="Error map"
    )

    fig.tight_layout(
        rect=[0, 0.075, 1, 0.94]
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def create_overview(selected, figure_paths):

    for start in range(
        0,
        len(selected),
        6
    ):

        subset = selected.iloc[
            start:start+6
        ]

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(20, 15)
        )

        axes = axes.ravel()

        for axis in axes:

            axis.axis("off")

        for axis, row in zip(
            axes,
            subset.itertuples(index=False)
        ):

            image = plt.imread(
                figure_paths[row.case_id]
            )

            axis.imshow(image)

        fig.suptitle(
            "Anatomy MIX E - Visual audit",
            fontsize=18
        )

        fig.tight_layout()

        fig.savefig(
            OUT / (
                f"overview_{start//6+1:02d}.jpg"
            ),
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)


def main():

    print("=" * 100)
    print("ANATOMY MIX - FINAL VISUAL AUDIT")
    print("=" * 100)

    if not (ABLATION / "_COMPLETED.json").is_file():

        raise RuntimeError(
            "Ablation study incomplete."
        )

    manifests = base.load_manifests()

    cases = manifests[GROUP].copy()

    detail = pd.read_csv(
        ABLATION / "ablation_per_image_per_zone.csv"
    )

    detail = detail[
        detail.group == GROUP
    ].copy()

    individual = pd.read_csv(
        INFERENCE / "per_image_per_zone.csv"
    )

    individual = individual[
        individual.group == GROUP
    ]

    folds = pd.read_csv(
        STABILITY / "fold_manifest.csv"
    )

    folds = folds[
        folds.group == GROUP
    ]

    scores = image_scores(detail)

    selected = select_cases(scores)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir = OUT / "cases"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    selected = selected.merge(
        cases[[
            "case_id",
            "identity",
            "image_path",
            "image_sha256",
            "annotation_path",
            "annotation_sha256",
            "patient_known",
            "patients",
        ]],
        on="case_id",
        validate="one_to_one"
    )

    print("Available VALID images:", len(cases))
    print("Selected cases:", len(selected))

    print("\nCATEGORY DISTRIBUTION")

    print(
        selected.category.value_counts()
        .to_string()
    )

    methods = {
        method["name"]: method
        for method in ablation.make_methods(
            GROUP
        )
    }

    fold_lookup = {}

    for fold in folds.itertuples(index=False):

        calibration_ids = set(
            fold.calibration_cases.split(";")
        )

        evaluation_ids = set(
            fold.evaluation_cases.split(";")
        )

        reliability = stability.calculate_reliability(
            individual,
            calibration_ids
        )

        for case_id in evaluation_ids:

            if case_id in fold_lookup:

                raise RuntimeError(
                    "Repeated evaluation case."
                )

            fold_lookup[case_id] = (
                int(fold.fold),
                reliability
            )

    figure_paths = {}
    audit_rows = []

    for index, row in enumerate(
        selected.itertuples(index=False),
        1
    ):

        print(
            f"\n[{index}/{len(selected)}]",
            row.case_id,
            "|",
            row.category
        )

        case = cases[
            cases.case_id == row.case_id
        ].iloc[0]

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
            for model in [A5, A6, A7]
        }

        for prediction in predictions.values():

            if prediction["masks"].shape != gt.shape:

                raise RuntimeError(
                    "Mask geometry mismatch."
                )

        fold, reliability = fold_lookup[
            row.case_id
        ]

        models = (A5, A6, A7)

        cache = {
            models: adaptive.build_zone_cache(
                predictions,
                models
            )
        }

        outputs = {
            "A5": predictions[A5]["masks"],
            "A6": predictions[A6]["masks"],
            "A7": predictions[A7]["masks"],
        }

        for name, method in [
            ("MIX_B", METHOD_B),
            ("MIX_C", METHOD_C),
            ("MIX_E", METHOD_E),
        ]:

            outputs[name] = ablation.fuse(
                methods[method],
                predictions,
                cache,
                reliability
            )

        difference = reproduce_case_metrics(
            row.case_id,
            outputs,
            gt,
            detail
        )

        filename = (
            f"{index:02d}_"
            f"{row.category}_"
            f"{row.case_id}.jpg"
        )

        path = figures_dir / filename

        create_figure(
            case,
            row,
            image,
            gt,
            outputs,
            path
        )

        figure_paths[row.case_id] = str(path)

        audit_rows.append({
            "case_id": row.case_id,
            "fold": fold,
            "category": row.category,
            "max_metric_difference": difference,
            "status": "PASSED",
            "figure": str(path),
        })

        print(
            "A7 IoU:",
            round(row.A7_mean_iou*100, 2),
            "| MIX E IoU:",
            round(row.MIX_E_mean_iou*100, 2),
            "| Gain:",
            round(row.E_vs_A7*100, 2),
            "pp"
        )

    audit = pd.DataFrame(audit_rows)

    selected = selected.merge(
        audit[[
            "case_id",
            "fold",
            "figure",
        ]],
        on="case_id",
        validate="one_to_one"
    )

    selected.to_csv(
        OUT / "visual_audit_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    audit.to_csv(
        OUT / "metric_reproduction_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    scores.to_csv(
        OUT / "all_valid85_case_scores.csv",
        index=False,
        encoding="utf-8-sig"
    )

    review = selected[[
        "case_id",
        "category",
        "fold",
        "A7_mean_iou",
        "MIX_C_mean_iou",
        "MIX_E_mean_iou",
        "E_vs_A7",
        "E_vs_C",
        "figure",
    ]].copy()

    review["manual_assessment"] = ""
    review["notes"] = ""

    review_path = OUT / "manual_review.csv"

    if not review_path.exists():

        review.to_csv(
            review_path,
            index=False,
            encoding="utf-8-sig"
        )

    create_overview(
        selected,
        figure_paths
    )

    print("\n" + "=" * 100)
    print("VISUAL AUDIT SUMMARY")
    print("=" * 100)

    table = selected[[
        "case_id",
        "category",
        "A7_mean_iou",
        "MIX_C_mean_iou",
        "MIX_E_mean_iou",
        "E_vs_A7",
        "E_vs_C",
    ]].copy()

    for col in table.columns[2:]:

        table[col] = (
            table[col]*100
        ).round(2)

    print(table.to_string(index=False))

    print(
        "\nMaximum metric reproduction difference:",
        audit.max_metric_difference.max()
    )

    completion = {
        "status": "COMPLETED",
        "group": GROUP,
        "selected_cases": len(selected),
        "available_cases": len(cases),
        "reference_reproduction": "PASSED",
        "out_of_fold_weights_used": True,
        "selected_cases_are_not_random": True,
        "manual_visual_assessment_completed": False,
        "test_accessed": False,
        "new_inference": False,
    }

    (OUT / "_COMPLETED.json").write_text(
        json.dumps(
            completion,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("ANATOMY MIX VISUAL AUDIT COMPLETED")
    print("=" * 100)

    print("Figures:", len(selected))
    print("RESULTS:", OUT)
    print("Original datasets unchanged.")
    print("No neural network retraining.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

