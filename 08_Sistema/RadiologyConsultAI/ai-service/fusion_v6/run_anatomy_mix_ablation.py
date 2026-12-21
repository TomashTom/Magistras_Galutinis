from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import run_anatomy_mix_inference as base
import run_anatomy_mix_adaptive_v1 as adaptive
import evaluate_anatomy_mix_stability as stability


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
STABILITY = ROOT / "stability_analysis"
OUT = ROOT / "ablation_study"

A4 = "A4_V4"
A5 = "A5_V5_Original"
A6 = "A6_V5_Refined"
A7 = "A7_V5_Refined_V2"

TRIPLE = (A5, A6, A7)
QUAD = (A4, A5, A6, A7)

ZONES = ["Distal", "Proximal", "Shaft"]

GROUPS = ["V5", "MODERN", "ALL"]

EPS = 1e-8


def make_methods(group):

    methods = [
        {
            "name": "01_A5_Original",
            "models": (A5,),
            "individual": True,
        },
        {
            "name": "02_A6_Refined",
            "models": (A6,),
            "individual": True,
        },
        {
            "name": "03_A7_Refined_V2",
            "models": (A7,),
            "individual": True,
        },
    ]

    def add(
        name,
        models=TRIPLE,
        gate="primary",
        reliability=True,
        confidence=True,
        agreement=0.0,
        threshold=0.50,
    ):

        methods.append({
            "name": name,
            "models": tuple(models),
            "individual": False,
            "gate": gate,
            "reliability": reliability,
            "confidence": confidence,
            "agreement": agreement,
            "threshold": threshold,
            "solo_conf": 0.35,
        })

    add(
        "04_Without_A5",
        models=(A6, A7)
    )

    add(
        "05_Without_A6",
        models=(A5, A7)
    )

    add(
        "06_Without_A7",
        models=(A5, A6),
        gate="solo"
    )

    add(
        "07_Without_Reliability",
        reliability=False
    )

    add(
        "08_Without_Confidence",
        confidence=False
    )

    add(
        "09_Without_Presence_Gate",
        gate="none"
    )

    add(
        "10_Equal_Weights",
        reliability=False,
        confidence=False
    )

    add(
        "11_MIX_A",
        gate="none",
        agreement=0.25,
        threshold=0.45
    )

    add(
        "12_MIX_B",
        gate="solo"
    )

    add(
        "13_MIX_C"
    )

    if group in ["MODERN", "ALL"]:

        add(
            "14_MIX_C_Plus_A4",
            models=QUAD
        )

    return methods


def accept_zone(method, data):

    models = method["models"]

    active = data["active"]

    confidence = data["confidence"]

    active_idx = np.flatnonzero(active)

    count = len(active_idx)

    if count == 0:

        return False

    gate = method["gate"]

    if gate == "none":

        return True

    if gate == "primary":

        if A7 not in models:

            raise RuntimeError(
                "Primary model missing"
            )

        primary_idx = models.index(A7)

        if active[primary_idx]:

            return True

    if count >= 2:

        return True

    return bool(
        confidence[active_idx[0]]
        >= method["solo_conf"]
    )


def fuse(method, predictions, zone_cache, reliability):

    models = method["models"]

    if method["individual"]:

        return predictions[models[0]]["masks"].copy()

    sample = predictions[models[0]]["masks"]

    result = np.zeros_like(
        sample,
        dtype=bool
    )

    cache = zone_cache[models]

    for cls, zone in enumerate(ZONES):

        data = cache[zone]

        if not accept_zone(method, data):

            continue

        weights = np.ones(
            len(models),
            dtype=np.float32
        )

        if method["reliability"]:

            for i, model in enumerate(models):

                weights[i] *= reliability[
                    model
                ][f"{zone}_iou"]

        if method["confidence"]:

            weights *= data["confidence"]

        strength = method["agreement"]

        weights *= (
            (1.0 - strength)
            + strength * data["mean_agreement"]
        )

        weights[~data["active"]] = 0

        total = float(weights.sum())

        if total <= EPS:

            continue

        votes = np.zeros(
            sample.shape[1:],
            dtype=np.float32
        )

        for mask, weight in zip(
            data["masks"],
            weights
        ):

            votes += mask * weight

        votes /= total

        result[cls] = (
            votes >= method["threshold"]
        )

    return result


def compare_reference(summary):

    previous = pd.read_csv(
        STABILITY / "out_of_fold_summary.csv"
    )

    mapping = {
        "01_A5_Original": A5,
        "02_A6_Refined": A6,
        "03_A7_Refined_V2": A7,
        "09_Without_Presence_Gate": "MIX_BASE",
        "11_MIX_A": "MIX_A",
        "12_MIX_B": "MIX_B",
        "13_MIX_C": "MIX_C",
        "14_MIX_C_Plus_A4": "MIX_D",
    }

    metrics = [
        "macro_iou",
        "macro_dice",
        "zone_recall",
        "false_zone_rate",
    ]

    rows = []

    for row in summary.to_dict("records"):

        if row["model"] not in mapping:

            continue

        previous_name = mapping[
            row["model"]
        ]

        old = previous[
            (previous.group == row["group"])
            & (previous.model == previous_name)
        ]

        if len(old) != 1:

            raise RuntimeError(
                f"Missing reference: {previous_name}"
            )

        old = old.iloc[0]

        differences = {
            metric: abs(
                row[metric] - old[metric]
            )
            for metric in metrics
        }

        maximum = max(
            differences.values()
        )

        rows.append({
            "group": row["group"],
            "method": row["model"],
            "reference": previous_name,
            "max_absolute_difference": maximum,
            "status": (
                "PASSED"
                if maximum <= 1e-6
                else "FAILED"
            ),
        })

    result = pd.DataFrame(rows)

    if not (result.status == "PASSED").all():

        print(result.to_string(index=False))

        raise RuntimeError(
            "Reference reproduction failed"
        )

    return result


def create_figure(summary, group):

    subset = summary[
        summary.group == group
    ].sort_values("macro_iou")

    values = subset.macro_iou * 100

    colors = [
        "#25865A" if model == "13_MIX_C"
        else "#426A91"
        for model in subset.model
    ]

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    bars = ax.barh(
        subset.model,
        values,
        color=colors
    )

    baseline = subset.loc[
        subset.model == "03_A7_Refined_V2",
        "macro_iou"
    ].iloc[0] * 100

    ax.axvline(
        baseline,
        color="#B44444",
        linestyle="--",
        label="A7 individual"
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_xlim(
        0,
        min(100, values.max() + 8)
    )

    ax.set_xlabel("Macro IoU (%)")
    ax.set_title(f"Anatomy MIX ablation - {group}")

    ax.grid(
        axis="x",
        alpha=0.20
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / f"{group}_ablation.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    print("=" * 100)
    print("ANATOMY MIX - ABLATION STUDY")
    print("=" * 100)

    if not (STABILITY / "_COMPLETED.json").is_file():

        raise RuntimeError(
            "Stability analysis is incomplete"
        )

    manifests = base.load_manifests()

    individual = pd.read_csv(
        INFERENCE / "per_image_per_zone.csv"
    )

    old_folds = pd.read_csv(
        STABILITY / "fold_manifest.csv"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    method_records = []

    for group in GROUPS:

        print("\n" + "=" * 100)
        print("GROUP:", group)
        print("=" * 100)

        cases = manifests[group].copy()

        cases["patient_group"] = [
            stability.patient_group(row)
            for row in cases.itertuples(index=False)
        ]

        methods = make_methods(group)

        members = sorted({
            model
            for method in methods
            for model in method["models"]
        })

        for method in methods:

            method_records.append({
                "group": group,
                **method,
                "models": ";".join(method["models"]),
                "model_count": len(method["models"]),
            })

        print("Images:", len(cases))
        print("Methods:", len(methods))

        group_folds = old_folds[
            old_folds.group == group
        ]

        original = individual[
            individual.group == group
        ]

        evaluated_cases = set()

        for fold in group_folds.itertuples(index=False):

            calibration_ids = set(
                fold.calibration_cases.split(";")
            )

            evaluation_ids = set(
                fold.evaluation_cases.split(";")
            )

            if calibration_ids & evaluation_ids:

                raise RuntimeError(
                    "Fold case overlap"
                )

            if evaluated_cases & evaluation_ids:

                raise RuntimeError(
                    "Repeated evaluation case"
                )

            evaluated_cases.update(
                evaluation_ids
            )

            calibration = cases[
                cases.case_id.isin(calibration_ids)
            ]

            evaluation = cases[
                cases.case_id.isin(evaluation_ids)
            ]

            if set(calibration.patient_group) & set(
                evaluation.patient_group
            ):

                raise RuntimeError(
                    "Known patient/group overlap"
                )

            if len(calibration) != len(calibration_ids):

                raise RuntimeError(
                    "Missing calibration cases"
                )

            if len(evaluation) != len(evaluation_ids):

                raise RuntimeError(
                    "Missing evaluation cases"
                )

            reliability = (
                stability.calculate_reliability(
                    original,
                    calibration_ids
                )
            )

            print(
                "Fold:", fold.fold,
                "| Calibration:", len(calibration),
                "| Evaluation:", len(evaluation)
            )

            for case in evaluation.itertuples(index=False):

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
                    for model in members
                }

                for prediction in predictions.values():

                    if prediction["masks"].shape != gt.shape:

                        raise RuntimeError(
                            "Mask geometry mismatch"
                        )

                cache = {}
                cache_times = {}

                for method in methods:

                    models = method["models"]

                    if method["individual"]:

                        continue

                    if models in cache:

                        continue

                    start = time.perf_counter()

                    cache[models] = (
                        adaptive.build_zone_cache(
                            predictions,
                            models
                        )
                    )

                    cache_times[models] = (
                        time.perf_counter() - start
                    ) * 1000

                for method in methods:

                    start = time.perf_counter()

                    masks = fuse(
                        method,
                        predictions,
                        cache,
                        reliability
                    )

                    fusion_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    fusion_ms += cache_times.get(
                        method["models"],
                        0.0
                    )

                    elapsed_ms = sum(
                        float(
                            predictions[model]["elapsed_ms"]
                        )
                        for model in method["models"]
                    )

                    overlap = base.zone_overlap(
                        masks
                    )

                    for cls, zone in enumerate(ZONES):

                        metrics = base.mask_metrics(
                            gt[cls],
                            masks[cls]
                        )

                        records.append({
                            "group": group,
                            "fold": fold.fold,
                            "case_id": case.case_id,
                            "identity": case.identity,
                            "patient_known": case.patient_known,
                            "patients": case.patients,
                            "patient_group": case.patient_group,
                            "model": method["name"],
                            "model_count": len(method["models"]),
                            "zone": zone,
                            "zone_overlap": overlap,
                            "elapsed_ms": elapsed_ms,
                            "fusion_ms": fusion_ms,
                            **metrics,
                        })

            print("Fold completed.")

        if evaluated_cases != set(cases.case_id):

            raise RuntimeError(
                "Incomplete out-of-fold coverage"
            )

    detail = pd.DataFrame(records)

    metadata = pd.DataFrame(method_records)

    if detail.duplicated([
        "group", "case_id", "model", "zone"
    ]).any():

        raise RuntimeError(
            "Repeated evaluation rows"
        )

    expected = sum(
        len(manifests[group])
        * len(make_methods(group))
        * 3
        for group in GROUPS
    )

    if len(detail) != expected:

        raise RuntimeError(
            "Evaluation row count mismatch"
        )

    summary = base.summarize(detail)

    reference_audit = compare_reference(
        summary
    )

    print("\nREFERENCE REPRODUCTION: PASSED")

    print(
        reference_audit.to_string(index=False)
    )

    full = summary[
        summary.model == "13_MIX_C"
    ][[
        "group",
        "macro_iou",
        "zone_recall",
        "false_zone_rate",
    ]].rename(columns={
        "macro_iou": "full_mix_iou",
        "zone_recall": "full_mix_recall",
        "false_zone_rate": "full_mix_false_zone",
    })

    summary = summary.merge(
        full,
        on="group",
        validate="many_to_one"
    )

    summary["iou_change_vs_full"] = (
        summary.macro_iou
        - summary.full_mix_iou
    )

    summary["recall_change_vs_full"] = (
        summary.zone_recall
        - summary.full_mix_recall
    )

    summary["false_zone_change_vs_full"] = (
        summary.false_zone_rate
        - summary.full_mix_false_zone
    )

    timings = detail.drop_duplicates([
        "group", "case_id", "model"
    ]).copy()

    timings["estimated_total_ms"] = (
        timings.elapsed_ms
        + timings.fusion_ms
    )

    timing_summary = (
        timings.groupby(["group", "model"])
        .agg(
            models=("model_count", "first"),
            mean_inference_ms=("elapsed_ms", "mean"),
            median_inference_ms=("elapsed_ms", "median"),
            mean_fusion_ms=("fusion_ms", "mean"),
            mean_estimated_total_ms=(
                "estimated_total_ms", "mean"
            ),
            median_estimated_total_ms=(
                "estimated_total_ms", "median"
            ),
        )
        .reset_index()
    )

    bootstrap_rows = []

    for group in GROUPS:

        group_detail = detail[
            detail.group == group
        ]

        for model in group_detail.model.unique():

            if model == "13_MIX_C":

                continue

            for population, population_data in [
                ("ALL_CASES", group_detail),
                (
                    "KNOWN_PATIENTS",
                    group_detail[group_detail.patient_known]
                ),
            ]:

                result = stability.bootstrap_comparison(
                    population_data,
                    "13_MIX_C",
                    model
                )

                bootstrap_rows.append({
                    "group": group,
                    "population": population,
                    **result,
                })

    bootstrap = pd.DataFrame(bootstrap_rows)

    known = base.summarize(
        detail[detail.patient_known]
    )

    outputs = {
        "ablation_per_image_per_zone.csv": detail,
        "ablation_summary.csv": summary,
        "method_inventory.csv": metadata,
        "reference_reproduction.csv": reference_audit,
        "ablation_bootstrap.csv": bootstrap,
        "known_patient_analysis.csv": known,
        "timing_summary.csv": timing_summary,
    }

    for name, frame in outputs.items():

        frame.to_csv(
            OUT / name,
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 100)
    print("ABLATION STUDY RESULTS")
    print("=" * 100)

    columns = [
        "model",
        "macro_iou",
        "macro_dice",
        "Distal_iou",
        "Proximal_iou",
        "Shaft_iou",
        "zone_recall",
        "false_zone_rate",
        "missed_zones",
        "false_zones",
        "iou_change_vs_full",
    ]

    for group in GROUPS:

        table = summary[
            summary.group == group
        ][columns].copy()

        table = table.sort_values("model")

        for col in [
            "macro_iou",
            "macro_dice",
            "Distal_iou",
            "Proximal_iou",
            "Shaft_iou",
            "zone_recall",
            "false_zone_rate",
            "iou_change_vs_full",
        ]:

            table[col] = (
                table[col] * 100
            ).round(2)

        print("\nGROUP:", group)
        print(table.to_string(index=False))

        create_figure(summary, group)

    print("\n" + "=" * 100)
    print("PAIRED BOOTSTRAP - FULL MIX C VS ABLATIONS")
    print("=" * 100)

    table = bootstrap[
        (bootstrap.group == "V5")
        & (bootstrap.population == "ALL_CASES")
    ][[
        "reference",
        "observed_gain",
        "ci95_lower",
        "ci95_upper",
        "bootstrap_positive_fraction",
    ]].copy()

    for col in [
        "observed_gain",
        "ci95_lower",
        "ci95_upper",
        "bootstrap_positive_fraction",
    ]:

        table[col] = (
            table[col] * 100
        ).round(2)

    print(
        table.sort_values("reference")
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("ESTIMATED COMPUTATIONAL COST")
    print("=" * 100)

    print(
        timing_summary[
            timing_summary.model.isin([
                "03_A7_Refined_V2",
                "04_Without_A5",
                "05_Without_A6",
                "13_MIX_C",
                "14_MIX_C_Plus_A4",
            ])
        ].round(2).to_string(index=False)
    )

    config = {
        "groups": GROUPS,
        "folds_reused": True,
        "weights_recalculated_per_fold": True,
        "unknown_patients_as_image_groups": True,
        "without_A7_uses_solo_gate": True,
        "equal_weights_use_active_models_only": True,
        "confidence_gate_retained_in_weight_ablations": True,
        "timing_is_estimated_not_end_to_end": True,
        "bootstrap_iterations": stability.N_BOOTSTRAP,
        "multiple_comparison_adjustment": False,
        "test_accessed": False,
        "new_inference": False,
        "retraining": False,
    }

    (OUT / "experiment_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    (OUT / "_COMPLETED.json").write_text(
        json.dumps({
            "status": "COMPLETED",
            "evaluation_rows": len(detail),
            "configurations": len(metadata),
            "reference_reproduction": "PASSED",
            "test_accessed": False,
        }, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("ANATOMY MIX ABLATION STUDY COMPLETED")
    print("=" * 100)

    print("Configurations:", len(metadata))
    print("Evaluation rows:", len(detail))
    print("RESULTS:", OUT)
    print("Cached predictions reused.")
    print("Original datasets unchanged.")
    print("No neural network retraining.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

