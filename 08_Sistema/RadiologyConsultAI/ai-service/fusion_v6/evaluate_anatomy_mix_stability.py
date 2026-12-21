from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold

import run_anatomy_mix_inference as base
import run_anatomy_mix_adaptive_v1 as adaptive


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
ADAPTIVE = ROOT / "adaptive_mix_v1"
OUT = ROOT / "stability_analysis"

SEED = 42
N_SPLITS = 5
N_BOOTSTRAP = 10000

ZONES = ["Distal", "Proximal", "Shaft"]

A4 = "A4_V4"
A5 = "A5_V5_Original"
A6 = "A6_V5_Refined"
A7 = "A7_V5_Refined_V2"

TRIPLE = (A5, A6, A7)
QUAD = (A4, A5, A6, A7)

GROUPS = ["V5", "MODERN", "ALL"]


def patient_group(row):

    if (
        bool(row.patient_known)
        and pd.notna(row.patients)
        and str(row.patients).strip()
    ):

        return str(row.patients).strip().lower()

    # Unknown patients cannot be safely linked.
    # Treat each image identity as a separate unit,
    # and report known-patient-only results separately.

    return "UNKNOWN_IMAGE:" + str(row.identity)


def make_candidates(group):

    configs = []

    for name, family, gate, confidence, agreement, threshold in [

        ("MIX_BASE", "Reference",
         "none", 0.00, 0.00, 0.50),

        ("MIX_A", "AgreementWeighted",
         "none", 0.00, 0.25, 0.45),

        ("MIX_B", "SoloConfidence",
         "solo", 0.35, 0.00, 0.50),

        ("MIX_C", "PrimaryRescue",
         "primary", 0.35, 0.00, 0.50),

    ]:

        temporary = []

        adaptive.add_config(
            temporary,
            TRIPLE,
            family,
            gate=gate,
            solo_conf=confidence,
            agreement_weight=agreement,
            threshold=threshold,
        )

        config = temporary[0]
        config["name"] = name

        configs.append(config)

    if group in ["MODERN", "ALL"]:

        temporary = []

        adaptive.add_config(
            temporary,
            QUAD,
            "PrimaryRescue",
            gate="primary",
            solo_conf=0.35,
            threshold=0.50,
        )

        config = temporary[0]
        config["name"] = "MIX_D"

        configs.append(config)

    return configs


def calculate_reliability(detail, case_ids):

    subset = detail[
        detail.case_id.isin(case_ids)
        & detail.gt_present
    ]

    result = {}

    for model, rows in subset.groupby("model"):

        values = {}

        for zone in ZONES:

            score = rows.loc[
                rows.zone == zone,
                "iou"
            ].mean()

            if not np.isfinite(score):

                raise RuntimeError(
                    f"No calibration samples: {model} {zone}"
                )

            values[f"{zone}_iou"] = float(score)

        values["macro_iou"] = float(
            np.mean([
                values[f"{zone}_iou"]
                for zone in ZONES
            ])
        )

        result[model] = values

    return result


def create_folds(cases):

    cases = cases.copy()

    cases["patient_group"] = [
        patient_group(row)
        for row in cases.itertuples(index=False)
    ]

    unique_groups = cases.patient_group.nunique()

    splits = min(N_SPLITS, unique_groups)

    if splits < 2:
        raise RuntimeError("Insufficient patient groups")

    splitter = GroupKFold(
        n_splits=splits
    )

    folds = []

    for fold, (train_idx, valid_idx) in enumerate(

        splitter.split(
            cases,
            groups=cases.patient_group
        ),

        1

    ):

        calibration = cases.iloc[train_idx].copy()
        evaluation = cases.iloc[valid_idx].copy()

        overlap = set(
            calibration.patient_group
        ) & set(
            evaluation.patient_group
        )

        if overlap:

            raise RuntimeError(
                "Known patient/group overlap"
            )

        folds.append((
            fold,
            calibration,
            evaluation
        ))

    return cases, folds


def macro_iou(df):

    subset = df[df.gt_present]

    return float(
        subset.groupby("zone")
        .iou.mean()
        .mean()
    )


def bootstrap_comparison(frame, candidate, reference):

    a = frame[
        frame.model == candidate
    ][[
        "case_id",
        "zone",
        "patient_group",
        "gt_present",
        "iou",
    ]].copy()

    b = frame[
        frame.model == reference
    ][[
        "case_id",
        "zone",
        "iou"
    ]].copy()

    paired = a.merge(
        b,
        on=["case_id", "zone"],
        suffixes=("_candidate", "_reference"),
        validate="one_to_one"
    )

    paired = paired[
        paired.gt_present
    ].copy()

    paired["difference"] = (
        paired.iou_candidate
        - paired.iou_reference
    )

    groups = sorted(
        paired.patient_group.unique()
    )

    # Precompute group-level sums and counts.
    # This preserves within-patient dependence.

    sums = np.zeros(
        (len(groups), len(ZONES)),
        dtype=float
    )

    counts = np.zeros_like(sums)

    for i, patient in enumerate(groups):

        subset = paired[
            paired.patient_group == patient
        ]

        for j, zone in enumerate(ZONES):

            values = subset.loc[
                subset.zone == zone,
                "difference"
            ].to_numpy()

            sums[i, j] = values.sum()
            counts[i, j] = len(values)

    observed = float(
        np.mean(
            sums.sum(axis=0)
            / counts.sum(axis=0)
        )
    )

    rng = np.random.default_rng(SEED)

    samples = []

    for _ in range(N_BOOTSTRAP):

        selected = rng.integers(
            0,
            len(groups),
            size=len(groups)
        )

        sampled_sums = sums[selected].sum(axis=0)
        sampled_counts = counts[selected].sum(axis=0)

        if (sampled_counts == 0).any():
            continue

        samples.append(
            float(
                np.mean(
                    sampled_sums / sampled_counts
                )
            )
        )

    samples = np.asarray(samples)

    if not len(samples):

        raise RuntimeError(
            "No valid bootstrap samples"
        )

    return {
        "candidate": candidate,
        "reference": reference,
        "patient_or_image_groups": len(groups),
        "observed_gain": observed,
        "ci95_lower": float(
            np.quantile(samples, 0.025)
        ),
        "ci95_upper": float(
            np.quantile(samples, 0.975)
        ),
        "bootstrap_positive_fraction": float(
            (samples > 0).mean()
        ),
        "valid_bootstrap_iterations": len(samples),
    }


def main():

    print("=" * 100)
    print("ANATOMY MIX - GROUPED STABILITY ANALYSIS")
    print("=" * 100)

    if not (ADAPTIVE / "_COMPLETED.json").is_file():

        raise RuntimeError(
            "Adaptive experiment incomplete"
        )

    manifests = base.load_manifests()

    individual = pd.read_csv(
        INFERENCE / "per_image_per_zone.csv"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    fold_records = []
    reliability_records = []

    for group in GROUPS:

        print("\n" + "=" * 100)
        print("GROUP:", group)
        print("=" * 100)

        cases, folds = create_folds(
            manifests[group]
        )

        configurations = make_candidates(group)

        original = individual[
            individual.group == group
        ].copy()

        print("Images:", len(cases))

        print(
            "Patient/image groups:",
            cases.patient_group.nunique()
        )

        print("Folds:", len(folds))

        members = sorted({
            model
            for config in configurations
            for model in config["models"]
        })

        for fold, calibration, evaluation in folds:

            print(
                "\nFold:", fold,
                "| Calibration:", len(calibration),
                "| Evaluation:", len(evaluation)
            )

            reliability = calculate_reliability(
                original,
                set(calibration.case_id)
            )

            fold_records.append({
                "group": group,
                "fold": fold,
                "calibration_images": len(calibration),
                "evaluation_images": len(evaluation),
                "calibration_groups":
                    calibration.patient_group.nunique(),
                "evaluation_groups":
                    evaluation.patient_group.nunique(),
                "group_overlap": 0,
                "calibration_cases":
                    ";".join(calibration.case_id),
                "evaluation_cases":
                    ";".join(evaluation.case_id),
            })

            for model in members:

                reliability_records.append({
                    "group": group,
                    "fold": fold,
                    "model": model,
                    **reliability[model],
                })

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

                zone_cache = {}

                for config in configurations:

                    models = tuple(config["models"])

                    if models not in zone_cache:

                        zone_cache[models] = (
                            adaptive.build_zone_cache(
                                predictions,
                                models
                            )
                        )

                outputs = {}

                for model in members:

                    outputs[model] = (
                        predictions[model]["masks"],
                        (model,),
                    )

                for config in configurations:

                    masks, _ = adaptive.fuse_adaptive(
                        config,
                        zone_cache[
                            tuple(config["models"])
                        ],
                        reliability,
                    )

                    outputs[config["name"]] = (
                        masks,
                        config["models"],
                    )

                for model, (masks, used_models) in outputs.items():

                    overlap = base.zone_overlap(masks)

                    inference_ms = sum(
                        float(
                            predictions[m]["elapsed_ms"]
                        )
                        for m in used_models
                    )

                    for cls, zone in enumerate(ZONES):

                        metrics = base.mask_metrics(
                            gt[cls],
                            masks[cls]
                        )

                        records.append({
                            "group": group,
                            "fold": fold,
                            "case_id": case.case_id,
                            "identity": case.identity,
                            "patient_known": case.patient_known,
                            "patients": case.patients,
                            "patient_group": case.patient_group,
                            "model": model,
                            "zone": zone,
                            "elapsed_ms": inference_ms,
                            "zone_overlap": overlap,
                            **metrics,
                        })

            print("Fold completed.")

    detail = pd.DataFrame(records)

    if detail.duplicated([
        "group", "case_id", "model", "zone"
    ]).any():

        raise RuntimeError(
            "Repeated out-of-fold predictions"
        )

    summary = base.summarize(detail)

    # Reproduce individual model metrics.

    previous = pd.read_csv(
        INFERENCE / "individual_model_summary.csv"
    )

    reproduced = summary.merge(
        previous[["group", "model", "macro_iou"]],
        on=["group", "model"],
        suffixes=("_new", "_previous"),
    )

    max_difference = float(
        (
            reproduced.macro_iou_new
            - reproduced.macro_iou_previous
        ).abs().max()
    )

    print("\nIndividual baseline reproduction:")

    print(
        "Maximum absolute difference:",
        max_difference
    )

    if max_difference > 1e-8:

        raise RuntimeError(
            "Individual baseline reproduction failed"
        )

    fold_summary = base.summarize(
        detail.assign(
            group=(
                detail.group
                + "_FOLD_"
                + detail.fold.astype(str)
            )
        )
    )

    known = base.summarize(
        detail[detail.patient_known]
    )

    bootstrap_rows = []

    for group in GROUPS:

        subset = detail[
            detail.group == group
        ]

        candidates = [
            name
            for name in subset.model.unique()
            if name.startswith("MIX_")
        ]

        for population, population_data in [

            ("ALL_CASES", subset),

            (
                "KNOWN_PATIENTS",
                subset[subset.patient_known]
            ),

        ]:

            for candidate in candidates:

                result = bootstrap_comparison(
                    population_data,
                    candidate,
                    A7
                )

                bootstrap_rows.append({
                    "group": group,
                    "population": population,
                    **result,
                })

    bootstrap = pd.DataFrame(bootstrap_rows)

    # Save all experiment records.

    detail.to_csv(
        OUT / "out_of_fold_per_zone.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUT / "out_of_fold_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    fold_summary.to_csv(
        OUT / "fold_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    known.to_csv(
        OUT / "known_patient_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    bootstrap.to_csv(
        OUT / "paired_cluster_bootstrap.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(fold_records).to_csv(
        OUT / "fold_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(reliability_records).to_csv(
        OUT / "fold_reliability_weights.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 100)
    print("OUT-OF-FOLD RESULTS")
    print("=" * 100)

    columns = [
        "group",
        "model",
        "images",
        "macro_iou",
        "macro_dice",
        "Distal_iou",
        "Proximal_iou",
        "Shaft_iou",
        "zone_recall",
        "false_zone_rate",
        "missed_zones",
        "false_zones",
    ]

    table = summary[columns].copy()

    for col in columns[3:10]:

        table[col] = (
            table[col] * 100
        ).round(2)

    print(
        table.sort_values(
            ["group", "macro_iou"],
            ascending=[True, False]
        ).to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("PAIRED CLUSTER BOOTSTRAP VS A7")
    print("=" * 100)

    table = bootstrap.copy()

    for col in [
        "observed_gain",
        "ci95_lower",
        "ci95_upper",
        "bootstrap_positive_fraction",
    ]:

        table[col] = (
            table[col] * 100
        ).round(2)

    print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("KNOWN PATIENT SENSITIVITY ANALYSIS")
    print("=" * 100)

    table = known[[
        "group",
        "model",
        "images",
        "macro_iou",
        "macro_dice",
        "zone_recall",
        "false_zone_rate",
    ]].copy()

    for col in [
        "macro_iou",
        "macro_dice",
        "zone_recall",
        "false_zone_rate",
    ]:

        table[col] = (
            table[col] * 100
        ).round(2)

    print(
        table.sort_values(
            ["group", "macro_iou"],
            ascending=[True, False]
        ).to_string(index=False)
    )

    # Publication-quality confidence interval plots.

    for group in GROUPS:

        plot_data = bootstrap[
            (bootstrap.group == group)
            & (bootstrap.population == "ALL_CASES")
        ].copy()

        plot_data = plot_data.sort_values(
            "observed_gain"
        )

        mean = plot_data.observed_gain.to_numpy() * 100

        low = plot_data.ci95_lower.to_numpy() * 100

        high = plot_data.ci95_upper.to_numpy() * 100

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hlines(
            plot_data.candidate,
            low,
            high
        )

        ax.scatter(
            mean,
            plot_data.candidate,
            zorder=3
        )

        ax.axvline(
            0,
            linestyle="--",
            color="gray"
        )

        ax.set_xlabel(
            "Macro IoU difference vs A7 (percentage points)"
        )

        ax.set_title(
            f"{group}: paired cluster bootstrap 95% CI"
        )

        ax.grid(axis="x", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            OUT / f"{group}_bootstrap_ci.png",
            dpi=600,
            bbox_inches="tight"
        )

        plt.close(fig)

    config = {
        "groups": GROUPS,
        "folds": N_SPLITS,
        "bootstrap_iterations": N_BOOTSTRAP,
        "seed": SEED,
        "weights_recalculated_per_fold": True,
        "candidate_parameters_preselected_on_valid": True,
        "independent_hyperparameter_validation": False,
        "unknown_patients_treated_as_image_groups": True,
        "known_patient_subset_weights_calibrated_on_all_cases": True,
        "bootstrap_conditional_on_oof_predictions": True,
        "multiple_comparison_adjustment": False,
        "test_accessed": False,
        "neural_network_retraining": False,
    }

    (OUT / "experiment_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    (OUT / "_COMPLETED.json").write_text(
        json.dumps({
            "status": "COMPLETED",
            "evaluation_rows": len(detail),
            "baseline_max_difference": max_difference,
            "test_accessed": False,
        }, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("ANATOMY MIX STABILITY ANALYSIS COMPLETED")
    print("=" * 100)

    print("Evaluation rows:", len(detail))
    print("RESULTS:", OUT)
    print("No neural network retraining.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

