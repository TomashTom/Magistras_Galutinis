from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_anatomy_mix_inference as base


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
OUT = ROOT / "complementarity"

ZONES = ["Distal", "Proximal", "Shaft"]

GOOD_IOU = 0.50

GROUPS = base.GROUPS


def percentage(value):

    return round(float(value) * 100, 2)


def macro_iou(df):

    return float(
        df.groupby("zone")
        .iou.mean()
        .mean()
    )


def main():

    print("=" * 100)
    print("ANATOMY MIX - MODEL COMPLEMENTARITY")
    print("=" * 100)

    if not (INFERENCE / "_COMPLETED.json").is_file():

        raise RuntimeError(
            "Inference is not completed."
        )

    detail = pd.read_csv(
        INFERENCE / "per_image_per_zone.csv"
    )

    summary = pd.read_csv(
        INFERENCE / "individual_model_summary.csv"
    )

    if detail.duplicated([
        "group",
        "model",
        "case_id",
        "zone"
    ]).any():

        raise RuntimeError(
            "Duplicated evaluation records"
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    pairwise_rows = []
    oracle_rows = []
    zone_rows = []
    fixed_zone_rows = []
    case_rows = []
    disagreement_rows = []

    for group, members in GROUPS.items():

        print("\n" + "=" * 100)
        print("GROUP:", group)
        print("=" * 100)

        subset = detail[
            detail.group == group
        ].copy()

        positive = subset[
            subset.gt_present
        ].copy()

        matrix = positive.pivot(
            index=["case_id", "zone"],
            columns="model",
            values="iou"
        )

        presence = positive.pivot(
            index=["case_id", "zone"],
            columns="model",
            values="pred_present"
        )

        if matrix[members].isna().any().any():

            raise RuntimeError(
                f"Incomplete IoU matrix: {group}"
            )

        group_summary = summary[
            summary.group == group
        ]

        best_row = group_summary.loc[
            group_summary.macro_iou.idxmax()
        ]

        best_model = best_row.model

        print("Images:", subset.case_id.nunique())
        print("GT-present zones:", len(matrix))
        print("Best model:", best_model)
        print(
            "Best macro IoU:",
            percentage(best_row.macro_iou)
        )

        # ==================================================
        # 1. Pairwise complementarity
        # ==================================================

        for model_a, model_b in itertools.combinations(
            members, 2
        ):

            a = matrix[model_a]
            b = matrix[model_b]

            a_good = a >= GOOD_IOU
            b_good = b >= GOOD_IOU

            oracle = pd.DataFrame({
                "iou": np.maximum(
                    a.to_numpy(),
                    b.to_numpy()
                )
            }, index=matrix.index).reset_index()

            oracle_iou = macro_iou(oracle)

            individual_best = max(
                macro_iou(
                    a.rename("iou").reset_index()
                ),
                macro_iou(
                    b.rename("iou").reset_index()
                )
            )

            pairwise_rows.append({
                "group": group,
                "model_a": model_a,
                "model_b": model_b,
                "evaluated_zones": len(matrix),
                "both_good": int(
                    (a_good & b_good).sum()
                ),
                "only_a_good": int(
                    (a_good & ~b_good).sum()
                ),
                "only_b_good": int(
                    (~a_good & b_good).sum()
                ),
                "both_bad": int(
                    (~a_good & ~b_good).sum()
                ),
                "a_recovers_b_missing": int(
                    (
                        presence[model_a]
                        & ~presence[model_b]
                    ).sum()
                ),
                "b_recovers_a_missing": int(
                    (
                        presence[model_b]
                        & ~presence[model_a]
                    ).sum()
                ),
                "a_better": int((a > b).sum()),
                "b_better": int((b > a).sum()),
                "equal_iou": int((a == b).sum()),
                "mean_absolute_iou_difference":
                    float(np.abs(a-b).mean()),
                "best_individual_macro_iou":
                    individual_best,
                "oracle_macro_iou": oracle_iou,
                "oracle_gain":
                    oracle_iou-individual_best,
            })

        # ==================================================
        # 2. Oracle analysis
        # ==================================================

        # Oracle uses the ground truth to select the best
        # prediction per image and zone.
        # It is NOT a deployable method.

        for count in range(1, len(members)+1):

            for combination in itertools.combinations(
                members, count
            ):

                combination = list(combination)

                values = matrix[combination]

                oracle = values.max(
                    axis=1
                ).rename("iou").reset_index()

                oracle_iou = macro_iou(oracle)

                oracle_recall = float(
                    presence[combination]
                    .any(axis=1)
                    .mean()
                )

                oracle_rows.append({
                    "group": group,
                    "models": ";".join(combination),
                    "model_count": count,
                    "oracle_macro_iou": oracle_iou,
                    "oracle_zone_recall": oracle_recall,
                    "gain_vs_group_best":
                        oracle_iou-best_row.macro_iou,
                })

        # ==================================================
        # 3. Best fixed model for each anatomical zone
        # ==================================================

        selected_models = {}

        for zone in ZONES:

            zone_data = positive[
                positive.zone == zone
            ]

            means = (
                zone_data.groupby("model")
                .iou.mean()
                .sort_values(ascending=False)
            )

            selected_models[zone] = means.index[0]

            for rank, (model, value) in enumerate(
                means.items(), 1
            ):

                zone_rows.append({
                    "group": group,
                    "zone": zone,
                    "rank": rank,
                    "model": model,
                    "mean_iou": float(value),
                })

            print(
                zone,
                "| Best:",
                means.index[0],
                "| IoU:",
                percentage(means.iloc[0])
            )

        fixed = pd.concat([
            subset[
                (subset.zone == zone)
                & (subset.model == model)
            ]
            for zone, model in selected_models.items()
        ], ignore_index=True)

        fixed_positive = fixed[
            fixed.gt_present
        ]

        fixed_negative = fixed[
            ~fixed.gt_present
        ]

        fixed_iou = macro_iou(fixed_positive)

        fixed_zone_rows.append({
            "group": group,
            "distal_model":
                selected_models["Distal"],
            "proximal_model":
                selected_models["Proximal"],
            "shaft_model":
                selected_models["Shaft"],
            "macro_iou": fixed_iou,
            "zone_recall":
                fixed_positive.pred_present.mean(),
            "false_zone_rate":
                fixed_negative.pred_present.mean(),
            "gain_vs_best":
                fixed_iou-best_row.macro_iou,
        })

        print(
            "Fixed zone selection IoU:",
            percentage(fixed_iou)
        )

        # ==================================================
        # 4. Per-case complementary predictions
        # ==================================================

        for (case_id, zone), row in matrix.iterrows():

            values = row[members]

            best_case_model = values.idxmax()

            best_iou = float(values.max())

            baseline_iou = float(
                values[best_model]
            )

            case_rows.append({
                "group": group,
                "case_id": case_id,
                "zone": zone,
                "group_best_model": best_model,
                "group_best_iou": baseline_iou,
                "case_best_model": best_case_model,
                "case_best_iou": best_iou,
                "potential_gain":
                    best_iou-baseline_iou,
                "baseline_missed":
                    not bool(
                        presence.loc[
                            (case_id, zone),
                            best_model
                        ]
                    ),
                "any_model_detected":
                    bool(
                        presence.loc[
                            (case_id, zone),
                            members
                        ].any()
                    ),
            })

        # ==================================================
        # 5. Direct prediction mask agreement
        # ==================================================

        cases = pd.read_csv(
            base.VALID / f"{group}_validation.csv"
        )

        print("\nMeasuring prediction mask agreement...")

        for index, case in enumerate(
            cases.itertuples(index=False), 1
        ):

            predictions = {}

            for model in members:

                cache_path = base.get_cache_path(
                    model,
                    case.image_sha256
                )

                if not cache_path.is_file():

                    raise FileNotFoundError(
                        cache_path
                    )

                data = base.load_prediction(
                    cache_path
                )

                predictions[model] = (
                    data["masks"].astype(bool)
                )

            for model_a, model_b in itertools.combinations(
                members, 2
            ):

                for cls, zone in enumerate(ZONES):

                    a = predictions[model_a][cls]
                    b = predictions[model_b][cls]

                    if a.shape != b.shape:

                        raise RuntimeError(
                            "Prediction geometry mismatch"
                        )

                    union = int((a | b).sum())

                    intersection = int((a & b).sum())

                    agreement = (
                        intersection / union
                        if union
                        else np.nan
                    )

                    disagreement_rows.append({
                        "group": group,
                        "case_id": case.case_id,
                        "zone": zone,
                        "model_a": model_a,
                        "model_b": model_b,
                        "a_present": bool(a.any()),
                        "b_present": bool(b.any()),
                        "mask_iou": agreement,
                        "both_empty":
                            not bool(union),
                    })

            if index % 20 == 0 or index == len(cases):

                print(
                    "Mask agreement:",
                    index,
                    "/",
                    len(cases)
                )

    # ======================================================
    # Save outputs
    # ======================================================

    pairwise = pd.DataFrame(pairwise_rows)
    oracle = pd.DataFrame(oracle_rows)
    zones = pd.DataFrame(zone_rows)
    fixed = pd.DataFrame(fixed_zone_rows)
    case_results = pd.DataFrame(case_rows)
    disagreement = pd.DataFrame(disagreement_rows)

    agreement_summary = (
        disagreement.groupby([
            "group",
            "model_a",
            "model_b",
            "zone"
        ])
        .agg(
            mean_mask_iou=("mask_iou", "mean"),
            both_empty=("both_empty", "sum"),
            cases=("case_id", "size")
        )
        .reset_index()
    )

    outputs = {
        "pairwise_complementarity.csv": pairwise,
        "oracle_combinations.csv": oracle,
        "zone_model_ranking.csv": zones,
        "fixed_zone_selection.csv": fixed,
        "per_case_complementarity.csv": case_results,
        "prediction_disagreement.csv": disagreement,
        "prediction_agreement_summary.csv":
            agreement_summary,
    }

    for name, df in outputs.items():

        df.to_csv(
            OUT / name,
            index=False,
            encoding="utf-8-sig"
        )

    # ======================================================
    # Final terminal reports
    # ======================================================

    print("\n" + "=" * 100)
    print("BEST PAIRWISE COMPLEMENTARITY")
    print("=" * 100)

    for group in GROUPS:

        top = (
            pairwise[
                pairwise.group == group
            ]
            .sort_values(
                "oracle_macro_iou",
                ascending=False
            )
            .head(5)
        )

        columns = [
            "model_a",
            "model_b",
            "only_a_good",
            "only_b_good",
            "both_bad",
            "oracle_macro_iou",
            "oracle_gain",
        ]

        table = top[columns].copy()

        for col in [
            "oracle_macro_iou",
            "oracle_gain"
        ]:

            table[col] = (
                table[col]*100
            ).round(2)

        print("\nGROUP:", group)
        print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("ORACLE POTENTIAL BY MODEL COUNT")
    print("=" * 100)

    for group in GROUPS:

        selected = oracle[
            oracle.group == group
        ]

        idx = selected.groupby(
            "model_count"
        ).oracle_macro_iou.idxmax()

        table = selected.loc[
            idx,
            [
                "model_count",
                "models",
                "oracle_macro_iou",
                "oracle_zone_recall",
                "gain_vs_group_best",
            ]
        ].copy()

        for col in [
            "oracle_macro_iou",
            "oracle_zone_recall",
            "gain_vs_group_best"
        ]:

            table[col] = (
                table[col]*100
            ).round(2)

        print("\nGROUP:", group)
        print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("FIXED ZONE-SPECIFIC SELECTION")
    print("=" * 100)

    table = fixed.copy()

    for col in [
        "macro_iou",
        "zone_recall",
        "false_zone_rate",
        "gain_vs_best"
    ]:

        table[col] = (
            table[col]*100
        ).round(2)

    print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("RECOVERABLE BASELINE ERRORS")
    print("=" * 100)

    for group in GROUPS:

        cases = case_results[
            case_results.group == group
        ]

        improved = (
            cases.potential_gain > 1e-8
        )

        improved_10 = (
            cases.potential_gain >= 0.10
        )

        recovered = (
            cases.baseline_missed
            & cases.any_model_detected
        )

        print(
            group,
            "| GT zones:", len(cases),
            "| Potential improvement:",
            int(improved.sum()),
            "| Improvement >= 10 pp:",
            int(improved_10.sum()),
            "| Missed zones recoverable:",
            int(recovered.sum())
        )

    config = {
        "good_iou_threshold": GOOD_IOU,
        "groups": GROUPS,
        "oracle_uses_ground_truth": True,
        "oracle_is_deployable": False,
        "fixed_zone_selection_uses_same_valid": True,
        "new_model_inference": False,
        "test_accessed": False,
    }

    (OUT / "analysis_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    (OUT / "_COMPLETED.json").write_text(
        json.dumps({
            "status": "COMPLETED",
            "pairwise_comparisons": len(pairwise),
            "oracle_combinations": len(oracle),
            "prediction_agreement_rows":
                len(disagreement),
            "test_accessed": False,
        }, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("COMPLEMENTARITY ANALYSIS COMPLETED")
    print("=" * 100)
    print("RESULTS:", OUT)
    print("Cached predictions reused.")
    print("No new neural network inference.")
    print("TEST datasets not accessed.")


if __name__ == "__main__":
    main()

