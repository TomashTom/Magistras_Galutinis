from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import run_anatomy_mix_inference as base


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
COMPLEMENTARITY = ROOT / "complementarity"
OUT = ROOT / "baseline_mix"

GROUPS = base.GROUPS
ZONES = ["Distal", "Proximal", "Shaft"]

WEIGHTED_THRESHOLDS = [0.40, 0.50, 0.60]

EPS = 1e-8


def get_combinations(group, members):

    combinations = []

    for size in range(2, len(members) + 1):

        for combination in itertools.combinations(
            members, size
        ):

            combinations.append(combination)

    # The small ALL group is exploratory.
    # Limit its search to selected combinations.

    if group == "ALL":

        selected = [
            ("A5_V5_Original", "A6_V5_Refined"),
            ("A5_V5_Original", "A7_V5_Refined_V2"),
            ("A6_V5_Refined", "A7_V5_Refined_V2"),
            (
                "A5_V5_Original",
                "A6_V5_Refined",
                "A7_V5_Refined_V2",
            ),
            (
                "A4_V4",
                "A5_V5_Original",
                "A6_V5_Refined",
                "A7_V5_Refined_V2",
            ),
            ("A1_V1", "A2_V2", "A3_V3"),
            tuple(members),
        ]

        combinations = [
            tuple(model for model in members if model in item)
            for item in selected
        ]

    return combinations


def make_methods(group, members, summary):

    methods = []

    combinations = get_combinations(group, members)

    for combination in combinations:

        tag = "+".join(
            model.split("_")[0]
            for model in combination
        )

        for method in [
            "Union",
            "Intersection",
            "Majority",
            "AvailableMajority",
            "AvailableIntersection",
            "MaxConfidence",
            "ConsensusSelection",
        ]:

            methods.append({
                "name": f"{method}__{tag}",
                "type": method,
                "models": combination,
                "threshold": None,
            })

        for method in [
            "Weighted",
            "ZoneWeighted",
            "ConfidenceWeighted",
        ]:

            for threshold in WEIGHTED_THRESHOLDS:

                methods.append({
                    "name": (
                        f"{method}_{threshold:.2f}"
                        f"__{tag}"
                    ),
                    "type": method,
                    "models": combination,
                    "threshold": threshold,
                })

    group_summary = summary[
        summary.group == group
    ]

    zone_selection = {}

    for zone in ZONES:

        index = group_summary[
            f"{zone}_iou"
        ].idxmax()

        zone_selection[zone] = (
            group_summary.loc[index, "model"]
        )

    methods.append({
        "name": "FixedZoneSelection",
        "type": "FixedZoneSelection",
        "models": tuple(
            dict.fromkeys(zone_selection.values())
        ),
        "zone_selection": zone_selection,
        "threshold": None,
    })

    return methods


def mask_iou(a, b):

    union = int((a | b).sum())

    if not union:
        return 0.0

    return float((a & b).sum() / union)


def consensus_mask(masks, confidence):

    active = np.flatnonzero(
        masks.reshape(len(masks), -1).any(axis=1)
    )

    if len(active) == 0:
        return np.zeros_like(masks[0])

    if len(active) == 1:
        return masks[active[0]].copy()

    scores = []

    for index in active:

        others = [
            other
            for other in active
            if other != index
        ]

        agreement = np.mean([
            mask_iou(
                masks[index],
                masks[other]
            )
            for other in others
        ])

        scores.append((
            float(agreement),
            float(confidence[index]),
            int(index),
        ))

    winner = max(scores)[2]

    return masks[winner].copy()


def weighted_mask(masks, weights, threshold):

    weights = np.asarray(
        weights,
        dtype=np.float32
    )

    if weights.sum() <= EPS:

        return np.zeros_like(masks[0])

    votes = np.zeros(
        masks.shape[1:],
        dtype=np.float32
    )

    for mask, weight in zip(
        masks, weights
    ):

        votes += mask * weight

    votes /= weights.sum()

    return votes >= threshold


def fuse(method, predictions, reliability):

    selected = list(method["models"])

    masks = np.stack([
        predictions[model]["masks"]
        for model in selected
    ]).astype(bool)

    confidence = np.stack([
        predictions[model]["class_confidence"]
        for model in selected
    ])

    result = np.zeros_like(masks[0])

    method_type = method["type"]

    for cls, zone in enumerate(ZONES):

        zone_masks = masks[:, cls]

        zone_confidence = confidence[:, cls]

        active = zone_masks.reshape(
            len(selected), -1
        ).any(axis=1)

        if method_type == "FixedZoneSelection":

            model = method[
                "zone_selection"
            ][zone]

            result[cls] = predictions[
                model
            ]["masks"][cls]

        elif method_type == "Union":

            result[cls] = zone_masks.any(axis=0)

        elif method_type == "Intersection":

            result[cls] = zone_masks.all(axis=0)

        elif method_type == "Majority":

            result[cls] = (
                zone_masks.sum(axis=0)
                > len(selected) / 2
            )

        elif method_type == "AvailableMajority":

            if active.any():

                available = zone_masks[active]

                result[cls] = (
                    available.sum(axis=0)
                    > len(available) / 2
                )

        elif method_type == "AvailableIntersection":

            if active.any():

                result[cls] = (
                    zone_masks[active].all(axis=0)
                )

        elif method_type == "MaxConfidence":

            if active.any():

                scores = np.where(
                    active,
                    zone_confidence,
                    -1
                )

                winner = int(np.argmax(scores))

                result[cls] = zone_masks[winner]

        elif method_type == "ConsensusSelection":

            result[cls] = consensus_mask(
                zone_masks,
                zone_confidence
            )

        elif method_type == "Weighted":

            weights = [
                reliability[model]["macro_iou"]
                for model in selected
            ]

            result[cls] = weighted_mask(
                zone_masks,
                weights,
                method["threshold"]
            )

        elif method_type == "ZoneWeighted":

            weights = [
                reliability[model][f"{zone}_iou"]
                for model in selected
            ]

            result[cls] = weighted_mask(
                zone_masks,
                weights,
                method["threshold"]
            )

        elif method_type == "ConfidenceWeighted":

            weights = [
                reliability[model][f"{zone}_iou"]
                * float(zone_confidence[index])
                for index, model in enumerate(selected)
            ]

            result[cls] = weighted_mask(
                zone_masks,
                weights,
                method["threshold"]
            )

        else:

            raise RuntimeError(
                f"Unknown method: {method_type}"
            )

    return result


def make_plot(summary, individual, group):

    subset = summary[
        summary.group == group
    ].sort_values(
        "macro_iou",
        ascending=False
    ).head(12)

    baseline = individual[
        individual.group == group
    ].macro_iou.max()

    labels = subset.model.tolist()

    values = (
        subset.macro_iou * 100
    ).tolist()

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.barh(
        labels[::-1],
        values[::-1],
        color="#4678A8"
    )

    ax.axvline(
        baseline * 100,
        color="#B44444",
        linestyle="--",
        label="Best individual model"
    )

    ax.set_xlabel("Macro IoU (%)")
    ax.set_title(f"Anatomy MIX - {group}")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / f"{group}_top_methods.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    print("=" * 100)
    print("ANATOMY MIX - BASELINE FUSION EXPERIMENTS")
    print("=" * 100)

    if not (INFERENCE / "_COMPLETED.json").is_file():

        raise RuntimeError(
            "Inference is incomplete."
        )

    if not (
        COMPLEMENTARITY / "_COMPLETED.json"
    ).is_file():

        raise RuntimeError(
            "Complementarity analysis is incomplete."
        )

    groups = base.load_manifests()

    individual = pd.read_csv(
        INFERENCE / "individual_model_summary.csv"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    method_records = []

    for group, members in GROUPS.items():

        print("\n" + "=" * 100)
        print("GROUP:", group)
        print("=" * 100)

        cases = groups[group]

        group_summary = individual[
            individual.group == group
        ]

        reliability = (
            group_summary
            .set_index("model")
            .to_dict("index")
        )

        methods = make_methods(
            group,
            members,
            individual
        )

        for method in methods:

            method_records.append({
                "group": group,
                "method": method["name"],
                "method_type": method["type"],
                "models": ";".join(method["models"]),
                "model_count": len(method["models"]),
                "threshold": method["threshold"],
                "zone_selection": json.dumps(
                    method.get("zone_selection", {})
                ),
            })

        print("Images:", len(cases))
        print("MIX configurations:", len(methods))

        start = time.perf_counter()

        for index, case in enumerate(
            cases.itertuples(index=False), 1
        ):

            image = base.read_image(
                case.image_path
            )

            height, width = image.shape[:2]

            gt = base.read_ground_truth(
                case.annotation_path,
                height,
                width
            )

            predictions = {}

            for model in members:

                predictions[model] = (
                    base.load_prediction(
                        base.get_cache_path(
                            model,
                            case.image_sha256
                        )
                    )
                )

                if predictions[model]["masks"].shape != gt.shape:

                    raise RuntimeError(
                        f"Invalid mask geometry: {model}"
                    )

            for method in methods:

                start_mix = time.perf_counter()

                fused = fuse(
                    method,
                    predictions,
                    reliability
                )

                fusion_ms = (
                    time.perf_counter() - start_mix
                ) * 1000

                overlap = base.zone_overlap(fused)

                model_ids = method["models"]

                inference_ms = sum(
                    float(predictions[model]["elapsed_ms"])
                    for model in model_ids
                )

                for cls, zone in enumerate(ZONES):

                    metrics = base.mask_metrics(
                        gt[cls],
                        fused[cls]
                    )

                    records.append({
                        "group": group,
                        "case_id": case.case_id,
                        "identity": case.identity,
                        "patient_known": case.patient_known,
                        "patients": case.patients,
                        "model": method["name"],
                        "method_type": method["type"],
                        "zone": zone,
                        "model_count": len(model_ids),
                        "zone_overlap": overlap,
                        "elapsed_ms": inference_ms,
                        "fusion_ms": fusion_ms,
                        **metrics,
                    })

            if index % 10 == 0 or index == len(cases):

                print(
                    "Cases:",
                    index,
                    "/",
                    len(cases),
                    flush=True
                )

        print(
            "Group processing seconds:",
            round(time.perf_counter() - start, 2)
        )

    detail = pd.DataFrame(records)

    methods_df = pd.DataFrame(method_records)

    if detail.duplicated([
        "group",
        "model",
        "case_id",
        "zone"
    ]).any():

        raise RuntimeError(
            "Duplicate MIX evaluation records"
        )

    expected_rows = sum(
        len(groups[group])
        * int((methods_df.group == group).sum())
        * 3
        for group in GROUPS
    )

    if len(detail) != expected_rows:

        raise RuntimeError(
            "Unexpected evaluation row count"
        )

    summary = base.summarize(detail)

    metadata = methods_df.rename(
        columns={"method": "model"}
    )

    summary = summary.merge(
        metadata,
        on=["group", "model"],
        validate="one_to_one"
    )

    timings = (
        detail.drop_duplicates([
            "group", "model", "case_id"
        ])
        .groupby(["group", "model"])
        .fusion_ms.mean()
        .rename("mean_fusion_ms")
        .reset_index()
    )

    summary = summary.merge(
        timings,
        on=["group", "model"]
    )

    baseline = (
        individual.groupby("group")
        .macro_iou.max()
        .rename("best_individual_iou")
        .reset_index()
    )

    summary = summary.merge(
        baseline,
        on="group"
    )

    summary["gain_vs_best"] = (
        summary.macro_iou
        - summary.best_individual_iou
    )

    summary = summary.sort_values(
        ["group", "macro_iou"],
        ascending=[True, False]
    )

    detail.to_csv(
        OUT / "mix_per_image_per_zone.csv",
        index=False,
        encoding="utf-8-sig"
    )

    methods_df.to_csv(
        OUT / "method_inventory.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUT / "mix_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    known = base.summarize(
        detail[detail.patient_known]
    )

    known.to_csv(
        OUT / "known_patient_sensitivity_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    best_by_type = summary.loc[
        summary.groupby([
            "group", "method_type"
        ]).macro_iou.idxmax()
    ]

    best_by_type.to_csv(
        OUT / "best_by_method_type.csv",
        index=False,
        encoding="utf-8-sig"
    )

    columns = [
        "model",
        "model_count",
        "macro_iou",
        "macro_dice",
        "Distal_iou",
        "Proximal_iou",
        "Shaft_iou",
        "zone_recall",
        "false_zone_rate",
        "gain_vs_best",
    ]

    print("\n" + "=" * 100)
    print("TOP 10 MIX CONFIGURATIONS")
    print("=" * 100)

    for group in GROUPS:

        table = (
            summary[summary.group == group]
            .head(10)[columns]
            .copy()
        )

        for col in columns[2:]:

            table[col] = (
                table[col] * 100
            ).round(2)

        print("\nGROUP:", group)

        print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("BEST CONFIGURATION BY METHOD TYPE")
    print("=" * 100)

    for group in GROUPS:

        subset = best_by_type[
            best_by_type.group == group
        ].sort_values(
            "macro_iou",
            ascending=False
        )

        table = subset[[
            "method_type",
            "model",
            "macro_iou",
            "gain_vs_best",
            "zone_recall",
            "false_zone_rate",
        ]].copy()

        for col in [
            "macro_iou",
            "gain_vs_best",
            "zone_recall",
            "false_zone_rate",
        ]:

            table[col] = (
                table[col] * 100
            ).round(2)

        print("\nGROUP:", group)
        print(table.to_string(index=False))

        make_plot(
            summary,
            individual,
            group
        )

    config = {
        "groups": GROUPS,
        "weighted_thresholds": WEIGHTED_THRESHOLDS,
        "weights_source": "same-group VALID IoU",
        "same_valid_selection_and_evaluation": True,
        "all_group_exploratory": True,
        "majority_ties": "background",
        "confidence_is_instance_confidence": True,
        "new_model_inference": False,
        "test_accessed": False,
    }

    (OUT / "experiment_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    (OUT / "_COMPLETED.json").write_text(
        json.dumps({
            "status": "COMPLETED",
            "configurations": len(methods_df),
            "evaluation_rows": len(detail),
            "test_accessed": False,
        }, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("ANATOMY MIX BASELINE EXPERIMENTS COMPLETED")
    print("=" * 100)

    print("Configurations:", len(methods_df))
    print("Evaluation rows:", len(detail))
    print("RESULTS:", OUT)
    print("Cached predictions reused.")
    print("No neural network retraining.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

