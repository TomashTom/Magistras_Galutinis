from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import run_anatomy_mix_inference as base
import run_anatomy_mix_baselines as baseline


EXP = Path(__file__).resolve().parent
ROOT = EXP / "results/anatomy_mix_v1"

INFERENCE = ROOT / "inference"
BASELINE = ROOT / "baseline_mix"
OUT = ROOT / "adaptive_mix_v1"

ZONES = ["Distal", "Proximal", "Shaft"]

A4 = "A4_V4"
A5 = "A5_V5_Original"
A6 = "A6_V5_Refined"
A7 = "A7_V5_Refined_V2"

PRIMARY = A7

TRIPLE = (A5, A6, A7)
QUAD = (A4, A5, A6, A7)

GROUP_MODELS = {
    "ALL": [TRIPLE, QUAD],
    "MODERN": [TRIPLE, QUAD],
    "V5": [TRIPLE],
}

EPS = 1e-8


def short_name(models):

    return "+".join(
        model.split("_")[0]
        for model in models
    )


def add_config(
    configs,
    models,
    family,
    gate="none",
    solo_conf=0.0,
    agreement_weight=0.0,
    threshold=0.50,
    adaptive=False,
    conflict=False,
    rescue_agreement=0.0,
):

    config = {
        "models": tuple(models),
        "family": family,
        "gate": gate,
        "solo_conf": float(solo_conf),
        "agreement_weight": float(agreement_weight),
        "threshold": float(threshold),
        "adaptive": bool(adaptive),
        "conflict": bool(conflict),
        "rescue_agreement": float(rescue_agreement),
    }

    config["name"] = (
        f"{family}"
        f"__G-{gate}"
        f"__C{solo_conf:.2f}"
        f"__A{agreement_weight:.2f}"
        f"__T{threshold:.2f}"
        f"__D{int(adaptive)}"
        f"__X{int(conflict)}"
        f"__R{rescue_agreement:.2f}"
        f"__{short_name(models)}"
    )

    configs.append(config)


def make_configs(model_sets):

    configs = []

    for models in model_sets:

        # Reference: reproduce the baseline MIX.

        add_config(
            configs,
            models,
            "Reference"
        )

        # A. Presence gate for singleton predictions.

        for confidence in [0.35, 0.50, 0.65, 0.80]:

            add_config(
                configs,
                models,
                "SoloConfidence",
                gate="solo",
                solo_conf=confidence,
            )

        # B. Preserve primary-model predictions.
        # Require stronger evidence for rescue predictions.

        for confidence in [0.35, 0.50, 0.65, 0.80]:

            add_config(
                configs,
                models,
                "PrimaryRescue",
                gate="primary",
                solo_conf=confidence,
            )

        # C. Agreement-weighted masks.

        for strength in [0.25, 0.50, 1.00]:

            for threshold in [0.45, 0.50, 0.55]:

                add_config(
                    configs,
                    models,
                    "AgreementWeighted",
                    agreement_weight=strength,
                    threshold=threshold,
                )

        # D. Adaptive voting threshold.

        for threshold in [0.45, 0.50, 0.55]:

            add_config(
                configs,
                models,
                "AdaptiveThreshold",
                threshold=threshold,
                adaptive=True,
            )

        # E. Combined configurations.

        for confidence, strength, threshold in (
            itertools.product(
                [0.35, 0.50, 0.65],
                [0.25, 0.50],
                [0.45, 0.50, 0.55],
            )
        ):

            add_config(
                configs,
                models,
                "Combined",
                gate="primary",
                solo_conf=confidence,
                agreement_weight=strength,
                threshold=threshold,
                adaptive=True,
            )

        # F. Rescue agreement.

        for confidence, agreement in itertools.product(
            [0.35, 0.50, 0.65],
            [0.20, 0.40, 0.60],
        ):

            add_config(
                configs,
                models,
                "RescueAgreement",
                gate="primary_agreement",
                solo_conf=confidence,
                rescue_agreement=agreement,
                agreement_weight=0.25,
                threshold=0.50,
                adaptive=True,
            )

        # G. Anatomical conflict resolution.

        for confidence in [0.0, 0.50, 0.65]:

            add_config(
                configs,
                models,
                "ConflictResolution",
                gate="primary" if confidence else "none",
                solo_conf=confidence,
                agreement_weight=0.25,
                threshold=0.50,
                adaptive=True,
                conflict=True,
            )

    names = [item["name"] for item in configs]

    if len(names) != len(set(names)):

        raise RuntimeError(
            "Duplicate configurations"
        )

    return configs


def mask_iou(a, b):

    union = int((a | b).sum())

    if not union:

        return 0.0

    return float((a & b).sum() / union)


def agreement_matrix(masks):

    n = len(masks)

    matrix = np.zeros(
        (n, n),
        dtype=np.float32
    )

    active = masks.reshape(
        n, -1
    ).any(axis=1)

    for i in range(n):

        if active[i]:

            matrix[i, i] = 1.0

    for i, j in itertools.combinations(
        range(n), 2
    ):

        if active[i] and active[j]:

            score = mask_iou(
                masks[i],
                masks[j]
            )

            matrix[i, j] = score
            matrix[j, i] = score

    return matrix, active


def build_zone_cache(predictions, models):

    result = {}

    for cls, zone in enumerate(ZONES):

        masks = np.stack([
            predictions[model]["masks"][cls]
            for model in models
        ]).astype(bool)

        confidence = np.asarray([
            predictions[model]["class_confidence"][cls]
            for model in models
        ], dtype=np.float32)

        agreement, active = agreement_matrix(
            masks
        )

        active_idx = np.flatnonzero(active)

        mean_agreement = np.zeros(
            len(models),
            dtype=np.float32
        )

        if len(active_idx) == 1:

            mean_agreement[active_idx[0]] = 1.0

        elif len(active_idx) > 1:

            for i in active_idx:

                others = [
                    j for j in active_idx
                    if j != i
                ]

                mean_agreement[i] = (
                    agreement[i, others].mean()
                )

        pair_values = [
            float(agreement[i, j])
            for i, j in itertools.combinations(
                active_idx, 2
            )
        ]

        result[zone] = {
            "masks": masks,
            "confidence": confidence,
            "agreement": agreement,
            "active": active,
            "mean_agreement": mean_agreement,
            "pair_agreement": (
                float(np.mean(pair_values))
                if pair_values
                else 1.0
            ),
        }

    return result


def accept_zone(config, zone_data, models):

    active = zone_data["active"]

    confidence = zone_data["confidence"]

    active_idx = np.flatnonzero(active)

    count = len(active_idx)

    if count == 0:

        return False

    gate = config["gate"]

    if gate == "none":

        return True

    if gate == "solo":

        if count > 1:

            return True

        return (
            confidence[active_idx[0]]
            >= config["solo_conf"]
        )

    primary_index = models.index(PRIMARY)

    if active[primary_index]:

        return True

    # A rescue is required because the primary
    # model has not detected this zone.

    if count == 1:

        return (
            confidence[active_idx[0]]
            >= config["solo_conf"]
        )

    if gate == "primary":

        return True

    if gate == "primary_agreement":

        agreement = zone_data["agreement"]

        best_agreement = max([
            float(agreement[i, j])
            for i, j in itertools.combinations(
                active_idx, 2
            )
        ])

        return (
            best_agreement
            >= config["rescue_agreement"]
        )

    raise RuntimeError(
        f"Unknown gate: {gate}"
    )


def resolve_conflicts(masks, scores):

    masks = masks.copy()

    overlap = masks.sum(axis=0) > 1

    if not overlap.any():

        return masks

    masked_scores = np.where(
        masks,
        scores,
        -1.0
    )

    winner = np.argmax(
        masked_scores,
        axis=0
    )

    for cls in range(3):

        masks[cls, overlap] = (
            winner[overlap] == cls
        )

    return masks


def fuse_adaptive(
    config,
    zone_cache,
    reliability,
):

    models = list(config["models"])

    sample = zone_cache[ZONES[0]]["masks"][0]

    fused = np.zeros(
        (3, *sample.shape),
        dtype=bool
    )

    scores = np.zeros(
        fused.shape,
        dtype=np.float32
    )

    decisions = []

    for cls, zone in enumerate(ZONES):

        data = zone_cache[zone]

        masks = data["masks"]

        active = data["active"]

        confidence = data["confidence"]

        agreement = data["mean_agreement"]

        accepted = accept_zone(
            config,
            data,
            models,
        )

        if not accepted:

            decisions.append({
                "zone": zone,
                "accepted": False,
                "active_models": int(active.sum()),
                "threshold": np.nan,
                "pair_agreement":
                    data["pair_agreement"],
            })

            continue

        weights = np.asarray([
            reliability[model][f"{zone}_iou"]
            * confidence[i]
            for i, model in enumerate(models)
        ], dtype=np.float32)

        strength = config["agreement_weight"]

        weights *= (
            (1.0 - strength)
            + strength * agreement
        )

        weights[~active] = 0

        total = float(weights.sum())

        # If agreement weighting removes every vote,
        # fall back to the original confidence weights.

        if total <= EPS:

            weights = np.asarray([
                reliability[model][f"{zone}_iou"]
                * confidence[i]
                for i, model in enumerate(models)
            ], dtype=np.float32)

            weights[~active] = 0

            total = float(weights.sum())

        if total <= EPS:

            decisions.append({
                "zone": zone,
                "accepted": False,
                "active_models": int(active.sum()),
                "threshold": np.nan,
                "pair_agreement":
                    data["pair_agreement"],
            })

            continue

        votes = np.zeros(
            sample.shape,
            dtype=np.float32
        )

        for mask, weight in zip(
            masks, weights
        ):

            votes += mask * weight

        votes /= total

        threshold = config["threshold"]

        if config["adaptive"]:

            # More disagreement requires stronger
            # pixel-level support.

            if active.sum() > 1:

                threshold += (
                    0.15
                    * (0.50 - data["pair_agreement"])
                )

                threshold = float(np.clip(
                    threshold,
                    0.35,
                    0.70
                ))

        fused[cls] = votes >= threshold

        # Pixel consensus multiplied by absolute
        # reliability/confidence evidence.
        #
        # This is NOT a calibrated probability.

        evidence = float(weights.max())

        scores[cls] = votes * evidence

        decisions.append({
            "zone": zone,
            "accepted": True,
            "active_models": int(active.sum()),
            "threshold": threshold,
            "pair_agreement":
                data["pair_agreement"],
        })

    if config["conflict"]:

        fused = resolve_conflicts(
            fused,
            scores
        )

    return fused, decisions


def add_gain(summary, individuals):

    reference = (
        individuals[
            individuals.model == PRIMARY
        ][["group", "macro_iou", "zone_recall",
           "false_zone_rate"]]
        .rename(columns={
            "macro_iou": "primary_iou",
            "zone_recall": "primary_recall",
            "false_zone_rate": "primary_false_zone",
        })
    )

    summary = summary.merge(
        reference,
        on="group",
        validate="many_to_one",
    )

    summary["gain_vs_primary"] = (
        summary.macro_iou
        - summary.primary_iou
    )

    summary["recall_gain"] = (
        summary.zone_recall
        - summary.primary_recall
    )

    summary["false_zone_change"] = (
        summary.false_zone_rate
        - summary.primary_false_zone
    )

    return summary


def make_pareto(summary):

    rows = []

    for group, subset in summary.groupby("group"):

        values = subset[[
            "macro_iou",
            "zone_recall",
            "false_zone_rate",
        ]].to_numpy(dtype=float)

        for i in range(len(values)):

            current = values[i]

            no_worse = (
                (values[:, 0] >= current[0] - EPS)
                & (values[:, 1] >= current[1] - EPS)
                & (values[:, 2] <= current[2] + EPS)
            )

            strictly_better = (
                (values[:, 0] > current[0] + EPS)
                | (values[:, 1] > current[1] + EPS)
                | (values[:, 2] < current[2] - EPS)
            )

            dominated = bool(
                (no_worse & strictly_better).any()
            )

            if not dominated:

                rows.append(
                    subset.iloc[i].to_dict()
                )

    return pd.DataFrame(rows)


def print_table(title, frame, limit=10):

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    if frame.empty:

        print("No matching configurations.")

        return

    for group, subset in frame.groupby(
        "group",
        sort=False
    ):

        table = (
            subset.sort_values(
                ["macro_iou", "false_zone_rate"],
                ascending=[False, True],
            )
            .head(limit)
            [[
                "family",
                "model",
                "macro_iou",
                "macro_dice",
                "zone_recall",
                "false_zone_rate",
                "missed_zones",
                "false_zones",
                "gain_vs_primary",
            ]]
            .copy()
        )

        for col in [
            "macro_iou",
            "macro_dice",
            "zone_recall",
            "false_zone_rate",
            "gain_vs_primary",
        ]:

            table[col] = (
                table[col] * 100
            ).round(2)

        print("\nGROUP:", group)

        print(table.to_string(index=False))


def create_figures(summary, individuals):

    for group, subset in summary.groupby("group"):

        primary = individuals[
            (individuals.group == group)
            & (individuals.model == PRIMARY)
        ].iloc[0]

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        ax.scatter(
            subset.false_zone_rate * 100,
            subset.macro_iou * 100,
            alpha=0.35,
            s=30,
            label="Adaptive configurations",
        )

        ax.scatter(
            primary.false_zone_rate * 100,
            primary.macro_iou * 100,
            marker="*",
            s=180,
            label="A7 individual",
        )

        ax.set_xlabel(
            "False anatomical zone rate (%)"
        )

        ax.set_ylabel("Macro IoU (%)")

        ax.set_title(
            f"Adaptive Anatomy MIX - {group}"
        )

        ax.grid(alpha=0.20)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUT / f"{group}_iou_false_zone_tradeoff.png",
            dpi=600,
            bbox_inches="tight",
        )

        plt.close(fig)


def main():

    print("=" * 100)
    print("ADAPTIVE ANATOMY MIX V1")
    print("=" * 100)

    if not (BASELINE / "_COMPLETED.json").is_file():

        raise RuntimeError(
            "Baseline experiments incomplete."
        )

    groups = base.load_manifests()

    individuals = pd.read_csv(
        INFERENCE / "individual_model_summary.csv"
    )

    old_mix = pd.read_csv(
        BASELINE / "mix_summary.csv"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    metadata = []

    for group, model_sets in GROUP_MODELS.items():

        print("\n" + "=" * 100)
        print("GROUP:", group)
        print("=" * 100)

        cases = groups[group]

        reliability = (
            individuals[
                individuals.group == group
            ]
            .set_index("model")
            .to_dict("index")
        )

        configurations = make_configs(
            model_sets
        )

        for config in configurations:

            metadata.append({
                "group": group,
                "model": config["name"],
                "family": config["family"],
                "models": ";".join(config["models"]),
                "model_count": len(config["models"]),
                "gate": config["gate"],
                "solo_conf": config["solo_conf"],
                "agreement_weight":
                    config["agreement_weight"],
                "threshold": config["threshold"],
                "adaptive": config["adaptive"],
                "conflict": config["conflict"],
                "rescue_agreement":
                    config["rescue_agreement"],
            })

        members = sorted(set(
            itertools.chain.from_iterable(
                model_sets
            )
        ))

        print("Images:", len(cases))

        print(
            "Configurations:",
            len(configurations)
        )

        start = time.perf_counter()

        for index, case in enumerate(
            cases.itertuples(index=False),
            1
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

            predictions = {
                model: base.load_prediction(
                    base.get_cache_path(
                        model,
                        case.image_sha256,
                    )
                )
                for model in members
            }

            for prediction in predictions.values():

                if prediction["masks"].shape != gt.shape:

                    raise RuntimeError(
                        "Mask geometry mismatch."
                    )

            zone_caches = {
                tuple(models): build_zone_cache(
                    predictions,
                    models
                )
                for models in model_sets
            }

            for config in configurations:

                start_fusion = time.perf_counter()

                fused, decisions = fuse_adaptive(
                    config,
                    zone_caches[config["models"]],
                    reliability,
                )

                fusion_ms = (
                    time.perf_counter()
                    - start_fusion
                ) * 1000

                elapsed_ms = sum(
                    float(
                        predictions[model]["elapsed_ms"]
                    )
                    for model in config["models"]
                )

                overlap = base.zone_overlap(fused)

                for cls, zone in enumerate(ZONES):

                    metrics = base.mask_metrics(
                        gt[cls],
                        fused[cls]
                    )

                    decision = decisions[cls]

                    records.append({
                        "group": group,
                        "model": config["name"],
                        "family": config["family"],
                        "case_id": case.case_id,
                        "identity": case.identity,
                        "patients": case.patients,
                        "patient_known":
                            case.patient_known,
                        "image_sha256":
                            case.image_sha256,
                        "zone": zone,
                        "accepted":
                            decision["accepted"],
                        "active_models":
                            decision["active_models"],
                        "effective_threshold":
                            decision["threshold"],
                        "pair_agreement":
                            decision["pair_agreement"],
                        "zone_overlap": overlap,
                        "elapsed_ms": elapsed_ms,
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
            "Processing seconds:",
            round(
                time.perf_counter() - start,
                2
            )
        )

    detail = pd.DataFrame(records)

    configs = pd.DataFrame(metadata)

    if detail.duplicated([
        "group",
        "model",
        "case_id",
        "zone",
    ]).any():

        raise RuntimeError(
            "Duplicate evaluation rows."
        )

    expected_rows = sum(
        len(groups[group])
        * int((configs.group == group).sum())
        * 3
        for group in GROUP_MODELS
    )

    if len(detail) != expected_rows:

        raise RuntimeError(
            "Evaluation row count mismatch."
        )

    summary = base.summarize(detail)

    summary = summary.merge(
        configs,
        on=["group", "model"],
        validate="one_to_one",
    )

    summary = add_gain(
        summary,
        individuals
    )

    # Reproduce the existing confidence-weighted
    # 0.50 baseline for both candidate model sets.

    reference_rows = []

    references = summary[
        summary.family == "Reference"
    ]

    for row in references.itertuples(index=False):

        models = tuple(row.models.split(";"))

        old_name = (
            "ConfidenceWeighted_0.50__"
            + short_name(models)
        )

        old = old_mix[
            (old_mix.group == row.group)
            & (old_mix.model == old_name)
        ]

        if len(old) != 1:

            raise RuntimeError(
                f"Missing baseline: {row.group} {old_name}"
            )

        old = old.iloc[0]

        difference = abs(
            row.macro_iou - old.macro_iou
        )

        recall_difference = abs(
            row.zone_recall - old.zone_recall
        )

        false_difference = abs(
            row.false_zone_rate - old.false_zone_rate
        )

        reference_rows.append({
            "group": row.group,
            "models": row.models,
            "baseline_iou": old.macro_iou,
            "reproduced_iou": row.macro_iou,
            "absolute_difference": difference,
            "recall_difference": recall_difference,
            "false_zone_difference": false_difference,
        })

        if max(
            difference,
            recall_difference,
            false_difference,
        ) > 1e-6:

            raise RuntimeError(
                "Baseline reproduction failed: "
                f"{row.group} {old_name}"
            )

    reference_audit = pd.DataFrame(
        reference_rows
    )

    print("\nREFERENCE BASELINE REPRODUCTION: PASSED")

    print(reference_audit.to_string(index=False))

    summary = summary.sort_values(
        ["group", "macro_iou"],
        ascending=[True, False]
    )

    # Configurations that do not increase the
    # false-zone rate compared with A7.

    conservative = summary[
        (
            summary.false_zone_rate
            <= summary.primary_false_zone + EPS
        )
        & (
            summary.macro_iou
            >= summary.primary_iou - EPS
        )
    ].copy()

    balanced = conservative[
        conservative.zone_recall
        >= conservative.primary_recall - EPS
    ].copy()

    pareto = make_pareto(summary)

    known = base.summarize(
        detail[detail.patient_known]
    )

    best_by_family = summary.loc[
        summary.groupby([
            "group",
            "family"
        ]).macro_iou.idxmax()
    ]

    outputs = {
        "adaptive_per_image_per_zone.csv": detail,
        "adaptive_summary.csv": summary,
        "configuration_inventory.csv": configs,
        "baseline_reproduction_audit.csv":
            reference_audit,
        "conservative_candidates.csv": conservative,
        "balanced_candidates.csv": balanced,
        "pareto_candidates.csv": pareto,
        "best_by_family.csv": best_by_family,
        "known_patient_sensitivity_analysis.csv":
            known,
    }

    for name, frame in outputs.items():

        frame.to_csv(
            OUT / name,
            index=False,
            encoding="utf-8-sig"
        )

    print_table(
        "TOP ADAPTIVE CONFIGURATIONS",
        summary,
        limit=10
    )

    print_table(
        "BEST CONFIGURATION BY FAMILY",
        best_by_family,
        limit=10
    )

    print_table(
        "BALANCED CANDIDATES - NO WORSE FALSE-ZONE RATE",
        balanced,
        limit=8
    )

    print_table(
        "PARETO CANDIDATES",
        pareto,
        limit=8
    )

    print("\n" + "=" * 100)
    print("BALANCED CONFIGURATION COUNTS")
    print("=" * 100)

    for group in GROUP_MODELS:

        print(
            group,
            "| Total:",
            int((summary.group == group).sum()),
            "| Conservative:",
            int((conservative.group == group).sum()),
            "| Balanced:",
            int((balanced.group == group).sum()),
            "| Pareto:",
            int((pareto.group == group).sum()),
        )

    create_figures(
        summary,
        individuals
    )

    experiment = {
        "primary_model": PRIMARY,
        "group_models": GROUP_MODELS,
        "confidence_is_calibrated_probability": False,
        "weights_source": "same-group VALID IoU",
        "same_valid_selection_and_evaluation": True,
        "exploratory_experiment": True,
        "new_inference": False,
        "retraining": False,
        "test_accessed": False,
    }

    (OUT / "experiment_config.json").write_text(
        json.dumps(
            experiment,
            indent=2
        ),
        encoding="utf-8"
    )

    (OUT / "_COMPLETED.json").write_text(
        json.dumps({
            "status": "COMPLETED",
            "configurations": len(configs),
            "evaluation_rows": len(detail),
            "baseline_reproduction": "PASSED",
            "test_accessed": False,
        }, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("ADAPTIVE ANATOMY MIX V1 COMPLETED")
    print("=" * 100)
    print("Configurations:", len(configs))
    print("Evaluation rows:", len(detail))
    print("RESULTS:", OUT)
    print("Cached predictions reused.")
    print("No model retraining.")
    print("TEST50, TEST212, TEST515 not accessed.")


if __name__ == "__main__":
    main()

