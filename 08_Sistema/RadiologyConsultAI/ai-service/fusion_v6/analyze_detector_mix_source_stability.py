import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = (
    EXP / "results/detector_mix_v1"
    / "anatomy_integration"
)

OUT = ROOT / "source_stability"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("DETECTOR MIX - SOURCE STABILITY")
print("=" * 90)

source_path = (
    EXP / "run_detector_mix_patient_bootstrap.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Efficient image-level matching cache"

assert marker in source

prefix = source.split(marker, 1)[0]

ns = {
    "__file__": str(source_path),
    "__name__": "source_stability"
}

exec(
    compile(
        prefix,
        str(source_path),
        "exec"
    ),
    ns
)

valid = ns["valid"].copy()

evaluate = ns["evaluate"]

load_predictions = ns["load_predictions"]

known_patient = ns["known_patient"]

valid["known_patient"] = known_patient

valid["source"] = (
    valid.source.fillna("UNKNOWN")
    .astype(str)
)

valid["label"] = valid.label.astype(int)

assert len(valid) == 154
assert valid.label.sum() == 46

METHODS = {
    "FULL_HYBRID":
        "A0_FULL_HYBRID",

    "FULL_PRE_ANATOMY":
        "A3_NO_POST_ANATOMY",

    "FULL_NO_ANATOMY":
        "A1_NO_ANATOMY",

    "FULL_RAW_CONFIDENCE":
        "A4_NO_BETA_CALIBRATION",

    "FAST_MIX":
        "A13_TWO_MODELS",

    "INDIVIDUAL_YOLO11":
        "A18_INDIVIDUAL_YOLO11s_V5_C"
}

predictions = {
    name: load_predictions(method)

    for name, method in METHODS.items()
}

source_summary = (
    valid.groupby("source")
    .agg(
        images=("sha256", "size"),
        positive=("label", "sum"),
        known_patient_images=(
            "known_patient", "sum"
        ),
        patient_groups=(
            "patient_group", "nunique"
        )
    )
    .reset_index()
)

source_summary["negative"] = (
    source_summary.images
    - source_summary.positive
)

source_summary["unknown_patient_images"] = (
    source_summary.images
    - source_summary.known_patient_images
)

source_summary.to_csv(
    OUT / "source_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSOURCE DISTRIBUTION")

print(
    source_summary.to_string(index=False)
)

print("\nSOURCE / PATIENT / CLASS DISTRIBUTION")

distribution = (
    valid.groupby([
        "source",
        "known_patient",
        "label"
    ])
    .size()
    .reset_index(name="images")
)

print(
    distribution.to_string(index=False)
)

distribution.to_csv(
    OUT / "source_patient_class_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Define descriptive evaluation populations.
# ==================================================

populations = {
    "ALL_IMAGES": valid,

    "KNOWN_PATIENTS": valid[
        valid.known_patient
    ],

    "UNKNOWN_PATIENTS": valid[
        ~valid.known_patient
    ]
}

for name, frame in valid.groupby("source"):

    populations[
        "SOURCE__" + name
    ] = frame

# Leave-one-source-out evaluation is descriptive.
# No model or calibrator is fitted here.

for name in valid.source.unique():

    populations[
        "EXCLUDE_SOURCE__" + name
    ] = valid[
        valid.source.ne(name)
    ]

records = []

for population, frame in populations.items():

    if frame.empty:
        continue

    positive = int(frame.label.sum())
    negative = len(frame) - positive

    if positive == 0:
        continue

    subset_sha = set(frame.sha256)

    for method, all_predictions in (
        predictions.items()
    ):

        subset = {
            digest: all_predictions[digest]

            for digest in sorted(subset_sha)
        }

        metrics = evaluate(subset)

        records.append({
            "population": population,

            "method": method,

            "images": len(frame),

            "positive": positive,
            "negative": negative,

            "patient_groups":
                frame.patient_group.nunique(),

            "known_patient_images":
                int(frame.known_patient.sum()),

            "positive_only_population":
                negative == 0,

            **metrics
        })

results = pd.DataFrame(records)

results.to_csv(
    OUT / "all_source_stability_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Matched anatomy comparisons.
# ==================================================

comparisons = []

for population, frame in results.groupby(
    "population"
):

    frame = frame.set_index("method")

    hybrid = frame.loc["FULL_HYBRID"]

    no_anatomy = frame.loc["FULL_NO_ANATOMY"]

    pre = frame.loc["FULL_PRE_ANATOMY"]

    comparisons.append({
        "population": population,

        "images": int(hybrid.images),

        "positive": int(hybrid.positive),

        "negative": int(hybrid.negative),

        "hybrid_mAP50_95":
            hybrid.mAP50_95,

        "no_anatomy_mAP50_95":
            no_anatomy.mAP50_95,

        "pre_anatomy_mAP50_95":
            pre.mAP50_95,

        "anatomy_gain_pp":
            100 * (
                hybrid.mAP50_95
                - no_anatomy.mAP50_95
            ),

        "post_anatomy_gain_pp":
            100 * (
                hybrid.mAP50_95
                - pre.mAP50_95
            ),

        "top1_iou_gain_pp":
            100 * (
                hybrid.mean_top1_iou
                - no_anatomy.mean_top1_iou
            )
    })

comparison = pd.DataFrame(
    comparisons
)

comparison.to_csv(
    OUT / "anatomy_source_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nANATOMY BENEFIT BY SOURCE")

print(
    comparison.round(5)
    .to_string(index=False)
)

print("\nMAP50-95 BY POPULATION AND METHOD")

print(
    results.pivot(
        index="population",
        columns="method",
        values="mAP50_95"
    ).round(5).to_string()
)

# ==================================================
# Per-image localization analysis
# ==================================================

cases = pd.read_csv(
    ROOT / "ablation_analysis"
    / "all_ablation_case_metrics.csv"
)

cases = cases[
    cases.method.isin(METHODS.values())
].copy()

cases = cases.merge(
    valid[[
        "sha256",
        "source",
        "known_patient"
    ]],
    on="sha256",
    validate="many_to_one"
)

positive = cases[
    cases.label == 1
].copy()

wide = positive.pivot(
    index=[
        "sha256",
        "source",
        "known_patient"
    ],

    columns="method",

    values="top1_iou"
).reset_index()

wide["anatomy_delta_iou"] = (
    wide[METHODS["FULL_HYBRID"]]
    - wide[METHODS["FULL_NO_ANATOMY"]]
)

wide["post_anatomy_delta_iou"] = (
    wide[METHODS["FULL_HYBRID"]]
    - wide[METHODS["FULL_PRE_ANATOMY"]]
)

wide["anatomy_effect"] = np.select(
    [
        wide.anatomy_delta_iou > 1e-8,
        wide.anatomy_delta_iou < -1e-8
    ],
    [
        "IMPROVED",
        "WORSE"
    ],
    default="UNCHANGED"
)

wide.to_csv(
    OUT / "positive_case_source_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

case_summary = (
    wide.groupby([
        "source",
        "known_patient",
        "anatomy_effect"
    ])
    .size()
    .reset_index(name="images")
)

print("\nANATOMY TOP1 EFFECT BY SOURCE")

print(
    case_summary.to_string(index=False)
)

print("\nANATOMY TOP1 EFFECT - TOTAL")

print(
    wide.anatomy_effect.value_counts()
    .to_string()
)

report = {
    "status": "SOURCE_STABILITY_COMPLETE",

    "images": len(valid),

    "positive": int(valid.label.sum()),

    "sources": valid.source.nunique(),

    "methods": len(METHODS),

    "populations_evaluated":
        results.population.nunique(),

    "known_patient_positive":
        int(
            valid.loc[
                valid.known_patient,
                "label"
            ].sum()
        ),

    "unknown_patient_positive":
        int(
            valid.loc[
                ~valid.known_patient,
                "label"
            ].sum()
        ),

    "anatomy_top1_improved":
        int(
            wide.anatomy_effect.eq(
                "IMPROVED"
            ).sum()
        ),

    "anatomy_top1_unchanged":
        int(
            wide.anatomy_effect.eq(
                "UNCHANGED"
            ).sum()
        ),

    "anatomy_top1_worse":
        int(
            wide.anatomy_effect.eq(
                "WORSE"
            ).sum()
        ),

    "source_analysis_descriptive": True,

    "calibrators_refitted": False,

    "configuration_parameters_retuned": False,

    "test_images_used": False,

    "new_gpu_inference": False,

    "new_training": False
}

(OUT / "source_stability_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

