import ast
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.ndimage import distance_transform_edt
from sklearn.metrics import f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fusion_v6_final import FusionV6

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
BASE = FUSION / "ablation"
OUT = BASE / "pipeline_ablation"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 20261216
N_BOOT = 10000

ZONES = ["Distal", "Proximal", "Shaft"]

VARIANTS = {
    "A01": ("MIX_B", "MIX_FULL_HYBRID", "Z01_CENTER"),
    "A02": ("MIX_B", "MIX_FULL_HYBRID", "Z02_OVERLAP"),
    "A03": ("MIX_B", "MIX_FULL_HYBRID", "Z04_CAM_A_TOP1"),
    "A04": ("MIX_B", "MIX_FULL_HYBRID", "Z07_OVERLAP_CAM_ENERGY"),
    "A05": ("MIX_B", "MIX_FULL_HYBRID", "Z08_FULL_EQUAL"),
    "A06": ("MIX_G", "MIX_FULL_HYBRID", "Z08_FULL_EQUAL"),
    "A07": ("MIX_B", "MIX_FULL_NO_ANATOMY", "Z08_FULL_EQUAL"),
    "A08": ("MIX_B", "MIX_FAST", "Z08_FULL_EQUAL"),
    "A09": ("MIX_B", "MIX_FULL_RAW", "Z08_FULL_EQUAL"),
    "A10": ("MIX_B", "YOLOv8s_V5_C", "Z08_FULL_EQUAL")
}

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def entry(path):
    path = Path(path).resolve()
    return {
        "path": str(path),
        "sha256": sha256_file(path)
    }

def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path

def verify_file(path, digest):
    return verify({"path": path, "sha256": digest})

def boolean(series):
    return series.astype(str).str.lower().isin(
        ["true", "1", "1.0"]
    )

def save_table(name, frame):
    path = OUT / f"{name}.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return entry(path)

def max_iou(box, targets):
    if box is None or not len(targets):
        return 0.0

    a = np.asarray(box, dtype=float)
    b = np.asarray(targets, dtype=float).reshape(-1, 4)

    inter = np.maximum(
        np.minimum(a[2:], b[:, 2:])
        - np.maximum(a[:2], b[:, :2]),
        0
    ).prod(axis=1)

    union = (
        np.prod(a[2:] - a[:2])
        + (b[:, 2:] - b[:, :2]).prod(axis=1)
        - inter
    )

    return float(np.divide(
        inter, union,
        out=np.zeros_like(inter),
        where=union > 0
    ).max())

print("=" * 75)
print("FUSION V6 - COMPLETE PIPELINE ABLATION")
print("=" * 75)

# --------------------------------------------------
# Verify previous research.
# --------------------------------------------------

plan_path = BASE / "ablation_plan.json"
plan = read_json(plan_path)

assert plan["status"] == "FUSION_V6_ABLATION_PREPARED"

component_path = (
    BASE / "component_ablation"
    / "component_ablation_report.json"
)

component_report = read_json(component_path)

assert component_report["status"] == (
    "FUSION_V6_COMPONENT_ABLATION_COMPLETE"
)

for item in component_report["outputs"].values():
    verify(item)

acceptance = read_json(
    verify(plan["engineering_acceptance"])
)

verify(acceptance["component"])
config_path = verify(acceptance["configuration"])

assert acceptance["case_level_outcome_changes"] == 0

print("Previous research integrity: PASS")

# --------------------------------------------------
# Load original Fusion component.
# --------------------------------------------------

fusion = FusionV6(
    config_path=config_path,
    verify_hashes=True,
    load_models=False
)

functions = fusion.zone_functions

zone_report = read_json(
    verify(
        plan["research_registry"]["FINAL_ZONE_EVALUATION"]
    )
)

registry = read_json(
    verify(zone_report["method_registry"])
)

functions["METHODS"] = registry["methods"]

zone_features = functions["zone_features"]
predict_zone = functions["predict_zone"]

print("Original zone functions: PASS")

# --------------------------------------------------
# Load FULL348 reference data.
# --------------------------------------------------

feature_report = read_json(
    verify(
        plan["research_registry"]["FINAL_ZONE_FEATURES"]
    )
)

images = pd.read_csv(
    verify(feature_report["files"]["image_level_features"]),
    keep_default_na=False
)

cohort_report = read_json(
    verify(feature_report["cohort_report"])
)

lesions = pd.read_csv(
    verify(
        cohort_report["datasets"]["ALL_FRACTURE_ANNOTATIONS"]
    )
)

assert len(images) == 348
assert len(lesions) == 351
assert images.sha256.is_unique

gt_lookup = {
    digest: group[
        ["x1", "y1", "x2", "y2"]
    ].to_numpy(dtype=float)
    for digest, group in lesions.groupby("sha256")
}

prep = read_json(
    verify(plan["research_registry"]["VALIDATION_PREPARATION"])
)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(images.sha256) & set(protected.sha256)
)

print("Protected TEST separation: PASS")

# --------------------------------------------------
# Load cached inference registries.
# --------------------------------------------------

registries = {}

for component in ["detector", "anatomy", "gradcam"]:

    report = read_json(
        verify(
            plan["research_registry"][
                component.upper() + "_CACHE"
            ]
        )
    )

    frame = pd.read_csv(
        verify(report["prediction_manifest"]),
        keep_default_na=False
    )

    assert len(frame) == 348
    assert frame.sha256.is_unique
    assert set(frame.sha256) == set(images.sha256)

    registries[component] = frame.set_index("sha256")

    print(component.upper(), "CACHE: PASS")

# --------------------------------------------------
# Load historical Z08 results for control.
# --------------------------------------------------

reference = pd.read_csv(
    verify(
        zone_report["outputs"]["predicted_bbox_zone_predictions"]
    ),
    keep_default_na=False
)

reference = reference[
    reference.method.eq("Z08_FULL_EQUAL")
].set_index("sha256")

assert len(reference) == 348

# --------------------------------------------------
# Evaluate every pipeline variant.
# --------------------------------------------------

records = []

detector_methods = sorted({
    spec[1] for spec in VARIANTS.values()
})

for index, image in enumerate(
    images.itertuples(index=False), 1
):

    digest = image.sha256

    ar = registries["anatomy"].loc[digest]
    dr = registries["detector"].loc[digest]
    cr = registries["gradcam"].loc[digest]

    with np.load(
        verify_file(ar.mask_path, ar.mask_sha256),
        allow_pickle=False
    ) as archive:

        masks = archive["masks"].astype(bool)
        union = archive["union_mask"].astype(bool)

    distances = [
        distance_transform_edt(~mask)
        if mask.any() else None
        for mask in masks
    ]

    detector = read_json(
        verify_file(
            dr.prediction_path,
            dr.prediction_sha256
        )
    )

    cam = read_json(
        verify_file(
            cr.points_path,
            cr.points_sha256
        )
    )

    assert detector["sha256"] == digest
    assert cam["sha256"] == digest

    points = {
        "CAM_A": cam["methods"]["CAM_A"]["points"]
    }

    with np.load(
        verify_file(
            cr.heatmap_path,
            cr.heatmap_sha256
        ),
        allow_pickle=False
    ) as archive:

        heatmaps = {
            "CAM_A": archive["CAM_A"].copy()
        }

    # Compute zone features separately for each BBox.

    cache = {}

    for method in detector_methods:

        payload = (
            detector["fused"][method]
            if method in detector["fused"]
            else detector["individual"][method]
        )

        boxes = np.asarray(
            payload["boxes"],
            dtype=float
        ).reshape(-1, 4)

        scores = np.asarray(
            payload["scores"],
            dtype=float
        )

        assert len(boxes) == len(scores)

        box = None

        if len(boxes):
            order = np.argsort(-scores, kind="stable")
            box = boxes[order[0]]

        features = zone_features(
            box, masks, distances,
            union, points, heatmaps
        )

        overlap = max_iou(box, gt_lookup[digest])

        cache[method] = {
            "features": features,
            "iou": overlap
        }

    # Classifier choices use frozen decisions.

    for variant, (classifier, detector_method, zone_method) in (
        VARIANTS.items()
    ):

        classification = (
            image.cls_b_decision
            if classifier == "MIX_B"
            else image.cls_g_decision
        )

        detected = str(classification).lower() in [
            "true", "1", "1.0"
        ]

        payload = cache[detector_method]

        zone, confidence, margin, scores = predict_zone(
            payload["features"], zone_method
        )

        overlap = payload["iou"]
        hit50 = int(overlap >= 0.50)
        hit75 = int(overlap >= 0.75)
        correct_zone = int(zone == image.gt_zone)

        joint = int(hit50 and correct_zone)
        complete = int(detected and joint)

        records.append({
            "sha256": digest,
            "source": image.source,
            "cohort": image.cohort,
            "evaluation_group": image.evaluation_group,
            "selected_balanced": image.selected_balanced,
            "gt_zone": image.gt_zone,
            "variant": variant,
            "classifier": classifier,
            "detector": detector_method,
            "zone_method": zone_method,
            "diagnosis": int(detected),
            "localization_iou": overlap,
            "hit50": hit50,
            "hit75": hit75,
            "predicted_zone": zone,
            "zone_correct": correct_zone,
            "diagnosis_and_zone_correct":
                int(detected and correct_zone),
            "joint_hit50": joint,
            "complete_positive_success": complete
        })

        if variant == "A05":

            ref = reference.loc[digest]

            assert zone == ref.predicted_zone, digest

            assert abs(
                overlap - float(ref.localization_iou)
            ) < 1e-8, digest

    if index % 50 == 0 or index == 348:
        print(
            f"IMAGE {index}/348"
            f" | predictions={len(records)}",
            flush=True
        )

fusion.close()

results = pd.DataFrame(records)

assert len(results) == 348 * len(VARIANTS)

assert not results.duplicated([
    "sha256", "variant"
]).any()

control = results[results.variant.eq("A05")]

assert control.diagnosis.sum() == 312
assert control.hit50.sum() == 247
assert control.zone_correct.sum() == 299
assert control.joint_hit50.sum() == 238
assert control.complete_positive_success.sum() == 220

print("A05 reference control: PASS")

# --------------------------------------------------
# Evaluate positive cohorts.
# --------------------------------------------------

cohorts = {
    "FULL348": results,
    "BALANCED228": results[
        boolean(results.selected_balanced)
    ],
    "PRIMARY46": results[
        results.cohort.eq("PRIMARY")
    ],
    "EXTENDED186": results[
        results.cohort.eq("EXTENDED")
    ],
    "NEW_UNUSED116": results[
        results.cohort.eq("NEW_UNUSED")
    ],
    "NEW_SHAFT56": results[
        results.cohort.eq("NEW_UNUSED")
        & results.gt_zone.eq("Shaft")
    ],
    "NEW_PROXIMAL59": results[
        results.cohort.eq("NEW_UNUSED")
        & results.gt_zone.eq("Proximal")
    ]
}

summaries = []

for cohort, subset in cohorts.items():

    for variant, group in subset.groupby("variant"):

        present_zones = [
            z for z in ZONES
            if z in set(group.gt_zone)
        ]

        summaries.append({
            "cohort": cohort,
            "variant": variant,
            "images": len(group),
            "sensitivity": group.diagnosis.mean(),
            "mean_iou": group.localization_iou.mean(),
            "hit50": group.hit50.mean(),
            "hit75": group.hit75.mean(),
            "zone_accuracy": group.zone_correct.mean(),
            "zone_macro_f1": f1_score(
                group.gt_zone,
                group.predicted_zone,
                labels=present_zones,
                average="macro",
                zero_division=0
            ),
            "joint_hit50": group.joint_hit50.mean(),
            "complete_positive_success":
                group.complete_positive_success.mean()
        })

summary = pd.DataFrame(summaries)

for name in [
    "FULL348",
    "BALANCED228",
    "NEW_UNUSED116"
]:

    print("\nPIPELINE ABLATION -", name)

    print(
        summary[summary.cohort.eq(name)][[
            "variant",
            "sensitivity",
            "mean_iou",
            "hit50",
            "zone_accuracy",
            "complete_positive_success"
        ]].round(5).to_string(index=False)
    )

# --------------------------------------------------
# PRIMARY154 strict end-to-end comparison.
#
# For negatives, success requires correct diagnosis.
# For positives, diagnosis + IoU50 + correct zone.
# --------------------------------------------------

classifier_cases = pd.read_csv(
    verify(
        component_report["outputs"][
            "classifier_case_predictions"
        ]
    )
)

primary_records = []

for variant, (classifier, _, _) in VARIANTS.items():

    positive = results[
        results.variant.eq(variant)
        & results.cohort.eq("PRIMARY")
    ]

    negatives = classifier_cases[
        classifier_cases.method.eq(classifier)
        & classifier_cases.label.eq(0)
    ]

    assert len(positive) == 46
    assert len(negatives) == 108

    tn = int(negatives.prediction.eq(0).sum())
    tp = int(positive.diagnosis.sum())

    complete = int(
        positive.complete_positive_success.sum()
    )

    primary_records.append({
        "variant": variant,
        "tp": tp,
        "tn": tn,
        "fp": 108-tn,
        "fn": 46-tp,
        "binary_accuracy": (tp+tn)/154,
        "complete_positive_cases": complete,
        "strict_correct_cases": complete+tn,
        "strict_end_to_end_success":
            (complete+tn)/154
    })

primary_summary = pd.DataFrame(primary_records)

assert abs(
    primary_summary.loc[
        primary_summary.variant.eq("A05"),
        "strict_end_to_end_success"
    ].iloc[0] - 143/154
) < 1e-8

print("\nPRIMARY154 STRICT END-TO-END")

print(primary_summary.round(5).to_string(index=False))

# --------------------------------------------------
# Paired grouped bootstrap against standard A05.
# --------------------------------------------------

bootstrap_records = []

for cohort in [
    "FULL348",
    "BALANCED228",
    "NEW_UNUSED116"
]:

    subset = cohorts[cohort]

    baseline = subset[
        subset.variant.eq("A05")
    ].set_index("sha256")

    for variant in VARIANTS:

        if variant == "A05":
            continue

        alternative = subset[
            subset.variant.eq(variant)
        ].set_index("sha256")

        assert set(baseline.index) == set(alternative.index)

        alternative = alternative.loc[baseline.index]

        difference = (
            baseline.complete_positive_success
            - alternative.complete_positive_success
        )

        groups = pd.DataFrame({
            "group": baseline.evaluation_group,
            "difference": difference
        }).groupby("group").difference.agg(["sum", "size"])

        sums = groups["sum"].to_numpy()
        counts = groups["size"].to_numpy()

        rng = np.random.default_rng(SEED)

        indices = rng.integers(
            0, len(groups),
            size=(N_BOOT, len(groups))
        )

        distribution = (
            sums[indices].sum(axis=1)
            / counts[indices].sum(axis=1)
        )

        bootstrap_records.append({
            "cohort": cohort,
            "primary": "A05",
            "alternative": variant,
            "difference": float(difference.mean()),
            "ci95_lower":
                float(np.quantile(distribution, 0.025)),
            "ci95_upper":
                float(np.quantile(distribution, 0.975)),
            "a05_rescues": int((difference == 1).sum()),
            "a05_regressions": int((difference == -1).sum())
        })

bootstrap = pd.DataFrame(bootstrap_records)

print("\nPAIRED BOOTSTRAP - FULL348")

print(
    bootstrap[
        bootstrap.cohort.eq("FULL348")
    ].round(5).to_string(index=False)
)

# --------------------------------------------------
# Publication-quality comparison figure.
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ids = list(VARIANTS)
x = np.arange(len(ids))

for offset, name in [
    (-0.25, "FULL348"),
    (0.0, "BALANCED228"),
    (0.25, "NEW_UNUSED116")
]:

    values = summary[
        summary.cohort.eq(name)
    ].set_index("variant").loc[
        ids, "complete_positive_success"
    ]

    ax.bar(
        x + offset,
        values,
        width=0.25,
        label=name
    )

ax.set_xticks(x, ids)
ax.set_ylim(0, 1)
ax.set_ylabel("Complete positive success rate")
ax.set_title("Fusion V6 end-to-end ablation")
ax.grid(axis="y", alpha=0.2)
ax.legend()
fig.tight_layout()

figure_path = OUT / "pipeline_ablation.png"

fig.savefig(
    figure_path,
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# Save final artifacts.
# --------------------------------------------------

outputs = {
    "case_predictions": save_table(
        "pipeline_case_predictions", results
    ),
    "positive_cohort_summary": save_table(
        "pipeline_cohort_summary", summary
    ),
    "primary154_summary": save_table(
        "pipeline_primary154_summary", primary_summary
    ),
    "bootstrap_differences": save_table(
        "pipeline_bootstrap_differences", bootstrap
    ),
    "figure": entry(figure_path)
}

verify(acceptance["component"])
verify(acceptance["configuration"])

report = {
    "status": "FUSION_V6_PIPELINE_ABLATION_COMPLETE",
    "variants": len(VARIANTS),
    "primary_variant": "A05",
    "variant_definitions": VARIANTS,
    "positive_images": 348,
    "primary154_images": 154,
    "prediction_rows": len(results),
    "bootstrap_iterations": N_BOOT,
    "bootstrap_comparisons": len(bootstrap),
    "reference_control_passed": True,
    "zone_features_recomputed_for_alternative_boxes": True,
    "multiple_comparison_correction_applied": False,
    "new_model_training": False,
    "new_model_inference": False,
    "new_parameter_optimization": False,
    "protected_test_images_used": False,
    "fusion_component_frozen": False,
    "component_ablation_report": entry(component_path),
    "outputs": outputs,
    "runtime_seconds": time.perf_counter()-START
}

(OUT / "pipeline_ablation_report.json").write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({
    key: value
    for key, value in report.items()
    if not isinstance(value, dict)
}, indent=2))

print("\nRESULTS:", OUT)

