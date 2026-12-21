from pathlib import Path
import ast
import hashlib
import json
import time

import numpy as np
import pandas as pd

from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import f1_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = time.perf_counter()

P = Path("Magistras_Naujas_Nepriklausomas_Tyrimas")
R = P / "results/fusion_v6"
C = R / "final_test_evaluation/TEST1016/component_analysis"

OUT = C / "zone_final_comprehensive"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ZONES = ["Distal", "Proximal", "Shaft"]
CLASSES = ["No fracture"] + ZONES
UNCERTAIN = "Uncertain"

PRIMARY = "Z08_FULL_EQUAL"

N_BOOT = 10000
SEED = 20261216

rng = np.random.default_rng(SEED)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

print("=" * 70)
print("FINAL FUSION V6 - ANATOMICAL ZONE ANALYSIS")
print("=" * 70)


# ============================================================
# 1. ORIGINAL INPUT INTEGRITY
# ============================================================

def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def resolve(value):

    path = Path(str(value))

    if path.exists():
        return path

    path = P / path

    if path.exists():
        return path

    raise FileNotFoundError(value)


def boolean(value):

    s = str(value).strip().lower()

    if s in ["true", "1", "1.0"]:
        return True

    if s in ["false", "0", "0.0"]:
        return False

    raise ValueError(f"Invalid boolean: {value}")


paths = {
    "config":
        R / "final_component/fusion_v6_config.json",

    "lock":
        R / "final_component/fusion_v6_FROZEN.json",

    "runtime":
        P / "fusion_v6_final.py",

    "feature_functions":
        P / "build_final_zone_fusion_features.py",

    "decision_functions":
        P / "evaluate_final_fusion_v6_zones.py",

    "components":
        C / "fusion_v6_test1016_components.csv",

    "test515_manifest":
        R / "final_test_evaluation/TEST515/"
        "end_to_end_preparation/test515_end_to_end_manifest.csv",

    "test289_manifest":
        R / "final_test_evaluation/TEST_EXTENSION/"
        "TEST_EXTENSION289_preparation/"
        "TEST_EXTENSION289_preliminary_manifest.csv",

    "registry":
        R / "final_zone_evaluation/zone_method_registry.json",

    "valid_summary":
        R / "final_zone_evaluation/zone_method_summary.csv",

    "valid_features":
        R / "final_zone_features/predicted_bbox_zone_features.csv",

    "valid_predictions":
        R / "final_zone_evaluation/predicted_bbox_zone_predictions.csv",

    "valid_statistics":
        R / "final_zone_statistics/"
        "paired_grouped_bootstrap_differences.csv",

    "valid_intervals":
        R / "final_zone_statistics/"
        "grouped_bootstrap_confidence_intervals.csv",

    "valid_rescue":
        R / "final_zone_statistics/"
        "rescue_regression_analysis.csv",

    "previous_ablation":
        R / "ablation/component_ablation/zone_ablation.csv"
}

before = {
    key: sha(path)
    for key, path in paths.items()
}

assert before["lock"] == (
    "8f3071e3c20c5986842101ad81cd50c7d3102152d73abb6ad9c2adc6422937d1"
)

config = json.loads(
    paths["config"].read_text(encoding="utf-8-sig")
)

registry = json.loads(
    paths["registry"].read_text(encoding="utf-8-sig")
)

methods = {
    key: registry["methods"][key]
    for key in [
        "Z01_CENTER",
        "Z02_OVERLAP",
        "Z03_DISTANCE",
        "Z04_CAM_A_TOP1",
        "Z07_OVERLAP_CAM_ENERGY"
    ]
}

methods.update({
    "A01_OVERLAP_DISTANCE": [
        ["bbox_fraction", 0.5],
        ["distance_support", 0.5]
    ],

    "A02_OVERLAP_CAM": [
        ["bbox_fraction", 0.5],
        ["cam_a_top1_inside", 0.5]
    ],

    "A03_DISTANCE_CAM": [
        ["distance_support", 0.5],
        ["cam_a_top1_inside", 0.5]
    ],

    PRIMARY: registry["methods"][PRIMARY]
})

assert methods[PRIMARY] == (
    config["zone_fusion"]["definition"]
)

print("[1/10] Frozen configuration and inputs: PASS")


# ============================================================
# 2. LOAD ORIGINAL FUNCTIONS
# ============================================================

namespace = {
    "np": np,
    "Image": Image,
    "ZONES": ZONES,
    "UNCERTAIN": UNCERTAIN,
    "CAM_METHODS": ["CAM_A"],
    "MAP_METHODS": ["CAM_A"],
    "METHODS": methods
}

required = {
    "feature_functions": {
        "point_in_mask",
        "bbox_pixels",
        "geometry_features",
        "map_features",
        "zone_features"
    },

    "decision_functions": {
        "normalize",
        "score_columns",
        "evidence_vector",
        "predict_zone"
    }
}

for key, names in required.items():

    path = paths[key]

    tree = ast.parse(
        path.read_text(encoding="utf-8-sig")
    )

    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    assert {node.name for node in nodes} == names

    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(path),
            "exec"
        ),
        namespace
    )

zone_features = namespace["zone_features"]
predict_zone = namespace["predict_zone"]
evidence_vector = namespace["evidence_vector"]

print("[2/10] Original mathematical functions: PASS")


# ============================================================
# 3. TEST501 POPULATION
# ============================================================

base = pd.read_csv(
    paths["components"], low_memory=False
)

m515 = pd.read_csv(paths["test515_manifest"])
m289 = pd.read_csv(paths["test289_manifest"])

ids515 = set(m515["sha256"])
ids289 = set(m289["sha256"])

assert len(base) == 1016
assert base["sha256"].is_unique

test = base[
    ~base["sha256"].isin(ids515)
].copy()

test["dataset"] = np.where(
    test["sha256"].isin(ids289),
    "TEST289",
    "TEST212"
)

test["gt_fracture"] = (
    test["gt_fracture"].map(boolean)
)

test["pred_fracture"] = (
    test["pred_fracture"].map(boolean)
)

assert len(test) == 501
assert test["gt_fracture"].sum() == 169

assert test["gt_zone"].value_counts().to_dict() == {
    "No fracture": 332,
    "Distal": 91,
    "Proximal": 41,
    "Shaft": 37
}

def patient_group(row):

    known = str(
        row["patient_identity_known"]
    ).lower() in ["true", "1", "1.0"]

    group = row["patient_group"]

    if known and pd.notna(group):

        return (
            str(row["source"])
            + ":"
            + str(group)
        )

    mura = row.get("mura_patient_id")

    if pd.notna(mura) and str(mura).strip():

        return "MURA:" + str(mura)

    return "UNKNOWN_IMAGE:" + row["sha256"]


test["bootstrap_group"] = test.apply(
    patient_group, axis=1
)

print("[3/10] TEST501: 501 images / 169 fractures")


# ============================================================
# 4. ORIGINAL VALID REPRODUCTION
# ============================================================

valid = pd.read_csv(
    paths["valid_features"], low_memory=False
)

ref = pd.read_csv(
    paths["valid_predictions"], low_memory=False
)

ref = ref[ref["method"] == PRIMARY]

check = valid.merge(
    ref[[
        "sha256", "predicted_zone",
        "distal_score", "proximal_score", "shaft_score"
    ]],
    on="sha256",
    validate="one_to_one"
)

assert len(check) == 348

valid_mismatches = 0
valid_max_error = 0.0

for _, row in check.iterrows():

    zone, conf, margin, scores = predict_zone(
        row, PRIMARY
    )

    expected = row[[
        "distal_score",
        "proximal_score",
        "shaft_score"
    ]].to_numpy(dtype=float)

    valid_mismatches += int(
        zone != row["predicted_zone"]
    )

    valid_max_error = max(
        valid_max_error,
        float(np.max(np.abs(scores - expected)))
    )

assert valid_mismatches == 0
assert valid_max_error < 1e-8

print("[4/10] VALID reproduction: PASS")


# ============================================================
# 5. TEST FEATURE RECONSTRUCTION AND ABLATION
# ============================================================

feature_rows = []
prediction_rows = []
reproduction = []
cache_registry = []

evidence_names = [
    "bbox_fraction",
    "distance_support",
    "cam_a_top1_inside",
    "cam_a_global_energy",
    "center_inside"
]

for _, row in test.iterrows():

    json_path = resolve(row["json_path"])
    arrays_path = resolve(row["arrays_path"])

    json_hash = sha(json_path)
    arrays_hash = sha(arrays_path)

    payload = json.loads(
        json_path.read_text(encoding="utf-8-sig")
    )

    assert payload["sha256"] == row["sha256"]

    if payload.get("arrays_sha256"):
        assert payload["arrays_sha256"] == arrays_hash

    pred = payload["prediction"]

    assert boolean(pred["fractureDetected"]) == (
        row["pred_fracture"]
    )

    assert pred["zone_method"] == PRIMARY

    with np.load(
        arrays_path, allow_pickle=False
    ) as arrays:

        masks = arrays["anatomy_masks"].astype(bool)
        union = arrays["anatomy_union"].astype(bool)

        heatmap = arrays["gradcam_heatmap"]

    assert masks.shape[0] == 3
    assert masks.shape[1:] == union.shape

    assert np.array_equal(
        masks.any(axis=0), union
    )

    box = pred.get("bbox")
    points = pred.get("gradcam_points") or []

    if not pred.get("gradcam_available", True):
        heatmap = None

    distances = [
        distance_transform_edt(~mask)
        if mask.any()
        else None
        for mask in masks
    ]

    features = zone_features(
        box,
        masks,
        distances,
        union,
        {"CAM_A": points},
        {"CAM_A": heatmap}
    )

    zone, conf, margin, scores = predict_zone(
        features, PRIMARY
    )

    expected_scores = np.array([
        pred["zone_scores"][z]
        for z in ZONES
    ], dtype=float)

    score_error = float(
        np.max(np.abs(scores - expected_scores))
    )

    # Compare the raw Z08 decision with the original
    # internal anatomical evidence, not the gated output.
    expected_zone = pred["zone_evidence"]

    # Independently verify the final system output.
    expected_detected_zone = pred["detected_zone"]

    reconstructed_detected_zone = (
        zone if row["pred_fracture"] else None
    )

    assert reconstructed_detected_zone == expected_detected_zone, (
        f"Final detected_zone mismatch: {row['sha256']} | "
        f"{reconstructed_detected_zone} != {expected_detected_zone}"
    )

    reproduction.append({
        "sha256": row["sha256"],
        "dataset": row["dataset"],
        "expected_zone": expected_zone,
        "reconstructed_zone": zone,
        "zone_match": zone == expected_zone,
        "maximum_score_error": score_error,
        "confidence_error": abs(
            conf - float(pred["zone_confidence"])
        ),
        "margin_error": abs(
            margin - float(pred["zone_margin"])
        )
    })

    common = {
        "sha256": row["sha256"],
        "dataset": row["dataset"],
        "source": row["source"],
        "bootstrap_group": row["bootstrap_group"],
        "gt_zone": row["gt_zone"],
        "gt_fracture": row["gt_fracture"],
        "pred_fracture": row["pred_fracture"]
    }

    availability = {}

    for name in evidence_names:

        vector = evidence_vector(
            features, name
        )

        availability[name + "_available"] = bool(
            np.asarray(vector).sum() > 0
        )

    feature_rows.append({
        **common,
        **features,
        **availability
    })

    for method in methods:

        z, confidence, margin, scores = predict_zone(
            features, method
        )

        final_class = (
            z if row["pred_fracture"]
            else "No fracture"
        )

        prediction_rows.append({
            **common,
            "method": method,
            "predicted_zone": z,
            "zone_confidence": confidence,
            "zone_margin": margin,
            "distal_score": scores[0],
            "proximal_score": scores[1],
            "shaft_score": scores[2],
            "final_class": final_class,
            "zone_returned": z in ZONES,
            "zone_correct": z == row["gt_zone"],
            "end_to_end_correct":
                final_class == row["gt_zone"]
        })

    cache_registry.append({
        "sha256": row["sha256"],
        "json_path": str(json_path),
        "json_sha256": json_hash,
        "arrays_path": str(arrays_path),
        "arrays_sha256": arrays_hash
    })

repro = pd.DataFrame(reproduction)
features = pd.DataFrame(feature_rows)
predictions = pd.DataFrame(prediction_rows)

repro.to_csv(
    OUT / "test501_z08_reproduction.csv",
    index=False
)

assert len(repro) == 501

print(
    "[5/10] TEST reconstruction:",
    "zone mismatches =", int((~repro["zone_match"]).sum()),
    "| max score error =", repro["maximum_score_error"].max()
)

assert repro["zone_match"].all(), (
    "Original Z08 zone reproduction failed."
)

assert repro["maximum_score_error"].max() < 1e-6
assert repro["confidence_error"].max() < 1e-6
assert repro["margin_error"].max() < 1e-6

assert len(predictions) == 4509

features.to_csv(
    OUT / "test501_reconstructed_zone_features.csv",
    index=False
)

predictions.to_csv(
    OUT / "test501_all_zone_predictions.csv",
    index=False
)

pd.DataFrame(cache_registry).to_csv(
    OUT / "cache_integrity_registry.csv",
    index=False
)


# ============================================================
# 6. ZONE AND END-TO-END METRICS
# ============================================================

populations = {
    "TEST501": predictions,

    "TEST212": predictions[
        predictions["dataset"] == "TEST212"
    ],

    "TEST289": predictions[
        predictions["dataset"] == "TEST289"
    ]
}

summary = []
per_zone = []
fn_summary = []
confusion_rows = []
source_rows = []


def metrics(population, method, df):

    pos = df[df["gt_fracture"]]

    tp = pos[pos["pred_fracture"]]

    fn = pos[~pos["pred_fracture"]]

    returned = pos[pos["zone_returned"]]

    return {
        "population": population,
        "method": method,
        "images": len(df),
        "positive_images": len(pos),
        "true_positives": len(tp),
        "false_negatives": len(fn),

        "zone_accuracy":
            pos["zone_correct"].mean(),

        "zone_macro_f1":
            f1_score(
                pos["gt_zone"],
                pos["predicted_zone"],
                labels=ZONES,
                average="macro",
                zero_division=0
            ),

        "zone_macro_recall":
            np.mean([
                pos.loc[
                    pos["gt_zone"] == z,
                    "zone_correct"
                ].mean()
                for z in ZONES
                if (pos["gt_zone"] == z).any()
            ]),

        "zone_coverage":
            pos["zone_returned"].mean(),

        "accuracy_when_zone_returned":
            returned["zone_correct"].mean(),

        "conditional_tp_zone_accuracy":
            tp["zone_correct"].mean(),

        "positive_end_to_end_accuracy":
            pos["end_to_end_correct"].mean(),

        "four_class_accuracy":
            df["end_to_end_correct"].mean(),

        "four_class_macro_f1":
            f1_score(
                df["gt_zone"],
                df["final_class"],
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),

        "fn_zone_correct":
            int(fn["zone_correct"].sum()),

        "fn_zone_accuracy":
            fn["zone_correct"].mean()
    }


for population, data in populations.items():

    for method, df in data.groupby("method"):

        summary.append(
            metrics(population, method, df)
        )

        pos = df[df["gt_fracture"]]

        fn = pos[~pos["pred_fracture"]]

        fn_summary.append({
            "population": population,
            "method": method,
            "false_negatives": len(fn),
            "zone_correct": int(
                fn["zone_correct"].sum()
            ),
            "zone_accuracy": fn["zone_correct"].mean()
        })

        for z in ZONES:

            part = pos[pos["gt_zone"] == z]

            tp = part[part["pred_fracture"]]

            per_zone.append({
                "population": population,
                "method": method,
                "zone": z,
                "images": len(part),
                "zone_recall":
                    part["zone_correct"].mean(),
                "conditional_tp_accuracy":
                    tp["zone_correct"].mean(),
                "end_to_end_recall":
                    part["end_to_end_correct"].mean(),
                "coverage":
                    part["zone_returned"].mean()
            })

        labels = CLASSES + [UNCERTAIN]

        matrix = confusion_matrix(
            df["gt_zone"],
            df["final_class"],
            labels=labels
        )

        for i, gt in enumerate(labels):
            for j, predicted in enumerate(labels):

                confusion_rows.append({
                    "population": population,
                    "method": method,
                    "gt_class": gt,
                    "predicted_class": predicted,
                    "images": matrix[i, j]
                })

        for source, part in df.groupby("source"):

            if part["gt_fracture"].sum() == 0:
                continue

            result = metrics(
                population, method, part
            )

            result["source"] = source

            source_rows.append(result)

summary = pd.DataFrame(summary)
per_zone = pd.DataFrame(per_zone)
fn_summary = pd.DataFrame(fn_summary)
confusions = pd.DataFrame(confusion_rows)

summary.to_csv(
    OUT / "test_zone_method_summary.csv",
    index=False
)

per_zone.to_csv(
    OUT / "test_per_zone_metrics.csv",
    index=False
)

fn_summary.to_csv(
    OUT / "classifier_fn_zone_complementarity.csv",
    index=False
)

confusions.to_csv(
    OUT / "four_class_confusion_matrices.csv",
    index=False
)

pd.DataFrame(source_rows).to_csv(
    OUT / "source_specific_zone_metrics.csv",
    index=False
)

primary = summary[
    (summary["population"] == "TEST501")
    & (summary["method"] == PRIMARY)
].iloc[0]

assert primary["true_positives"] == 123
assert primary["false_negatives"] == 46

assert np.isclose(
    primary["positive_end_to_end_accuracy"],
    102 / 169
)

assert np.isclose(
    primary["four_class_accuracy"],
    319 / 501
)

print("[6/10] Original end-to-end metrics reproduced: PASS")


# ============================================================
# 7. PAIRED GROUPED BOOTSTRAP
# ============================================================

bootstrap_rows = []
rescue_rows = []

for population, data in populations.items():

    pos = data[data["gt_fracture"]]

    reference = pos[
        pos["method"] == PRIMARY
    ].sort_values("sha256")

    groups = reference[
        "bootstrap_group"
    ].to_numpy()

    unique, inverse = np.unique(
        groups, return_inverse=True
    )

    n_groups = len(unique)

    draws = rng.multinomial(
        n_groups,
        np.full(n_groups, 1 / n_groups),
        size=N_BOOT
    )

    W = draws[:, inverse]

    denominator = W.sum(axis=1)

    for method in methods:

        if method == PRIMARY:
            continue

        comparator = pos[
            pos["method"] == method
        ].sort_values("sha256")

        assert np.array_equal(
            reference["sha256"].to_numpy(),
            comparator["sha256"].to_numpy()
        )

        a = reference["zone_correct"].to_numpy(bool)
        b = comparator["zone_correct"].to_numpy(bool)

        rescue_rows.append({
            "population": population,
            "candidate": PRIMARY,
            "comparator": method,
            "images": len(a),
            "both_correct": int((a & b).sum()),
            "z08_rescue": int((a & ~b).sum()),
            "z08_regression": int((~a & b).sum()),
            "both_wrong": int((~a & ~b).sum())
        })

        for metric, column in [
            ("zone_accuracy", "zone_correct"),
            ("positive_end_to_end", "end_to_end_correct")
        ]:

            delta = (
                reference[column].to_numpy(float)
                - comparator[column].to_numpy(float)
            )

            estimates = (
                W @ delta
            ) / denominator

            low, high = np.quantile(
                estimates, [0.025, 0.975]
            )

            bootstrap_rows.append({
                "population": population,
                "candidate": PRIMARY,
                "comparator": method,
                "metric": metric,
                "images": len(delta),
                "bootstrap_groups": n_groups,
                "difference": delta.mean(),
                "ci95_low": low,
                "ci95_high": high,
                "ci_excludes_zero":
                    bool(low > 0 or high < 0),
                "iterations": N_BOOT
            })

bootstrap = pd.DataFrame(bootstrap_rows)
rescue = pd.DataFrame(rescue_rows)

bootstrap.to_csv(
    OUT / "paired_test_zone_bootstrap.csv",
    index=False
)

rescue.to_csv(
    OUT / "test_zone_rescue_regression.csv",
    index=False
)

print("[7/10] Paired bootstrap comparisons:", len(bootstrap))


# ============================================================
# 8. VALID CONSOLIDATION AND EVIDENCE ANALYSIS
# ============================================================

for key in [
    "valid_summary",
    "valid_statistics",
    "valid_intervals",
    "valid_rescue",
    "previous_ablation"
]:

    pd.read_csv(paths[key]).to_csv(
        OUT / (key + ".csv"),
        index=False
    )

valid_summary = pd.read_csv(
    paths["valid_summary"]
)

availability_rows = []

positive_features = features[
    features["gt_fracture"]
]

for dataset, df in [
    ("TEST501", positive_features),
    ("TEST212", positive_features[
        positive_features["dataset"] == "TEST212"
    ]),
    ("TEST289", positive_features[
        positive_features["dataset"] == "TEST289"
    ])
]:

    for name in evidence_names:

        values = df[name + "_available"]

        availability_rows.append({
            "population": dataset,
            "evidence": name,
            "images": len(df),
            "available": int(values.sum()),
            "unavailable": int((~values).sum()),
            "availability_rate": values.mean()
        })

availability = pd.DataFrame(availability_rows)

availability.to_csv(
    OUT / "zone_evidence_availability.csv",
    index=False
)

z08 = predictions[
    predictions["method"] == PRIMARY
].copy()

z08_positive = z08[z08["gt_fracture"]].copy()

z08_positive["margin_bin"] = pd.cut(
    z08_positive["zone_margin"],
    bins=[-1, 0.05, 0.10, 0.20, 0.50, 1.01]
)

confidence = z08_positive.groupby(
    "margin_bin", observed=True
).agg(
    images=("sha256", "size"),
    correct=("zone_correct", "sum"),
    accuracy=("zone_correct", "mean")
).reset_index()

confidence.to_csv(
    OUT / "zone_margin_reliability.csv",
    index=False
)

print("[8/10] VALID and evidence consolidation complete")


# ============================================================
# 9. SCIENTIFIC FIGURES
# ============================================================

def save(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIG / (name + ".png"),
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        FIG / (name + ".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)


# 01. VALID methods.

s = valid_summary[
    (valid_summary["mode"] == "PREDICTED_BBOX")
    & (valid_summary["evaluation_cohort"] == "FULL")
].sort_values("accuracy")

fig, ax = plt.subplots(figsize=(9, 6))

s.set_index("method")[[
    "accuracy", "macro_f1"
]].mul(100).plot.barh(ax=ax)

ax.set_xlabel("Performance (%)")
ax.set_title("Zone methods on FULL VALID")

save(fig, "01_valid_zone_methods")


# 02. Balanced and full VALID.

s = valid_summary[
    (valid_summary["mode"] == "PREDICTED_BBOX")
    & valid_summary["evaluation_cohort"].isin([
        "FULL", "BALANCED"
    ])
]

fig, ax = plt.subplots(figsize=(10, 6))

s.pivot(
    index="method",
    columns="evaluation_cohort",
    values="macro_f1"
).mul(100).plot.barh(ax=ax)

ax.set_xlabel("Macro F1 (%)")
ax.set_title("Full and balanced validation cohorts")

save(fig, "02_balanced_full_valid")


# 03. TEST501 ablation.

s = summary[
    summary["population"] == "TEST501"
].sort_values("zone_accuracy")

fig, ax = plt.subplots(figsize=(10, 6))

s.set_index("method")[[
    "zone_accuracy", "zone_macro_f1"
]].mul(100).plot.barh(ax=ax)

ax.set_xlabel("Performance (%)")
ax.set_title("Retrospective TEST501 zone ablation")

save(fig, "03_test501_zone_ablation")


# 04. Per-zone performance.

s = per_zone[
    (per_zone["population"] == "TEST501")
    & (per_zone["method"] == PRIMARY)
]

fig, ax = plt.subplots(figsize=(8, 5))

s.set_index("zone")[[
    "zone_recall",
    "conditional_tp_accuracy",
    "end_to_end_recall"
]].mul(100).plot.bar(ax=ax)

ax.set_ylabel("Accuracy / recall (%)")
ax.set_title("Z08 anatomical zone performance")
ax.tick_params(axis="x", rotation=0)

save(fig, "04_per_zone_performance")


# 05. Four-class confusion matrix.

labels = CLASSES + [UNCERTAIN]

matrix = confusion_matrix(
    z08["gt_zone"],
    z08["final_class"],
    labels=labels
)[:4, :]

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(matrix, cmap="Blues")

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        ax.text(
            j, i, str(matrix[i, j]),
            ha="center",
            va="center",
            color=(
                "white"
                if matrix[i, j] > matrix.max() / 2
                else "black"
            )
        )

ax.set_xticks(
    range(len(labels)),
    labels,
    rotation=25
)

ax.set_yticks(range(4), CLASSES)

ax.set_xlabel("Predicted class")
ax.set_ylabel("Reference class")
ax.set_title("Fusion V6 TEST501 confusion matrix")

fig.colorbar(im, ax=ax)

save(fig, "05_four_class_confusion_matrix")


# 06. Evaluation levels.

s = summary[summary["method"] == PRIMARY]

fig, ax = plt.subplots(figsize=(9, 5))

s.set_index("population")[[
    "zone_accuracy",
    "conditional_tp_zone_accuracy",
    "positive_end_to_end_accuracy",
    "four_class_accuracy"
]].mul(100).plot.bar(ax=ax)

ax.set_ylabel("Accuracy (%)")
ax.set_title("Zone and end-to-end evaluation levels")
ax.tick_params(axis="x", rotation=0)

save(fig, "06_evaluation_levels")


# 07. Bootstrap intervals.

s = bootstrap[
    (bootstrap["population"] == "TEST501")
    & (bootstrap["metric"] == "zone_accuracy")
]

fig, ax = plt.subplots(figsize=(10, 6))

y = np.arange(len(s))

ax.hlines(
    y,
    s["ci95_low"] * 100,
    s["ci95_high"] * 100
)

ax.scatter(s["difference"] * 100, y)
ax.axvline(0, linestyle="--")

ax.set_yticks(y, s["comparator"])
ax.set_xlabel("Z08 minus comparator (percentage points)")
ax.set_title("Paired grouped bootstrap intervals")

save(fig, "07_zone_bootstrap")


# 08. Positive error flow.

tp = z08_positive[
    z08_positive["pred_fracture"]
]

fn = z08_positive[
    ~z08_positive["pred_fracture"]
]

values = [
    int(tp["zone_correct"].sum()),
    int((~tp["zone_correct"]).sum()),
    int(fn["zone_correct"].sum()),
    int((~fn["zone_correct"]).sum())
]

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar([
    "TP / correct zone",
    "TP / wrong zone",
    "FN / correct zone",
    "FN / wrong zone"
], values)

ax.set_ylabel("Fracture images")
ax.set_title("Positive case error decomposition")
ax.tick_params(axis="x", rotation=15)

save(fig, "08_zone_error_decomposition")


# 09. Evidence availability.

s = availability[
    availability["population"] == "TEST501"
]

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(
    s["evidence"],
    s["availability_rate"] * 100
)

ax.set_xlabel("Nonzero evidence availability (%)")
ax.set_title("Anatomical zone evidence availability")

save(fig, "09_evidence_availability")


# 10. Source-specific results.

s = pd.DataFrame(source_rows)

s = s[
    (s["population"] == "TEST501")
    & (s["method"] == PRIMARY)
]

fig, ax = plt.subplots(figsize=(9, 5))

s.set_index("source")[[
    "zone_accuracy",
    "positive_end_to_end_accuracy"
]].mul(100).plot.barh(ax=ax)

ax.set_xlabel("Accuracy (%)")
ax.set_title("Source-specific anatomical zone results")

save(fig, "10_source_specific_zone")


# 11. Zone margin reliability.

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    confidence["margin_bin"].astype(str),
    (1 - confidence["accuracy"]) * 100
)

ax.set_xlabel("Zone score margin")
ax.set_ylabel("Zone error rate (%)")
ax.set_title("Zone margin and prediction errors")
ax.tick_params(axis="x", rotation=20)

save(fig, "11_zone_margin_reliability")


# 12. FN zone complementarity.

s = fn_summary[
    fn_summary["population"] == "TEST501"
].sort_values("zone_accuracy")

fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    s["method"],
    s["zone_accuracy"] * 100
)

ax.set_xlabel("Correct zone among classifier FN (%)")
ax.set_title("Anatomical zone complementarity in FN cases")

save(fig, "12_fn_zone_complementarity")


# 13. Rescue and regression.

s = rescue[
    rescue["population"] == "TEST501"
]

fig, ax = plt.subplots(figsize=(10, 6))

s.set_index("comparator")[[
    "z08_rescue",
    "z08_regression"
]].plot.barh(ax=ax)

ax.set_xlabel("Fracture images")
ax.set_title("Z08 rescue and regression analysis")

save(fig, "13_zone_rescue_regression")

print("[9/10] Scientific figures generated")


# ============================================================
# 10. FINAL INTEGRITY
# ============================================================

after = {
    key: sha(path)
    for key, path in paths.items()
}

assert before == after

for row in cache_registry:

    assert sha(
        Path(row["json_path"])
    ) == row["json_sha256"]

    assert sha(
        Path(row["arrays_path"])
    ) == row["arrays_sha256"]

pd.DataFrame([
    {
        "input": key,
        "path": str(path),
        "sha256_before": before[key],
        "sha256_after": after[key],
        "unchanged": before[key] == after[key]
    }
    for key, path in paths.items()
]).to_csv(
    OUT / "input_integrity_registry.csv",
    index=False
)

report = {
    "status": "FINAL_ZONE_COMPONENT_ANALYSIS_COMPLETE",
    "primary_method": PRIMARY,
    "test_images": len(test),
    "positive_images": int(test["gt_fracture"].sum()),
    "methods": len(methods),
    "predictions": len(predictions),
    "valid_reproduction_mismatches": valid_mismatches,
    "test_reproduction_mismatches": int(
        (~repro["zone_match"]).sum()
    ),
    "maximum_test_score_error": float(
        repro["maximum_score_error"].max()
    ),
    "bootstrap_iterations": N_BOOT,
    "bootstrap_comparisons": len(bootstrap),
    "confidence_intervals_adjusted": False,
    "retrospective_test_ablation": True,
    "test515_zone_accuracy_evaluated": False,
    "new_inference": False,
    "new_training": False,
    "new_optimization": False,
    "model_selection_changed": False,
    "original_inputs_unchanged": True,
    "prediction_caches_unchanged": True,
    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),
    "runtime_seconds": round(
        time.perf_counter() - START, 3
    )
}

(OUT / "final_zone_analysis_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[10/10] Original inputs and caches unchanged: PASS")

print("\n[TEST501 ZONE ABLATION]")

print(
    summary.loc[
        summary["population"] == "TEST501",
        [
            "method",
            "zone_accuracy",
            "zone_macro_f1",
            "conditional_tp_zone_accuracy",
            "positive_end_to_end_accuracy"
        ]
    ].round(4).to_string(index=False)
)

print("\n[Z08 PER-ZONE RESULTS]")

print(
    per_zone.loc[
        (per_zone["population"] == "TEST501")
        & (per_zone["method"] == PRIMARY),
        [
            "zone",
            "images",
            "zone_recall",
            "conditional_tp_accuracy",
            "end_to_end_recall"
        ]
    ].round(4).to_string(index=False)
)

print("\n[Z08 FALSE NEGATIVES]")

print(
    fn_summary.loc[
        fn_summary["method"] == PRIMARY
    ].round(4).to_string(index=False)
)

print("\n[FINAL REPORT]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)

