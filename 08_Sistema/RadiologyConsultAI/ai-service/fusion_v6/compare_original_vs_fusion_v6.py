from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = time.perf_counter()

P = Path("Magistras_Naujas_Nepriklausomas_Tyrimas")

OLD = Path(
    "results/MAGISTRINIO_TYRIMO_REZULTATAI_ATSISKAITYMUI/"
    "07_END_TO_END_GALUTINIS_TESTAS/lenteles/"
    "01_end_to_end_manual_212_v2_predictions.csv"
)

NEW = P / (
    "results/fusion_v6/final_test_evaluation/"
    "TEST1016/component_analysis/"
    "fusion_v6_test1016_components.csv"
)

OUT = P / "results/original_vs_fusion_v6/paired_test117"
FIG = OUT / "figures"

FIG.mkdir(parents=True, exist_ok=True)

CLASSES = ["No fracture", "Proximal", "Shaft", "Distal"]
ZONES = CLASSES[1:]

N_BOOT = 10000
SEED = 42

print("=" * 70)
print("FUSION V2 VS V6 - PAIRED STATISTICAL EVALUATION")
print("=" * 70)


# ============================================================
# 1. INPUT INTEGRITY
# ============================================================

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


before = {
    str(p): sha(p)
    for p in [OLD, NEW]
}

old = pd.read_csv(OLD, low_memory=False)
new = pd.read_csv(NEW, low_memory=False)

new = new[new["evaluation_subset"] == "TEST212"].copy()

assert len(old) == len(new) == 212


def binary(s):
    result = (
        s.astype(str).str.strip().str.lower()
        .map({
            "1": 1, "1.0": 1, "true": 1,
            "0": 0, "0.0": 0, "false": 0
        })
    )
    assert result.notna().all()
    return result.astype(int)


for df in [old, new]:

    df["sha256"] = (
        df["sha256"].astype(str)
        .str.strip().str.lower()
    )

    assert df["sha256"].is_unique

    df["gt_fracture"] = binary(df["gt_fracture"])


old["pred_binary"] = binary(old["dense_pred_fracture"])
new["pred_binary"] = binary(new["pred_fracture"])

old["probability"] = old["dense_probability"].astype(float)
new["probability"] = new["fracture_probability"].astype(float)

old["reference"] = old["gt_final_label"].astype(str).str.strip()

new["reference"] = np.where(
    new["gt_fracture"] == 0,
    "No fracture",
    new["gt_zone"].astype(str).str.strip()
)

old["prediction"] = old["pred_final_label"].astype(str).str.strip()
new["prediction"] = new["pred_final_class"].astype(str).str.strip()

for df in [old, new]:

    df["binary_correct"] = (
        df["gt_fracture"] == df["pred_binary"]
    )

    df["final_correct"] = (
        df["reference"] == df["prediction"]
    )

    assert df["probability"].between(0, 1).all()

assert old["binary_correct"].sum() == 177
assert new["binary_correct"].sum() == 173

assert old["final_correct"].sum() == 145
assert new["final_correct"].sum() == 164

print("[1/9] Original full-test results reproduced")


# ============================================================
# 2. MATCHED CASE REGISTRY
# ============================================================

paired = old.merge(
    new,
    on="sha256",
    suffixes=("_old", "_new"),
    validate="one_to_one"
)

assert len(paired) == 117

for col in ["gt_fracture", "reference", "source"]:

    assert (
        paired[f"{col}_old"] == paired[f"{col}_new"]
    ).all()

paired["reference"] = paired["reference_old"]
paired["source"] = paired["source_old"]
paired["gt_fracture"] = paired["gt_fracture_old"]

assert paired["gt_fracture"].sum() == 106

pid_old = paired["patient_id"].astype("string")
pid_new = paired["mura_patient_id"].astype("string")

both = pid_old.notna() & pid_new.notna()

assert (pid_old[both] == pid_new[both]).all()

pid = pid_old.combine_first(pid_new)

paired["known_patient"] = (
    pid.notna() & (pid.str.strip() != "").fillna(False)
)

paired["bootstrap_group"] = [
    f"{source}:{patient}"
    if known else f"IMAGE:{image_hash}"
    for source, patient, known, image_hash in zip(
        paired["source"],
        pid,
        paired["known_patient"],
        paired["sha256"]
    )
]

paired.to_csv(
    OUT / "paired_test117_cases.csv",
    index=False
)

print("[2/9] Matched references and patient groups: PASS")


# ============================================================
# 3. METRICS
# ============================================================

def ratio(a, b):
    return a / b if b else np.nan


def metrics(y, pred, prob, ref, final):

    y = np.asarray(y)
    pred = np.asarray(pred)
    prob = np.asarray(prob)
    ref = np.asarray(ref)
    final = np.asarray(final)

    tp = np.sum((y == 1) & (pred == 1))
    tn = np.sum((y == 0) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))

    sens = ratio(tp, tp + fn)
    spec = ratio(tn, tn + fp)

    positive = y == 1
    detected = positive & (pred == 1)

    correct_final = ref == final

    zone_returned = np.isin(final, ZONES) & positive

    result = {
        "accuracy": np.mean(y == pred),
        "sensitivity": sens,
        "specificity": spec,
        "precision": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (sens + spec) / 2,
        "roc_auc": (
            roc_auc_score(y, prob)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "pr_auc_ap": (
            average_precision_score(y, prob)
            if len(np.unique(y)) == 2 else np.nan
        ),
        "brier": np.mean((prob - y) ** 2),
        "final_accuracy": np.mean(correct_final),
        "positive_e2e_success": ratio(
            np.sum(correct_final & positive),
            np.sum(positive)
        ),
        "conditional_tp_zone_accuracy": ratio(
            np.sum(correct_final & detected),
            np.sum(detected)
        ),
        "positive_zone_coverage": ratio(
            np.sum(zone_returned),
            np.sum(positive)
        ),
        "zone_accuracy_when_returned": ratio(
            np.sum(correct_final & zone_returned),
            np.sum(zone_returned)
        )
    }

    recalls = []

    for label in CLASSES:

        mask = ref == label

        recall = ratio(
            np.sum(correct_final & mask),
            np.sum(mask)
        )

        result["recall_" + label.replace(" ", "_")] = recall

        recalls.append(recall)

    result["final_balanced_accuracy"] = (
        np.mean(recalls)
        if np.isfinite(recalls).all() else np.nan
    )

    return result


def paired_metrics(df, suffix):

    return metrics(
        df["gt_fracture"],
        df[f"pred_binary_{suffix}"],
        df[f"probability_{suffix}"],
        df["reference"],
        df[f"prediction_{suffix}"]
    )


m_old = paired_metrics(paired, "old")
m_new = paired_metrics(paired, "new")

summary = pd.DataFrame([
    {
        "metric": k,
        "Fusion_V2": m_old[k],
        "Fusion_V6": m_new[k],
        "difference_V6_minus_V2": m_new[k] - m_old[k]
    }
    for k in m_old
])

summary.to_csv(
    OUT / "paired_metrics.csv",
    index=False
)

print("[3/9] Diagnostic and final-class metrics calculated")


# ============================================================
# 4. EXACT MCNEMAR
# ============================================================

mcnemar_rows = []

for task, column in [
    ("Binary", "binary_correct"),
    ("Final_class", "final_correct")
]:

    for population, part in [
        ("SHARED117", paired),
        ("POSITIVE106", paired[paired["gt_fracture"] == 1])
    ]:

        a = part[f"{column}_old"].astype(bool)
        b = part[f"{column}_new"].astype(bool)

        both_correct = int((a & b).sum())
        rescue = int((~a & b).sum())
        regression = int((a & ~b).sum())
        both_wrong = int((~a & ~b).sum())

        discordant = rescue + regression

        p = (
            binomtest(
                rescue, discordant, 0.5,
                alternative="two-sided"
            ).pvalue
            if discordant else 1.0
        )

        mcnemar_rows.append({
            "task": task,
            "population": population,
            "n": len(part),
            "both_correct": both_correct,
            "rescue": rescue,
            "regression": regression,
            "both_wrong": both_wrong,
            "net_gain": rescue - regression,
            "p_exact_image_level": p
        })

mc = pd.DataFrame(mcnemar_rows)

mc.to_csv(
    OUT / "exact_mcnemar_and_rescue_regression.csv",
    index=False
)

print("[4/9] Exact McNemar tests complete")


# ============================================================
# 5. PAIRED GROUPED BOOTSTRAP
# ============================================================

rng = np.random.default_rng(SEED)

groups = [
    np.asarray(indices, dtype=int)
    for indices in paired.groupby(
        "bootstrap_group",
        sort=True
    ).indices.values()
]

n_groups = len(groups)

keys = list(m_old)

boot = np.full(
    (N_BOOT, len(keys)),
    np.nan
)

for i in range(N_BOOT):

    selected_groups = rng.integers(
        0, n_groups,
        size=n_groups
    )

    idx = np.concatenate([
        groups[j] for j in selected_groups
    ])

    part = paired.iloc[idx]

    a = paired_metrics(part, "old")
    b = paired_metrics(part, "new")

    boot[i] = [
        b[k] - a[k]
        for k in keys
    ]

rows = []

for j, k in enumerate(keys):

    values = boot[:, j]
    values = values[np.isfinite(values)]

    lo, hi = (
        np.percentile(values, [2.5, 97.5])
        if len(values) else (np.nan, np.nan)
    )

    rows.append({
        "metric": k,
        "difference": m_new[k] - m_old[k],
        "ci95_low": lo,
        "ci95_high": hi,
        "valid_iterations": len(values),
        "ci_excludes_zero": bool(lo > 0 or hi < 0)
    })

bs = pd.DataFrame(rows)

bs.to_csv(
    OUT / "paired_grouped_bootstrap.csv",
    index=False
)

np.savez_compressed(
    OUT / "bootstrap_differences.npz",
    metrics=np.asarray(keys),
    differences=boot
)

print("[5/9] Grouped bootstrap complete:", N_BOOT)


# ============================================================
# 6. ANATOMICAL ZONE DECOMPOSITION
# ============================================================

zone_rows = []

for zone in ZONES:

    part = paired[paired["reference"] == zone]

    for method, suffix in [
        ("Fusion_V2", "old"),
        ("Fusion_V6", "new")
    ]:

        detected = part[f"pred_binary_{suffix}"] == 1

        correct = part[f"prediction_{suffix}"] == zone

        returned = part[f"prediction_{suffix}"].isin(ZONES)

        zone_rows.append({
            "zone": zone,
            "method": method,
            "n": len(part),
            "detected": int(detected.sum()),
            "missed": int((~detected).sum()),
            "correct_final_zone": int(correct.sum()),
            "detected_wrong_zone": int(
                (detected & returned & ~correct).sum()
            ),
            "detected_without_zone": int(
                (detected & ~returned).sum()
            ),
            "sensitivity": detected.mean(),
            "end_to_end_recall": correct.mean(),
            "conditional_tp_zone_accuracy": ratio(
                (correct & detected).sum(),
                detected.sum()
            )
        })

zones = pd.DataFrame(zone_rows)

zones.to_csv(
    OUT / "paired_anatomical_zone_metrics.csv",
    index=False
)

print("[6/9] Anatomical error decomposition complete")


# ============================================================
# 7. SOURCE AND UNIQUE NEGATIVE ANALYSIS
# ============================================================

source_rows = []

for source, part in paired.groupby("source"):

    for method, suffix in [
        ("Fusion_V2", "old"),
        ("Fusion_V6", "new")
    ]:

        source_rows.append({
            "source": source,
            "method": method,
            "n": len(part),
            "positive": int(part["gt_fracture"].sum()),
            **paired_metrics(part, suffix)
        })

pd.DataFrame(source_rows).to_csv(
    OUT / "paired_source_metrics.csv",
    index=False
)

shared = set(paired["sha256"])

unique_rows = []

for method, df in [
    ("Fusion_V2", old),
    ("Fusion_V6", new)
]:

    part = df[~df["sha256"].isin(shared)]

    assert len(part) == 95
    assert part["gt_fracture"].sum() == 0

    unique_rows.append({
        "method": method,
        "n": len(part),
        "TN": int((part["pred_binary"] == 0).sum()),
        "FP": int((part["pred_binary"] == 1).sum()),
        "specificity": (part["pred_binary"] == 0).mean(),
        "paired_comparison": False
    })

pd.DataFrame(unique_rows).to_csv(
    OUT / "unique95_negative_results.csv",
    index=False
)

print("[7/9] Source and unique-negative analysis complete")


# ============================================================
# 8. SCIENTIFIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save(fig, name):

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


# Figure 1: Diagnostic and final system metrics.

selected = [
    "accuracy",
    "sensitivity",
    "f1",
    "final_accuracy",
    "positive_e2e_success",
    "conditional_tp_zone_accuracy"
]

labels = [
    "Binary accuracy",
    "Sensitivity",
    "F1",
    "Final accuracy",
    "Positive E2E",
    "Zone accuracy among TP"
]

x = np.arange(len(selected))

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    x - 0.19,
    [100 * m_old[k] for k in selected],
    width=0.38,
    label="Fusion V2",
    color="#64748B"
)

ax.bar(
    x + 0.19,
    [100 * m_new[k] for k in selected],
    width=0.38,
    label="Fusion V6",
    color="#2563EB"
)

ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 105)
ax.legend()
ax.set_title("Paired evaluation on 117 shared radiographs")

save(fig, "01_paired_performance")


# Figure 2: Paired bootstrap differences.

part = bs[bs["metric"].isin(selected)].copy()

fig, ax = plt.subplots(figsize=(9, 5))

for i, (_, row) in enumerate(part.iterrows()):

    ax.plot(
        [100 * row["ci95_low"], 100 * row["ci95_high"]],
        [i, i],
        color="#475569",
        linewidth=2
    )

    ax.scatter(
        100 * row["difference"], i,
        color="#2563EB",
        zorder=3
    )

ax.axvline(0, color="black", linestyle="--")
ax.set_yticks(range(len(part)), part["metric"])
ax.set_xlabel("Fusion V6 - Fusion V2 (percentage points)")
ax.set_title("Paired grouped bootstrap: 95% intervals")

save(fig, "02_paired_bootstrap")


# Figure 3: Rescue and regression.

part = mc[mc["population"] == "SHARED117"]

fig, ax = plt.subplots(figsize=(7, 4))

x = np.arange(len(part))

ax.bar(
    x - 0.18, part["rescue"],
    width=0.36, label="Rescue",
    color="#16A34A"
)

ax.bar(
    x + 0.18, part["regression"],
    width=0.36, label="Regression",
    color="#DC2626"
)

ax.set_xticks(x, ["Binary diagnosis", "Final class"])
ax.set_ylabel("Radiographs")
ax.legend()

save(fig, "03_rescue_regression")


# Figure 4: Per-zone end-to-end recall.

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(3)

for i, (method, color) in enumerate([
    ("Fusion_V2", "#64748B"),
    ("Fusion_V6", "#2563EB")
]):

    part = zones[
        zones["method"] == method
    ].set_index("zone").loc[ZONES]

    ax.bar(
        x + (i - 0.5) * 0.36,
        100 * part["end_to_end_recall"],
        width=0.36,
        label=method.replace("_", " "),
        color=color
    )

ax.set_xticks(x, ZONES)
ax.set_ylabel("End-to-end recall (%)")
ax.set_ylim(0, 105)
ax.legend()

save(fig, "04_anatomical_zone_recall")


# Figures 5-6: Final-class confusion matrices.
# Undetermined remains an explicit prediction category.

pred_labels = CLASSES + ["Undetermined"]

for method, suffix in [
    ("Fusion_V2", "old"),
    ("Fusion_V6", "new")
]:

    matrix = pd.crosstab(
        paired["reference"],
        paired[f"prediction_{suffix}"]
    ).reindex(
        index=CLASSES,
        columns=pred_labels,
        fill_value=0
    )

    assert matrix.to_numpy().sum() == 117

    matrix.to_csv(
        OUT / f"{method}_final_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.imshow(
        matrix.to_numpy(),
        cmap="Blues"
    )

    for i in range(len(CLASSES)):
        for j in range(len(pred_labels)):

            ax.text(
                j, i, matrix.iloc[i, j],
                ha="center", va="center"
            )

    ax.set_xticks(
        range(len(pred_labels)),
        pred_labels,
        rotation=25,
        ha="right"
    )

    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Reference")
    ax.set_title(method.replace("_", " ") + " - shared TEST117")

    save(fig, f"confusion_{method}")

print("[8/9] Scientific figures generated")


# ============================================================
# 9. FINAL REPORT
# ============================================================

after = {
    str(p): sha(p)
    for p in [OLD, NEW]
}

assert before == after

report = {
    "status": "PAIRED_COMPARISON_COMPLETE",
    "shared_images": len(paired),
    "positive_images": 106,
    "negative_images": 11,
    "known_patient_images": int(paired["known_patient"].sum()),
    "bootstrap_groups": n_groups,
    "bootstrap_iterations": N_BOOT,
    "unknown_patient_policy": "ONE_GROUP_PER_IMAGE",
    "mcnemar_patient_adjusted": False,
    "multiple_comparison_adjustment": False,
    "new_independent_test": False,
    "training_exposure_audit_completed": False,
    "new_inference": False,
    "new_training": False,
    "original_inputs_unchanged": True,
    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),
    "runtime_seconds": round(time.perf_counter() - START, 3)
}

(OUT / "paired_comparison_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[9/9] Original inputs unchanged: PASS")

print("\n[PAIRED METRICS]")
print(summary.round(5).to_string(index=False))

print("\n[MCNEMAR]")
print(mc.round(5).to_string(index=False))

print("\n[BOOTSTRAP - MAIN METRICS]")
print(
    bs[bs["metric"].isin(selected)]
    .round(5).to_string(index=False)
)

print("\n[ZONE RESULTS]")
print(
    zones[[
        "zone", "method", "n",
        "detected", "correct_final_zone",
        "detected_wrong_zone", "detected_without_zone"
    ]].to_string(index=False)
)

print("\n[FINAL REPORT]")
for k, v in report.items():
    print(f"{k}: {v}")

print("\nOutput:", OUT)

