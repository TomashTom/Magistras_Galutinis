from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

EXP = Path(__file__).resolve().parent

EVAL = EXP / "results/classification_v4_mixed/evaluation"

OUT = EXP / "results/classification_v4_mixed/final_report"

METRICS = EVAL / "V4_all_12_metrics_VALID_TEST.csv"
TEST_PROBS = EVAL / "test_all_probabilities.csv"
VAL_PROBS = EVAL / "val_all_probabilities.csv"

V4_SPLITS = EXP / "data/splits/classification_v4_mixed_80_10_10"

if OUT.exists():
    raise RuntimeError(
        "Ataskaitos katalogas jau egzistuoja. "
        "Kad neperrasytume rezultatu, sustabdyta: "
        + str(OUT)
    )

for path in [METRICS, TEST_PROBS, VAL_PROBS]:
    if not path.is_file():
        raise FileNotFoundError(path)

metrics = pd.read_csv(METRICS)
test = pd.read_csv(TEST_PROBS)
val = pd.read_csv(VAL_PROBS)

required_metrics = {
    "split", "model", "threshold",
    "accuracy", "sensitivity", "specificity",
    "precision", "f1", "roc_auc", "pr_auc",
    "tp", "tn", "fp", "fn"
}

if not required_metrics.issubset(metrics.columns):
    raise RuntimeError("Truksta metrikos stulpeliu.")

if len(metrics) != 24:
    raise RuntimeError("Tiketasi 24 metrikos eiluciu.")

if len(test) != 515 or len(val) != 523:
    raise RuntimeError("Netiketas VALID/TEST dydis.")

model_columns = [
    c for c in test.columns
    if c not in ("sha256", "class_id")
]

if len(model_columns) != 10:
    raise RuntimeError("Tiketasi 10 klasifikatoriu.")

if set(model_columns) != (
    set(val.columns) - {"sha256", "class_id"}
):
    raise RuntimeError("VALID/TEST modeliu stulpeliai skiriasi.")

if metrics.duplicated(["split", "model"]).any():
    raise RuntimeError("Pasikartojantys metrikos irasai.")

if set(metrics["split"]) != {"val", "test"}:
    raise RuntimeError("Netinkami vertinimo rinkiniai.")

for split_name, df, expected in [
    ("val", val, 523),
    ("test", test, 515)
]:
    if df["sha256"].duplicated().any():
        raise RuntimeError(f"{split_name}: SHA256 dublikatai.")

    if set(df["class_id"].astype(int)) != {0, 1}:
        raise RuntimeError(f"{split_name}: klasiu klaida.")

    manifest = pd.read_csv(
        V4_SPLITS / f"{split_name}.csv"
    )

    manifest_labels = {
        str(h): int(y)
        for h, y in zip(
            manifest["sha256"],
            manifest["class_id"]
        )
    }

    if set(df["sha256"]) != set(manifest_labels):
        raise RuntimeError(
            f"{split_name}: prognoziu SHA nesutampa su manifestu."
        )

    for h, y in zip(df["sha256"], df["class_id"]):
        if manifest_labels[str(h)] != int(y):
            raise RuntimeError(
                f"{split_name}: neteisinga tikroji klase."
            )

    if len(df) != expected:
        raise RuntimeError("Netinkamas vaizdu skaicius.")

    for model in model_columns:
        p = pd.to_numeric(df[model], errors="coerce")

        if not np.isfinite(p).all():
            raise RuntimeError(
                f"{split_name}/{model}: nebaigtines prognozes."
            )

        if ((p < 0) | (p > 1)).any():
            raise RuntimeError(
                f"{split_name}/{model}: tikimybe uz [0,1]."
            )

print("=" * 80)
print("V4 - GALUTINE KLASIFIKATORIU ATASKAITA")
print("=" * 80)

print("VALID:", len(val))
print("TEST:", len(test))
print("Klasifikatoriai:", len(model_columns))
print("Metodai su ansambliais:", metrics.model.nunique())

# Patikriname, ar is individualiu tikimybiu
# gaunamos metrikos sutampa su saugoma lentele.

for split_name, df in [("val", val), ("test", test)]:
    y = df["class_id"].to_numpy(dtype=int)

    for model in model_columns:
        row = metrics[
            (metrics["split"] == split_name)
            & (metrics["model"] == model)
        ]

        if len(row) != 1:
            raise RuntimeError(
                f"Nerasta metrika: {split_name}/{model}"
            )

        row = row.iloc[0]

        p = df[model].to_numpy(dtype=float)
        threshold = float(row["threshold"])
        pred = (p >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        expected_counts = [
            int(row["tn"]), int(row["fp"]),
            int(row["fn"]), int(row["tp"])
        ]

        if [tn, fp, fn, tp] != expected_counts:
            raise RuntimeError(
                f"Nesutampa klaidu matrica: "
                f"{split_name}/{model}"
            )

        auc = roc_auc_score(y, p)

        if abs(auc - float(row["roc_auc"])) > 1e-5:
            raise RuntimeError(
                f"Nesutampa ROC-AUC: {split_name}/{model}"
            )

print("Individualiu prognoziu patikra: SEK MINGA")

# Modelius pasirenkame TIK pagal VALID F1.
# TEST rezultatu nenaudojame atrankai.

valid_models = metrics[
    (metrics["split"] == "val")
    & (metrics["model"].isin(model_columns))
].copy()

valid_models = valid_models.sort_values(
    ["f1", "roc_auc", "model"],
    ascending=[False, False, True]
)

selected_models = valid_models["model"].head(3).tolist()
best_model = selected_models[0]

print("\nPagal VALID F1 atrinkti modeliai:")
for name in selected_models:
    row = valid_models[
        valid_models["model"] == name
    ].iloc[0]

    print(
        f"{name}: VALID F1={row['f1']:.4f}, "
        f"ROC-AUC={row['roc_auc']:.4f}"
    )

OUT.mkdir(parents=True, exist_ok=False)

# 1. Visu 12 metodu lentele.

comparison = metrics[
    [
        "split", "model", "threshold",
        "accuracy", "sensitivity", "specificity",
        "precision", "f1", "roc_auc", "pr_auc",
        "tp", "tn", "fp", "fn"
    ]
].copy()

comparison = comparison.sort_values(
    ["split", "model"]
)

comparison.to_csv(
    OUT / "V4_classification_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Bendras TEST palyginimas.

test_metrics = metrics[
    metrics["split"] == "test"
].copy()

test_metrics = test_metrics.sort_values(
    "accuracy",
    ascending=True
)

fig, ax = plt.subplots(figsize=(11, 6.5))

y_pos = np.arange(len(test_metrics))
height = 0.24

for offset, key, label in [
    (-height, "accuracy", "Accuracy"),
    (0, "f1", "F1"),
    (height, "roc_auc", "ROC-AUC")
]:
    ax.barh(
        y_pos + offset,
        test_metrics[key],
        height=height,
        label=label
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(test_metrics["model"])
ax.set_xlim(0.85, 1.0)
ax.set_xlabel("Metric value")
ax.set_title("V4 classification performance on TEST515")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "V4_TEST_models_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# 3. ROC kreives.

fig, ax = plt.subplots(figsize=(7.5, 6.5))

y_true = test["class_id"].to_numpy(dtype=int)

for model in selected_models:
    probability = test[model].to_numpy(dtype=float)

    fpr, tpr, _ = roc_curve(
        y_true, probability
    )

    auc = roc_auc_score(
        y_true, probability
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model} (AUC={auc:.4f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Random classifier"
)

ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("V4 ROC curves - TEST515")
ax.legend(loc="lower right")
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "V4_TEST_ROC_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# 4. Precision-Recall kreives.

fig, ax = plt.subplots(figsize=(7.5, 6.5))

for model in selected_models:
    probability = test[model].to_numpy(dtype=float)

    precision, recall, _ = precision_recall_curve(
        y_true, probability
    )

    ap = average_precision_score(
        y_true, probability
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{model} (AP={ap:.4f})"
    )

baseline = y_true.mean()

ax.axhline(
    baseline,
    linestyle="--",
    linewidth=1,
    label=f"Prevalence={baseline:.3f}"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("V4 Precision-Recall curves - TEST515")
ax.legend(loc="lower left")
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "V4_TEST_PR_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# 5. Klaidu matrica modelio,
# kuris pasirinktas pagal VALID F1.

model_row = metrics[
    (metrics["split"] == "test")
    & (metrics["model"] == best_model)
].iloc[0]

cm = np.array([
    [int(model_row["tn"]), int(model_row["fp"])],
    [int(model_row["fn"]), int(model_row["tp"])]
])

fig, ax = plt.subplots(figsize=(6, 5.5))

im = ax.imshow(cm)

for i in range(2):
    for j in range(2):
        ax.text(
            j, i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=16,
            color="white" if cm[i, j] > cm.max()/2 else "black"
        )

ax.set_xticks([0, 1])
ax.set_xticklabels(["No fracture", "Fracture"])

ax.set_yticks([0, 1])
ax.set_yticklabels(["No fracture", "Fracture"])

ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title(
    f"{best_model} - TEST515 confusion matrix"
)

fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()

fig.savefig(
    OUT / "V4_TEST_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# 6. Tekstine suvestine.

best_test = model_row

best_accuracy = test_metrics.sort_values(
    "accuracy",
    ascending=False
).iloc[0]

best_roc = test_metrics.sort_values(
    "roc_auc",
    ascending=False
).iloc[0]

lines = [
    "V4 CLASSIFICATION - FINAL RESULTS",
    "=" * 65,
    "",
    "Evaluation dataset: TEST515",
    "TEST samples: 515",
    "Validation samples: 523",
    "Individual classifiers: 10",
    "Methods including ensembles: 12",
    "",
    "MODEL SELECTION",
    "Selection performed using VALID F1, not TEST.",
    f"Selected model: {best_model}",
    f"Selected three: {', '.join(selected_models)}",
    "",
    "SELECTED MODEL - TEST RESULTS",
    f"Accuracy: {best_test['accuracy']:.4f}",
    f"Sensitivity: {best_test['sensitivity']:.4f}",
    f"Specificity: {best_test['specificity']:.4f}",
    f"Precision: {best_test['precision']:.4f}",
    f"F1: {best_test['f1']:.4f}",
    f"ROC-AUC: {best_test['roc_auc']:.4f}",
    f"PR-AUC: {best_test['pr_auc']:.4f}",
    f"TP: {int(best_test['tp'])}",
    f"TN: {int(best_test['tn'])}",
    f"FP: {int(best_test['fp'])}",
    f"FN: {int(best_test['fn'])}",
    "",
    "DESCRIPTIVE TEST LEADERS",
    f"Highest accuracy: {best_accuracy['model']}",
    f"Highest ROC-AUC: {best_roc['model']}",
    "",
    "METHODOLOGICAL LIMITATIONS",
    "TEST515 is an internal repartitioned test set,",
    "not a newly collected external holdout.",
    "Earlier V3 exposure was recorded.",
    "Some historical patient identifiers are unknown.",
    "These limitations must be disclosed in the thesis.",
    "",
    "No model training was performed.",
    "Original V4 results were not modified.",
]

(OUT / "V4_classification_summary.txt").write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n" + "=" * 80)
print("V4 ATASKAITA SUGENERUOTA")
print("=" * 80)

print("Katalogas:", OUT)

for path in sorted(OUT.iterdir()):
    print(" -", path.name)

print("\nPagal VALID F1 pasirinktas:", best_model)
print(
    f"Jo TEST Accuracy: {best_test['accuracy']:.4f}"
)
print(
    f"Jo TEST F1: {best_test['f1']:.4f}"
)
print(
    f"Jo TEST ROC-AUC: {best_test['roc_auc']:.4f}"
)

print("\nGPU mokymas: NEPALEISTAS")
print("Originalus V4: NEPAKEISTAS")
