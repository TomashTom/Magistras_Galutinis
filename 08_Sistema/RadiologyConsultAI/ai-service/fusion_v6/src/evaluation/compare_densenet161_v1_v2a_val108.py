from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

# ==========================================
# 1. KATALOGAI
# ==========================================

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parent

if ROOT.name != "Magistras_v2":
    raise RuntimeError("Neteisingas pagrindinis projektas.")

if EXP.name != "Magistras_Naujas_Nepriklausomas_Tyrimas":
    raise RuntimeError("Neteisingas eksperimentas.")

MODEL_V1 = EXP / (
    "models/densenet161/"
    "mura_humerus_baseline_v1/best_model.pt"
)

MODEL_V2 = EXP / (
    "models/densenet161/"
    "mura_mendeley_consensus_v2a/best_model.pt"
)

VAL = EXP / (
    "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1/"
    "val.csv"
)

V1_VAL = EXP / (
    "data/splits/"
    "densenet161_new_baseline/val.csv"
)

V1_CONFIG = EXP / (
    "results/classification/"
    "mura_humerus_baseline_v1/run_config.json"
)

OUT = EXP / (
    "results/classification/"
    "densenet161_v1_vs_v2a_val108_v1"
)

MURA_ROOT = (
    ROOT / "data/raw/MURA-v1.1"
).resolve()

# ==========================================
# 2. PARAMETRAI
# ==========================================

SIZE = 320
BATCH = 8
THRESHOLD = 0.5
SEED = 20261003

torch.manual_seed(SEED)
np.random.seed(SEED)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "DejaVu Serif"
]

# ==========================================
# 3. SAUGUMO PATIKRA
# ==========================================

print("\n==========================================")
print("DENSENET161 V1 VS V2A - VALID108")
print("==========================================")

for path in [MODEL_V1, MODEL_V2, VAL, V1_VAL]:
    if not path.is_file():
        raise FileNotFoundError(path)

if OUT.exists():
    raise FileExistsError(
        f"Rezultatai jau egzistuoja: {OUT}"
    )

if not OUT.resolve().is_relative_to(EXP.resolve()):
    raise RuntimeError("Draudziama rasyti uz EXP.")

val = pd.read_csv(
    VAL,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

v1_val = pd.read_csv(
    V1_VAL,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

if len(val) != 108 or len(v1_val) != 108:
    raise RuntimeError("VALID imties dydis neteisingas.")

for table in [val, v1_val]:
    table["sha256"] = (
        table["sha256"].str.strip().str.lower()
    )

if set(val["sha256"]) != set(v1_val["sha256"]):
    raise RuntimeError(
        "V1 ir V2a VALID imtys nesutampa."
    )

if val["sha256"].duplicated().any():
    raise RuntimeError("VALID yra dublikatu.")

if not set(val["label"]).issubset({"0", "1"}):
    raise RuntimeError("Netinkamos etiketes.")

if val["patient_id"].eq("").any():
    raise RuntimeError("Truksta patient_id.")

if len(val["patient_id"].unique()) != 52:
    raise RuntimeError("Tiketasi 52 VALID pacientu.")

for value in val["image_path"]:

    path = Path(value).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    if not path.is_relative_to(MURA_ROOT):
        raise RuntimeError(
            f"Netinkamas vaizdo kelias: {path}"
        )

y_true = val["label"].astype(int).to_numpy()

if int(y_true.sum()) != 36:
    raise RuntimeError("Tiketasi 36 teigiamu.")

if int((y_true == 0).sum()) != 72:
    raise RuntimeError("Tiketasi 72 neigiamu.")

print("\nVALID: 108")
print("Fracture: 36")
print("No fracture: 72")
print("Pacientai: 52")

# ==========================================
# 4. VIENODAS VAIZDU PARUOSIMAS
# ==========================================

transform = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

class XrayDataset(Dataset):

    def __init__(self, table):
        self.table = table.reset_index(drop=True)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):

        row = self.table.iloc[index]

        with Image.open(row["image_path"]) as src:
            image = src.convert("RGB")

        return transform(image)

loader = DataLoader(
    XrayDataset(val),
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nIreginys:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 5. MODELIU IKELIMAS
# ==========================================

def evaluate_model(name, checkpoint_path):

    print(f"\n=== {name} ===")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"{name}: nerastas model_state_dict."
        )

    print("Geriausia epocha:", checkpoint.get("epoch"))

    model = models.densenet161(weights=None)

    model.classifier = nn.Linear(
        model.classifier.in_features,
        1
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    probabilities = []

    with torch.inference_mode():

        for images in loader:

            images = images.to(device)

            logits = model(images).reshape(-1)

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if len(probabilities) != 108:
        raise RuntimeError(
            f"{name}: netinkamas prognoziu kiekis."
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            f"{name}: nebaigtines prognozes."
        )

    calculated_auc = float(
        roc_auc_score(y_true, probabilities)
    )

    print("Perskaiciuotas ROC-AUC:", round(calculated_auc, 6))

    # V1 / V2a checkpoint validavimo patikra.
    checkpoint_auc = None

    if name == "V1":

        old_metrics = checkpoint.get("val_metrics", {})

        print(
            "V1 issaugoti VAL rodikliai:",
            str(old_metrics)[:1000]
        )

        if isinstance(old_metrics, dict):

            for key in [
                "roc_auc",
                "auc",
                "ROC_AUC",
                "val_roc_auc"
            ]:
                if key in old_metrics:
                    checkpoint_auc = float(
                        old_metrics[key]
                    )
                    break

    if name == "V2a":
        checkpoint_auc = checkpoint.get(
            "best_val_roc_auc"
        )

    if checkpoint_auc is not None:

        difference = abs(
            calculated_auc - float(checkpoint_auc)
        )

        print(
            "Checkpoint ROC-AUC:",
            round(float(checkpoint_auc), 6)
        )

        print(
            "ROC-AUC skirtumas:",
            round(difference, 6)
        )

        if difference > 0.01:

            print(
                "DEMESIO: rezultatas skiriasi nuo "
                "checkpoint. Reikia patikrinti "
                "pradini vertinimo paruosima."
            )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return probabilities, checkpoint_auc


p_v1, checkpoint_auc_v1 = evaluate_model(
    "V1", MODEL_V1
)

p_v2, checkpoint_auc_v2 = evaluate_model(
    "V2a", MODEL_V2
)

# ==========================================
# 6. KLASIFIKAVIMO RODIKLIAI
# ==========================================

def calculate_metrics(probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "sensitivity": float(
            recall_score(y_true, predictions)
        ),
        "specificity": (
            float(tn / (tn + fp))
            if (tn + fp) else 0.0
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


m_v1 = calculate_metrics(p_v1)
m_v2 = calculate_metrics(p_v2)

print("\n==========================================")
print("V1 IR V2A PALYGINIMAS")
print("==========================================")

for metric in [
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "roc_auc",
    "pr_auc"
]:

    print(
        f"{metric:14s} | "
        f"V1={m_v1[metric]:.4f} | "
        f"V2a={m_v2[metric]:.4f} | "
        f"skirtumas={m_v2[metric]-m_v1[metric]:+.4f}"
    )

print("\nV1 confusion matrix:")
print(
    f"TN={m_v1['tn']} FP={m_v1['fp']} "
    f"FN={m_v1['fn']} TP={m_v1['tp']}"
)

print("\nV2a confusion matrix:")
print(
    f"TN={m_v2['tn']} FP={m_v2['fp']} "
    f"FN={m_v2['fn']} TP={m_v2['tp']}"
)

# ==========================================
# 7. PAIRED PATIENT BOOTSTRAP
# ==========================================

print("\n=== ROC-AUC SKIRTUMO PATIKRA ===")

rng = np.random.default_rng(SEED)

patients = val["patient_id"].to_numpy()
unique_patients = np.unique(patients)

patient_indices = {
    patient: np.where(patients == patient)[0]
    for patient in unique_patients
}

differences = []

for _ in range(2000):

    sampled_patients = rng.choice(
        unique_patients,
        size=len(unique_patients),
        replace=True
    )

    indices = np.concatenate([
        patient_indices[patient]
        for patient in sampled_patients
    ])

    labels = y_true[indices]

    if np.unique(labels).size < 2:
        continue

    auc_v1 = roc_auc_score(
        labels, p_v1[indices]
    )

    auc_v2 = roc_auc_score(
        labels, p_v2[indices]
    )

    differences.append(
        float(auc_v2 - auc_v1)
    )

if len(differences) < 100:
    raise RuntimeError(
        "Nepakanka bootstrap imciu."
    )

ci_low, ci_high = np.percentile(
    differences,
    [2.5, 97.5]
)

print(
    "ROC-AUC skirtumas:",
    round(m_v2["roc_auc"] - m_v1["roc_auc"], 5)
)

print(
    "95% bootstrap intervalas:",
    f"[{ci_low:.5f}; {ci_high:.5f}]"
)

# ==========================================
# 8. REZULTATU ISSAUGOJIMAS
# ==========================================

OUT.mkdir(
    parents=True,
    exist_ok=False
)

comparison = pd.DataFrame(
    [
        {"model": "DenseNet161_V1", **m_v1},
        {"model": "DenseNet161_V2a", **m_v2}
    ]
)

comparison.to_csv(
    OUT / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

predictions = val[
    ["image_id", "patient_id", "sha256", "label"]
].copy()

predictions["prob_v1"] = p_v1
predictions["prob_v2a"] = p_v2

predictions["pred_v1"] = (
    p_v1 >= THRESHOLD
).astype(int)

predictions["pred_v2a"] = (
    p_v2 >= THRESHOLD
).astype(int)

predictions["correct_v1"] = (
    predictions["pred_v1"].to_numpy() == y_true
)

predictions["correct_v2a"] = (
    predictions["pred_v2a"].to_numpy() == y_true
)

predictions.to_csv(
    OUT / "per_image_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 9. ROC KREIVES
# ==========================================

fig, ax = plt.subplots(figsize=(6.3, 4.5))

for name, probabilities in [
    ("DenseNet161 V1", p_v1),
    ("DenseNet161 V2a", p_v2)
]:

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    auc = roc_auc_score(
        y_true, probabilities
    )

    ax.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{name} (AUC={auc:.4f})"
    )

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    linewidth=1
)

ax.set(
    xlabel="False positive rate",
    ylabel="True positive rate",
    title="DenseNet161 ROC comparison"
)

ax.legend(loc="lower right")
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "ROC_V1_vs_V2a_300dpi.png",
    dpi=300
)

plt.close(fig)

# ==========================================
# 10. PR KREIVES
# ==========================================

fig, ax = plt.subplots(figsize=(6.3, 4.5))

for name, probabilities in [
    ("DenseNet161 V1", p_v1),
    ("DenseNet161 V2a", p_v2)
]:

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    ap = average_precision_score(
        y_true,
        probabilities
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP={ap:.4f})"
    )

ax.set(
    xlabel="Recall",
    ylabel="Precision",
    title="DenseNet161 precision-recall comparison"
)

ax.legend(loc="lower left")
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "PR_V1_vs_V2a_300dpi.png",
    dpi=300
)

plt.close(fig)

# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

for name, probabilities in [
    ("V1", p_v1),
    ("V2a", p_v2)
]:

    cm = confusion_matrix(
        y_true,
        (probabilities >= THRESHOLD).astype(int),
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(4.7, 4.3))

    ax.imshow(cm, cmap="Blues")

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=15
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "No fracture",
        "Fracture"
    ])

    ax.set_yticklabels([
        "No fracture",
        "Fracture"
    ])

    ax.set(
        xlabel="Predicted class",
        ylabel="True class",
        title=f"DenseNet161 {name}"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / f"Confusion_Matrix_{name}_300dpi.png",
        dpi=300
    )

    plt.close(fig)

# ==========================================
# 12. METADUOMENYS
# ==========================================

metadata = {
    "comparison": "DenseNet161_V1_vs_V2a",
    "evaluation_split": "VALID108",
    "images": 108,
    "patients": 52,
    "positive": 36,
    "negative": 72,
    "common_input_size": 320,
    "common_normalization": "ImageNet",
    "common_decision_threshold": 0.5,
    "selection_note": (
        "Both checkpoints were selected using "
        "validation data. This comparison is "
        "development-stage, not an independent test."
    ),
    "v1_checkpoint_auc": checkpoint_auc_v1,
    "v2a_checkpoint_auc": checkpoint_auc_v2,
    "roc_auc_difference": float(
        m_v2["roc_auc"] - m_v1["roc_auc"]
    ),
    "bootstrap_95_ci": [
        float(ci_low),
        float(ci_high)
    ],
    "bootstrap_unit": "patient",
    "test_data_used": False
}

if V1_CONFIG.is_file():

    old_config = json.loads(
        V1_CONFIG.read_text(
            encoding="utf-8-sig"
        )
    )

    metadata["v1_run_config"] = old_config

with (
    OUT / "comparison_metadata.json"
).open("x", encoding="utf-8") as f:

    json.dump(
        metadata,
        f,
        indent=2,
        ensure_ascii=False,
        default=str
    )

# ==========================================
# 13. GALUTINE SUVESTINE
# ==========================================

print("\n==========================================")
print("PALYGINIMAS BAIGTAS")
print("==========================================")

print("Rezultatai:", OUT)
print("Modeliu palyginimas: model_comparison.csv")
print("Prognozes: per_image_predictions.csv")
print("ROC, PR ir confusion matrix: PNG")
print("TEST / SECONDARY / LOCKED212 nenaudoti.")
print("Originalus projektas nepakeistas.")
print("Abieju modeliu svoriai nepakeisti.")