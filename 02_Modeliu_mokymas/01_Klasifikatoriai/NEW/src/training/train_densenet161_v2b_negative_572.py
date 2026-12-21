from pathlib import Path
import importlib.util
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score
)


# ==========================================
# 1. PROJEKTO KATALOGAI
# ==========================================

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parent

if ROOT.name != "Magistras_v2":
    raise RuntimeError("Neteisingas pagrindinis katalogas.")

if EXP.name != "Magistras_Naujas_Nepriklausomas_Tyrimas":
    raise RuntimeError("Neteisingas eksperimento katalogas.")

V2A_SCRIPT = EXP / (
    "src/training/train_densenet161_v2a.py"
)

V2A_CONFIG = EXP / (
    "results/classification/"
    "mura_mendeley_consensus_v2a/run_config.json"
)

V2A_TRAIN = EXP / (
    "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1/"
    "train.csv"
)

V2A_VAL = EXP / (
    "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1/"
    "val.csv"
)

V2B_CANDIDATES = EXP / (
    "data/candidate_manifests/"
    "densenet161_v2b_mura_negative_extension_v1/"
    "train_candidates_572.csv"
)

RUN_NAME = "mura_mendeley_consensus_v2b_negative_572"

MODEL_DIR = EXP / "models/densenet161" / RUN_NAME

RESULT_DIR = EXP / "results/classification" / RUN_NAME

MURA_ROOT = (
    ROOT / "data/raw/MURA-v1.1"
).resolve()


# ==========================================
# 2. SAUGUMO PATIKROS
# ==========================================

print("\n==========================================")
print("DENSENET161 V2B - MOKYMAS")
print("==========================================")

required_files = [
    V2A_SCRIPT,
    V2A_CONFIG,
    V2A_TRAIN,
    V2A_VAL,
    V2B_CANDIDATES
]

for path in required_files:

    if not path.is_file():
        raise FileNotFoundError(path)

for path in [MODEL_DIR, RESULT_DIR]:

    if path.exists():
        raise FileExistsError(
            f"Rezultatai jau egzistuoja: {path}"
        )

    if not path.resolve().is_relative_to(EXP.resolve()):
        raise RuntimeError("Draudziama rasyti uz EXP ribu.")


# ==========================================
# 3. PERNAUDOJAME V2A MOKYMO FUNKCIJAS
# ==========================================

spec = importlib.util.spec_from_file_location(
    "densenet161_v2a_reference",
    V2A_SCRIPT
)

if spec is None or spec.loader is None:
    raise RuntimeError("Nepavyko ikelti V2a kodo.")

v2a = importlib.util.module_from_spec(spec)

spec.loader.exec_module(v2a)

# Patikriname, kad nekistume V2a mokymo metodikos.
expected_parameters = {
    "SIZE": 320,
    "BATCH": 8,
    "MAX_EPOCHS": 40,
    "EARLY_STOP": 7,
    "LR_BACKBONE": 0.00001,
    "LR_CLASSIFIER": 0.0001,
    "WEIGHT_DECAY": 0.0001,
    "SEED": 20261003
}

for name, expected in expected_parameters.items():

    actual = getattr(v2a, name)

    if actual != expected:
        raise RuntimeError(
            f"V2a parametro neatitikimas: {name}={actual}"
        )

# Naudojame tas pacias funkcijas kaip V2a.
XrayDataset = v2a.XrayDataset
one_epoch = v2a.one_epoch
seed_everything = v2a.seed_everything
load_manifest = v2a.load_manifest


# ==========================================
# 4. V2A KONFIGURACIJA
# ==========================================

with V2A_CONFIG.open(
    "r", encoding="utf-8-sig"
) as file:

    v2a_config = json.load(file)

POS_WEIGHT = float(
    v2a_config["positive_weight"]
)

EXPECTED_POS_WEIGHT = 291 / 164

if abs(POS_WEIGHT - EXPECTED_POS_WEIGHT) > 1e-8:
    raise RuntimeError(
        "V2a teigiamos klases svoris nesutampa."
    )

print("\nV2a teigiamos klases svoris:", round(POS_WEIGHT, 4))
print("V2b naudos ta pati svori.")


# ==========================================
# 5. TRAIN / VALID
# ==========================================

train = load_manifest(
    V2B_CANDIDATES,
    572
)

val = load_manifest(
    V2A_VAL,
    108
)

v2a_train = load_manifest(
    V2A_TRAIN,
    455
)

for table in [train, val, v2a_train]:

    table["sha256"] = (
        table["sha256"].str.strip().str.lower()
    )

if len(train) != 572:
    raise RuntimeError("TRAIN turi buti 572.")

if len(val) != 108:
    raise RuntimeError("VALID turi buti 108.")

if int((train["label"] == "1").sum()) != 164:
    raise RuntimeError("TRAIN teigiamu turi buti 164.")

if int((train["label"] == "0").sum()) != 408:
    raise RuntimeError("TRAIN neigiamu turi buti 408.")

if int((val["label"] == "1").sum()) != 36:
    raise RuntimeError("VALID teigiamu turi buti 36.")

if int((val["label"] == "0").sum()) != 72:
    raise RuntimeError("VALID neigiamu turi buti 72.")


# ==========================================
# 6. PAPILDOMU 117 PATIKRA
# ==========================================

if "candidate_origin" not in train.columns:
    raise RuntimeError(
        "Nerastas candidate_origin stulpelis."
    )

core = train[
    train["candidate_origin"] == "V2a_core"
]

additional = train[
    train["candidate_origin"]
    == "additional_MURA_normal"
]

if len(core) != 455:
    raise RuntimeError("V2a CORE turi buti 455.")

if len(additional) != 117:
    raise RuntimeError("Papildomu MURA turi buti 117.")

if set(core["sha256"]) != set(v2a_train["sha256"]):
    raise RuntimeError(
        "V2b CORE nesutampa su originaliu V2a TRAIN."
    )

original_labels = v2a_train.set_index("sha256")["label"]

for _, row in core.iterrows():

    if row["label"] != original_labels.loc[row["sha256"]]:
        raise RuntimeError(
            "Pakeista V2a CORE etikete."
        )

if not (additional["source"] == "MURA").all():
    raise RuntimeError("Papildomi duomenys ne tik MURA.")

if not (
    additional["source_label"] == "MURA_normal"
).all():
    raise RuntimeError(
        "Papildomu duomenu etiketes netinkamos."
    )

if not (additional["label"] == "0").all():
    raise RuntimeError(
        "Papildomi atvejai turi buti neigiami."
    )

if not (
    additional["label_evidence_status_v2"]
    == "negative_candidate"
).all():
    raise RuntimeError(
        "Papildomu duomenu statusas netinkamas."
    )

def is_true(series):

    return (
        series.str.strip().str.lower()
        .isin(["true", "1", "yes"])
    )

for column in [
    "quarantine_for_new_training",
    "blocked_v2",
    "blocked_from_training",
    "protected_exact_overlap",
    "known_protected_near_duplicate",
    "has_existing_fracture_bbox"
]:

    if column in additional.columns:

        if is_true(additional[column]).any():
            raise RuntimeError(
                f"Probleminiai kandidatai: {column}"
            )


# ==========================================
# 7. PACIENTU ATSKYRIMAS
# ==========================================

train_shas = set(train["sha256"])
val_shas = set(val["sha256"])

train_patients = set(
    train["patient_id"].str.strip()
)

val_patients = set(
    val["patient_id"].str.strip()
)

if len(train_shas) != 572:
    raise RuntimeError("TRAIN turi SHA256 dublikatu.")

if len(val_shas) != 108:
    raise RuntimeError("VALID turi SHA256 dublikatu.")

if "" in train_patients or "" in val_patients:
    raise RuntimeError("Truksta patient_id.")

if len(train_patients) != 276:
    raise RuntimeError(
        "Tiketasi 276 TRAIN pacientu."
    )

if len(val_patients) != 52:
    raise RuntimeError(
        "Tiketasi 52 VALID pacientu."
    )

if train_shas & val_shas:
    raise RuntimeError("TRAIN ir VALID SHA sutampa.")

if train_patients & val_patients:
    raise RuntimeError(
        "TRAIN ir VALID pacientai sutampa."
    )

print("\n=== DUOMENU SUVESTINE ===")

print("TRAIN:", len(train))
print("  Fracture:", 164)
print("  No fracture:", 408)
print("  Pacientai:", len(train_patients))

print("\nVALID:", len(val))
print("  Fracture:", 36)
print("  No fracture:", 72)
print("  Pacientai:", len(val_patients))

print("\nPacientu persidengimas: 0")


# ==========================================
# 8. REZERVUOTU IMCIU APSAUGA
# ==========================================

protected_files = {
    "TEST108": EXP / (
        "data/splits/"
        "densenet161_new_baseline/test.csv"
    ),

    "SECONDARY102": EXP / (
        "data/splits/"
        "densenet161_new_baseline/"
        "secondary_evaluation.csv"
    ),

    "LOCKED212": EXP / (
        "data/splits/"
        "locked_test_212/locked_test_212.csv"
    )
}

print("\n=== REZERVUOTU IMCIU APSAUGA ===")

for name, path in protected_files.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    protected = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    protected_shas = set(
        protected["sha256"].str.strip().str.lower()
    )

    if train_shas & protected_shas:
        raise RuntimeError(
            f"TRAIN SHA sutampa su {name}."
        )

    if "patient_id" in protected.columns:

        protected_patients = set(
            protected["patient_id"].str.strip()
        ) - {""}

        if train_patients & protected_patients:
            raise RuntimeError(
                f"TRAIN pacientai sutampa su {name}."
            )

    print(name, "- OK")


# ==========================================
# 9. PAPILDOMU VAIZDU FAILU PATIKRA
# ==========================================

print("\n=== PAPILDOMU VAIZDU PATIKRA ===")

for _, row in additional.iterrows():

    path = Path(row["image_path"]).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    if not path.is_relative_to(MURA_ROOT):
        raise RuntimeError(
            "Vaizdas nera MURA kataloge."
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    if digest.hexdigest() != row["sha256"]:
        raise RuntimeError(
            f"SHA256 neatitikimas: {path}"
        )

print("Patikrinti papildomi vaizdai:", len(additional))


# ==========================================
# 10. MOKYMO PARAMETRAI
# ==========================================

SEED = 20261003
SIZE = 320
BATCH = 8

MAX_EPOCHS = 40
EARLY_STOP = 7

LR_BACKBONE = 0.00001
LR_CLASSIFIER = 0.0001

WEIGHT_DECAY = 0.0001

seed_everything(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nIreginys:", device)

if device.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ==========================================
# 11. V2A VAIZDU TRANSFORMACIJOS
# ==========================================

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(
        degrees=5,
        expand=True
    ),

    transforms.Resize(
        (SIZE, SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean,
        std
    )
])

val_transform = transforms.Compose([

    transforms.Resize(
        (SIZE, SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean,
        std
    )
])


# ==========================================
# 12. DATALOADER
# ==========================================

train_loader = DataLoader(
    XrayDataset(train, train_transform),
    batch_size=BATCH,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    XrayDataset(val, val_transform),
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)


# ==========================================
# 13. NAUJAS DENSENET161
# ==========================================

print("\nInicializuojamas DenseNet161 V2b...")

model = models.densenet161(
    weights=models.DenseNet161_Weights.DEFAULT
)

model.classifier = nn.Linear(
    model.classifier.in_features,
    1
)

model = model.to(device)


# ==========================================
# 14. LOSS / OPTIMIZER
# ==========================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        POS_WEIGHT,
        dtype=torch.float32,
        device=device
    )
)

optimizer = torch.optim.AdamW(
    [
        {
            "params": model.features.parameters(),
            "lr": LR_BACKBONE
        },
        {
            "params": model.classifier.parameters(),
            "lr": LR_CLASSIFIER
        }
    ],
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ==========================================
# 15. EKSPERIMENTO KONFIGURACIJA
# ==========================================

config = {
    "experiment": RUN_NAME,
    "architecture": "DenseNet161",
    "initial_weights": "ImageNet",

    "image_size": SIZE,
    "batch_size": BATCH,

    "max_epochs": MAX_EPOCHS,
    "early_stopping": EARLY_STOP,

    "learning_rate_backbone": LR_BACKBONE,
    "learning_rate_classifier": LR_CLASSIFIER,

    "weight_decay": WEIGHT_DECAY,

    "positive_weight": POS_WEIGHT,
    "positive_weight_policy": "fixed_from_V2a",

    "optimizer": "AdamW",
    "scheduler": "ReduceLROnPlateau",

    "selection_metric": "val_roc_auc",

    "seed": SEED,

    "train_images": 572,
    "train_positive": 164,
    "train_negative": 408,
    "train_patients": 276,

    "val_images": 108,
    "val_positive": 36,
    "val_negative": 72,
    "val_patients": 52,

    "additional_images": 117,
    "additional_source": "MURA_normal",

    "train_transform": (
        "HorizontalFlip_0.5;"
        "Rotation_5_expand;"
        "Resize_320;"
        "ImageNet_normalization"
    ),

    "validation_transform": (
        "Resize_320;"
        "ImageNet_normalization"
    ),

    "study_type": "exploratory_negative_extension",

    "additional_labels_clinically_verified": False,

    "data_note": (
        "Additional 117 MURA_normal images are "
        "source-labelled candidates. "
        "This exploratory training does not "
        "constitute independent clinical verification."
    ),

    "test_used_for_model_selection": False,

    "fracatlas_used": False,
    "pediashf_used": False,

    "bbox_annotations_modified": False,
    "segmentation_annotations_modified": False,

    "v2a_training_script_sha256": (
        hashlib.sha256(
            V2A_SCRIPT.read_bytes()
        ).hexdigest()
    )
}


# ==========================================
# 16. REZULTATU KATALOGAI
# ==========================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=False
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

with (
    RESULT_DIR / "run_config.json"
).open("x", encoding="utf-8") as file:

    json.dump(
        config,
        file,
        indent=2,
        ensure_ascii=False
    )


# ==========================================
# 17. MOKYMO CIKLAS
# ==========================================

print("\n==========================================")
print("PRADEDAMAS DENSENET161 V2B MOKYMAS")
print("==========================================")

best_auc = -1.0
best_epoch = None

patience = 0

history = []

for epoch in range(1, MAX_EPOCHS + 1):

    start = time.perf_counter()

    train_metrics = one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device,
        train_mode=True
    )

    with torch.no_grad():

        val_metrics = one_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            train_mode=False
        )

    scheduler.step(
        val_metrics["roc_auc"]
    )

    improved = (
        val_metrics["roc_auc"] > best_auc + 1e-8
    )

    if improved:

        best_auc = val_metrics["roc_auc"]
        best_epoch = epoch
        patience = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_roc_auc": best_auc,
                "config": config
            },
            MODEL_DIR / "best_model.pt"
        )

    else:

        patience += 1

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_roc_auc": val_metrics["roc_auc"],
            "config": config
        },
        MODEL_DIR / "last_model.pt"
    )

    row = {
        "epoch": epoch,

        "train_loss": train_metrics["loss"],
        "train_roc_auc": train_metrics["roc_auc"],

        "val_loss": val_metrics["loss"],
        "val_roc_auc": val_metrics["roc_auc"],
        "val_pr_auc": val_metrics["pr_auc"],

        "val_accuracy": val_metrics["accuracy"],
        "val_sensitivity": val_metrics["sensitivity"],
        "val_specificity": val_metrics["specificity"],
        "val_f1": val_metrics["f1"],

        "lr_backbone": optimizer.param_groups[0]["lr"],
        "lr_classifier": optimizer.param_groups[1]["lr"],

        "epoch_seconds": round(
            time.perf_counter() - start,
            1
        )
    }

    history.append(row)

    pd.DataFrame(history).to_csv(
        RESULT_DIR / "training_history.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"train_loss={train_metrics['loss']:.4f} | "
        f"val_loss={val_metrics['loss']:.4f} | "
        f"val_AUC={val_metrics['roc_auc']:.4f} | "
        f"val_F1={val_metrics['f1']:.4f} | "
        f"val_Sens={val_metrics['sensitivity']:.4f} | "
        f"val_Spec={val_metrics['specificity']:.4f} | "
        f"best_AUC={best_auc:.4f}"
        + (" [BEST]" if improved else ""),
        flush=True
    )

    if patience >= EARLY_STOP:

        print(
            "\nEarly stopping: "
            f"{EARLY_STOP} epochos be pagerejimo."
        )

        break


# ==========================================
# 18. GERIAUSIO MODELIO VALID PROGNOZES
# ==========================================

print("\nVertinamas geriausias V2b modelis...")

checkpoint = torch.load(
    MODEL_DIR / "best_model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

probabilities = []

with torch.inference_mode():

    for images, labels in val_loader:

        images = images.to(device)

        logits = model(images).reshape(-1)

        probabilities.extend(
            torch.sigmoid(logits)
            .cpu()
            .numpy()
            .tolist()
        )

probabilities = np.asarray(
    probabilities,
    dtype=float
)

y_true = val["label"].astype(int).to_numpy()

if len(probabilities) != 108:
    raise RuntimeError(
        "Netinkamas VALID prognoziu kiekis."
    )

if not np.isfinite(probabilities).all():
    raise RuntimeError(
        "Netinkamos prognoziu reiksmes."
    )

y_pred = (
    probabilities >= 0.5
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

final_metrics = {
    "roc_auc": float(
        roc_auc_score(y_true, probabilities)
    ),
    "pr_auc": float(
        average_precision_score(
            y_true,
            probabilities
        )
    ),
    "accuracy": float(
        (y_pred == y_true).mean()
    ),
    "sensitivity": float(
        tp / (tp + fn)
    ),
    "specificity": float(
        tn / (tn + fp)
    ),
    "f1": float(
        f1_score(
            y_true,
            y_pred,
            zero_division=0
        )
    ),
    "tp": int(tp),
    "fn": int(fn),
    "tn": int(tn),
    "fp": int(fp)
}

predictions = val[
    ["image_id", "patient_id", "sha256", "label"]
].copy()

predictions["probability_v2b"] = probabilities
predictions["predicted_label"] = y_pred

predictions.to_csv(
    RESULT_DIR / "val108_best_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 19. GALUTINE SUVESTINE
# ==========================================

summary = {
    "experiment": RUN_NAME,

    "best_epoch": best_epoch,
    "best_validation_roc_auc": best_auc,

    "epochs_completed": len(history),

    "best_model_path": str(
        MODEL_DIR / "best_model.pt"
    ),

    "validation_metrics_at_threshold_0_5":
        final_metrics,

    "test_data_used_for_training": False,

    "additional_training_labels_provisional": True
}

with (
    RESULT_DIR / "training_summary.json"
).open("x", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=2,
        ensure_ascii=False
    )

print("\n==========================================")
print("DENSENET161 V2B - MOKYMAS BAIGTAS")
print("==========================================")

print("Geriausia epocha:", best_epoch)

print(
    "VALID ROC-AUC:",
    round(final_metrics["roc_auc"], 5)
)

print(
    "VALID PR-AUC:",
    round(final_metrics["pr_auc"], 5)
)

print(
    "VALID Accuracy:",
    round(final_metrics["accuracy"], 5)
)

print(
    "VALID Sensitivity:",
    round(final_metrics["sensitivity"], 5)
)

print(
    "VALID Specificity:",
    round(final_metrics["specificity"], 5)
)

print(
    "VALID F1:",
    round(final_metrics["f1"], 5)
)

print(
    "Confusion matrix:",
    f"TP={tp} FN={fn} TN={tn} FP={fp}"
)

print("\nGeriausias modelis:")
print(MODEL_DIR / "best_model.pt")

print("\nMokymo istorija:")
print(RESULT_DIR / "training_history.csv")

print("\nVALID prognozes:")
print(RESULT_DIR / "val108_best_predictions.csv")

print("\nOriginalus projektas nepakeistas.")
print("V1 ir V2a modeliai nepakeisti.")
print("TEST / SECONDARY / LOCKED212 nevertinti.")
print("BBox ir segmentavimo anotacijos nepakeistos.")
