from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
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
    raise RuntimeError("Neteisingas pagrindinis projektas.")

if EXP.name != "Magistras_Naujas_Nepriklausomas_Tyrimas":
    raise RuntimeError("Neteisingas eksperimento katalogas.")

SPLIT_DIR = EXP / (
    "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1"
)

RUN_NAME = "mura_mendeley_consensus_v2a"

MODEL_DIR = EXP / "models/densenet161" / RUN_NAME

RESULT_DIR = EXP / "results/classification" / RUN_NAME

MURA_ROOT = (ROOT / "data/raw/MURA-v1.1").resolve()

# ==========================================
# 2. MOKYMO PARAMETRAI
# ==========================================

SEED = 20261003

SIZE = 320
BATCH = 8

MAX_EPOCHS = 40
EARLY_STOP = 7

LR_BACKBONE = 0.00001
LR_CLASSIFIER = 0.0001

WEIGHT_DECAY = 0.0001

# ==========================================
# 3. ATSITIKTINUMO KONTROLE
# ==========================================

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# 4. DUOMENU PATIKRA
# ==========================================

def load_manifest(path, expected_n):

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    required = {
        "image_path",
        "sha256",
        "patient_id",
        "label"
    }

    if not required.issubset(df.columns):
        raise RuntimeError(
            f"Truksta stulpeliu: {required - set(df.columns)}"
        )

    if len(df) != expected_n:
        raise RuntimeError(
            f"Netinkamas imties dydis: {len(df)}"
        )

    if df["sha256"].duplicated().any():
        raise RuntimeError("Rasti SHA256 dublikatai.")

    if not set(df["label"]).issubset({"0", "1"}):
        raise RuntimeError("Netinkamos klasiu etiketes.")

    if (df["patient_id"].str.strip() == "").any():
        raise RuntimeError("Truksta pacientu identifikatoriu.")

    for raw_path in df["image_path"]:

        path = Path(raw_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        if not path.is_relative_to(MURA_ROOT):
            raise RuntimeError(
                f"Vaizdas nera MURA kataloge: {path}"
            )

    return df


# ==========================================
# 5. PYTORCH DATASET
# ==========================================

class XrayDataset(Dataset):

    def __init__(self, df, transform):

        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB")

        image = self.transform(image)

        label = torch.tensor(
            float(row["label"]),
            dtype=torch.float32
        )

        return image, label


# ==========================================
# 6. VIENOS EPOCHOS VYKDYMAS
# ==========================================

def one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train_mode
):

    model.train(train_mode)

    total_loss = 0.0
    total_n = 0

    targets = []
    probabilities = []

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if train_mode:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train_mode):

            logits = model(images).view(-1)

            loss = criterion(
                logits,
                labels
            )

            if train_mode:
                loss.backward()
                optimizer.step()

        batch_n = labels.numel()

        total_loss += (
            float(loss.detach().item()) * batch_n
        )

        total_n += batch_n

        targets.extend(
            labels.detach().cpu().numpy().tolist()
        )

        probabilities.extend(
            torch.sigmoid(logits.detach())
            .cpu()
            .numpy()
            .tolist()
        )

    y = np.asarray(targets, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    predictions = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "loss": total_loss / total_n,

        "roc_auc": float(
            roc_auc_score(y, p)
        ),

        "pr_auc": float(
            average_precision_score(y, p)
        ),

        "accuracy": float(
            (predictions == y).mean()
        ),

        "sensitivity": float(
            tp / (tp + fn)
        ) if tp + fn else 0.0,

        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else 0.0,

        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0
            )
        )
    }


# ==========================================
# 7. PAGRINDINE MOKYMO FUNKCIJA
# ==========================================

def main():

    seed_everything(SEED)

    print("\n==========================================")
    print("DENSENET161 V2A - MOKYMAS")
    print("==========================================")

    # --------------------------------------
    # TRAIN / VALID
    # --------------------------------------

    train = load_manifest(
        SPLIT_DIR / "train.csv",
        455
    )

    val = load_manifest(
        SPLIT_DIR / "val.csv",
        108
    )

    if (
        (train["label"] == "1").sum() != 164
        or (train["label"] == "0").sum() != 291
    ):
        raise RuntimeError("TRAIN klasiu neatitikimas.")

    if (
        (val["label"] == "1").sum() != 36
        or (val["label"] == "0").sum() != 72
    ):
        raise RuntimeError("VALID klasiu neatitikimas.")

    # --------------------------------------
    # PACIENTU APSAUGA
    # --------------------------------------

    if set(train["sha256"]) & set(val["sha256"]):
        raise RuntimeError("TRAIN / VALID SHA sutapimas.")

    if set(train["patient_id"]) & set(val["patient_id"]):
        raise RuntimeError(
            "TRAIN / VALID pacientu persidengimas."
        )

    # --------------------------------------
    # REZULTATU APSAUGA
    # --------------------------------------

    if MODEL_DIR.exists():
        raise FileExistsError(
            f"Modelio katalogas jau egzistuoja: {MODEL_DIR}"
        )

    if RESULT_DIR.exists():
        raise FileExistsError(
            f"Rezultatu katalogas jau egzistuoja: {RESULT_DIR}"
        )

    # --------------------------------------
    # REZERVUOTU IMCIU APSAUGA
    # --------------------------------------

    protected_files = {
        "TEST108":
            "densenet161_new_baseline/test.csv",

        "SECONDARY102":
            "densenet161_new_baseline/secondary_evaluation.csv",

        "LOCKED212":
            "locked_test_212/locked_test_212.csv"
    }

    for name, relative in protected_files.items():

        path = EXP / "data/splits" / relative

        protected = pd.read_csv(
            path,
            usecols=["sha256"],
            dtype=str,
            encoding="utf-8-sig"
        )

        protected_shas = set(
            protected["sha256"]
            .str.strip()
            .str.lower()
        )

        if set(train["sha256"]) & protected_shas:
            raise RuntimeError(
                f"TRAIN sutampa su {name}."
            )

    # --------------------------------------
    # GPU / CPU
    # --------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nIreginio tipas:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nTRAIN: 455")
    print("  Fracture: 164")
    print("  No fracture: 291")

    print("\nVALID: 108")
    print("  Fracture: 36")
    print("  No fracture: 72")

    print("\nSeed:", SEED)

    # --------------------------------------
    # VAIZDU TRANSFORMACIJOS
    # --------------------------------------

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

        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([

        transforms.Resize(
            (SIZE, SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(mean, std)
    ])

    # --------------------------------------
    # DATALOADER
    # --------------------------------------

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

    # --------------------------------------
    # DENSENET161
    # --------------------------------------

    print("\nInicializuojamas DenseNet161...")

    model = models.densenet161(
        weights=models.DenseNet161_Weights.DEFAULT
    )

    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        1
    )

    model = model.to(device)

    # --------------------------------------
    # KLASES SVORIS
    # --------------------------------------

    positive_weight = (
        (train["label"] == "0").sum()
        / (train["label"] == "1").sum()
    )

    print(
        "Positive class weight:",
        round(float(positive_weight), 4)
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            float(positive_weight),
            dtype=torch.float32,
            device=device
        )
    )

    # --------------------------------------
    # OPTIMIZER
    # --------------------------------------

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

    # --------------------------------------
    # NAUJI KATALOGAI
    # --------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    # --------------------------------------
    # EKSPERIMENTO KONFIGURACIJA
    # --------------------------------------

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
        "positive_weight": float(positive_weight),

        "seed": SEED,

        "optimizer": "AdamW",
        "selection_metric": "val_roc_auc",

        "train_images": 455,
        "train_positive": 164,
        "train_negative": 291,

        "val_images": 108,
        "val_positive": 36,
        "val_negative": 72,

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

        "clinical_labels_verified": False,
        "test_data_used": False,
        "bbox_annotations_modified": False,
        "segmentation_annotations_modified": False
    }

    with (
        RESULT_DIR / "run_config.json"
    ).open("x", encoding="utf-8") as f:

        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False
        )

    # ======================================
    # 8. MOKYMO CIKLAS
    # ======================================

    print("\n==========================================")
    print("PRADEDAMAS MOKYMAS")
    print("==========================================\n")

    best_auc = -1.0
    patience = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        start_time = time.perf_counter()

        # TRAIN
        train_metrics = one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train_mode=True
        )

        # VALID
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

        # ----------------------------------
        # GERIAUSIAS MODELIS
        # ----------------------------------

        improved = (
            val_metrics["roc_auc"] > best_auc + 1e-8
        )

        if improved:

            best_auc = val_metrics["roc_auc"]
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

        # ----------------------------------
        # PASKUTINIS MODELIS
        # ----------------------------------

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

        # ----------------------------------
        # EPOCHOS REZULTATAI
        # ----------------------------------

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
                time.perf_counter() - start_time,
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
            f"best_AUC={best_auc:.4f}"
            + (" [BEST]" if improved else ""),
            flush=True
        )

        # ----------------------------------
        # EARLY STOPPING
        # ----------------------------------

        if patience >= EARLY_STOP:

            print(
                "\nEarly stopping: "
                f"{EARLY_STOP} epochos be pagerejimo."
            )

            break

    # ======================================
    # 9. GALUTINE SUVESTINE
    # ======================================

    summary = {
        "experiment": RUN_NAME,
        "best_validation_roc_auc": best_auc,
        "epochs_completed": len(history),
        "best_model_path": str(
            MODEL_DIR / "best_model.pt"
        ),
        "test_data_used": False
    }

    with (
        RESULT_DIR / "training_summary.json"
    ).open("x", encoding="utf-8") as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n==========================================")
    print("DENSENET161 V2A - MOKYMAS BAIGTAS")
    print("==========================================")

    print(
        "Best VALID ROC-AUC:",
        round(best_auc, 5)
    )

    print(
        "Epochu skaicius:",
        len(history)
    )

    print("\nGeriausias modelis:")
    print(MODEL_DIR / "best_model.pt")

    print("\nMokymo istorija:")
    print(RESULT_DIR / "training_history.csv")

    print("\nOriginalus projektas nepakeistas.")
    print("V1 modelis nepakeistas.")
    print("TEST / SECONDARY / LOCKED212 nevertinti.")
    print("BBox ir segmentavimo anotacijos nepakeistos.")


if __name__ == "__main__":
    main()