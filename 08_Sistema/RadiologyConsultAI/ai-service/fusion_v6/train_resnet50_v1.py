import os
import sys
import csv
import json
import random
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision.models import (
    resnet50,
    ResNet50_Weights,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")

EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

RUN_NAME = "resnet50_v1_independent"

TRAIN_CSV = (
    EXP / "data/splits/densenet161_v2_final/train.csv"
)

VAL_CSV = (
    EXP / "data/splits/densenet161_v2_final/val.csv"
)

MODEL_DIR = (
    EXP / "models/classification" / RUN_NAME
)

RESULT_DIR = (
    EXP / "results/classification" / RUN_NAME
)

IMAGE_SIZE = 320

BATCH_SIZE = 4
ACCUMULATION_STEPS = 2

MAX_EPOCHS = 40
PATIENCE = 7

BACKBONE_LR = 1e-5
CLASSIFIER_LR = 1e-4

WEIGHT_DECAY = 1e-4

SEED = 20261003

NUM_WORKERS = 0

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# DATASET
# ============================================================

class FractureDataset(Dataset):

    def __init__(self, dataframe, transform):

        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = Path(
            row["canonical_source_ref"]
        )

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(
            float(row["class_id"]),
            dtype=torch.float32
        )

        return image, label, index


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    y_true = np.asarray(y_true, dtype=int)

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    predictions = (
        probabilities >= 0.5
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
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp)
        ) if tn + fp else 0.0,
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_probs = []
    all_indices = []

    for images, labels, indices in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels_gpu = labels.to(
            device,
            non_blocking=True
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda")
        ):

            logits = model(images).flatten()

            loss = criterion(
                logits,
                labels_gpu
            )

        probabilities = (
            torch.sigmoid(logits)
            .float()
            .cpu()
            .numpy()
        )

        total_loss += (
            loss.item() * len(labels)
        )

        all_labels.extend(
            labels.numpy().tolist()
        )

        all_probs.extend(
            probabilities.tolist()
        )

        all_indices.extend(
            indices.numpy().tolist()
        )

    metrics = calculate_metrics(
        all_labels,
        all_probs
    )

    metrics["loss"] = (
        total_loss / len(loader.dataset)
    )

    return (
        metrics,
        np.asarray(all_labels),
        np.asarray(all_probs),
        np.asarray(all_indices)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("RESNET50 - NEPRIKLAUSOMAS EKSPERIMENTAS")
    print("=" * 90)

    set_seed()

    if MODEL_DIR.exists() or RESULT_DIR.exists():
        raise RuntimeError(
            "Eksperimento katalogas jau egzistuoja. "
            "Ankstesniu rezultatu neperrasysime."
        )

    train_df = pd.read_csv(
        TRAIN_CSV,
        dtype=str
    )

    val_df = pd.read_csv(
        VAL_CSV,
        dtype=str
    )

    required = {
        "sha256",
        "class_id",
        "canonical_source_ref",
    }

    for name, df in [
        ("TRAIN", train_df),
        ("VALID", val_df),
    ]:

        if not required.issubset(df.columns):
            raise RuntimeError(
                f"{name}: truksta stulpeliu"
            )

        if df["sha256"].duplicated().any():
            raise RuntimeError(
                f"{name}: SHA256 dublikatai"
            )

        if not df["class_id"].isin(
            ["0", "1"]
        ).all():
            raise RuntimeError(
                f"{name}: neteisingos klases"
            )

    train_sha = set(
        train_df["sha256"]
        .str.strip()
        .str.lower()
    )

    val_sha = set(
        val_df["sha256"]
        .str.strip()
        .str.lower()
    )

    overlap = train_sha & val_sha

    if overlap:
        raise RuntimeError(
            "TRAIN ir VALID turi SHA256 sutapimu"
        )

    if len(train_df) != 4088:
        raise RuntimeError(
            "Netiketas TRAIN dydis"
        )

    if len(val_df) != 700:
        raise RuntimeError(
            "Netiketas VALID dydis"
        )

    for df in [train_df, val_df]:

        for p in df["canonical_source_ref"]:

            if not Path(p).is_file():
                raise FileNotFoundError(p)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("TRAIN:", len(train_df))
    print("VALID:", len(val_df))

    print(
        "TRAIN fractures:",
        int(
            (train_df["class_id"] == "1").sum()
        )
    )

    print(
        "VALID fractures:",
        int(
            (val_df["class_id"] == "1").sum()
        )
    )

    print("TRAIN/VALID SHA conflicts:", len(overlap))
    print("TEST-212: NENAUDOJAMAS")

    # ========================================================
    # ORIGINAL DENSENET PREPROCESSING
    # ========================================================

    from src.data import densenet_dataset

    densenet_dataset.IMAGE_SIZE = IMAGE_SIZE

    train_transform = (
        densenet_dataset.get_train_transform()
    )

    val_transform = (
        densenet_dataset.get_eval_transform()
    )

    print("\nTRAIN transforms:")
    print(train_transform)

    print("\nVALID transforms:")
    print(val_transform)

    train_dataset = FractureDataset(
        train_df,
        train_transform
    )

    val_dataset = FractureDataset(
        val_df,
        val_transform
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    # ========================================================
    # PRETRAINED MODEL
    # ========================================================

    print("\nLoading ResNet50 ImageNet weights...")

    weights = ResNet50_Weights.DEFAULT

    model = resnet50(
        weights=weights
    )

    in_features = (
        model.fc.in_features
    )

    model.fc = nn.Linear(
        in_features,
        1
    )

    model = model.to(device)

    print(
        "Model parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    # ========================================================
    # LOSS
    # ========================================================

    positive_count = int(
        (train_df["class_id"] == "1").sum()
    )

    negative_count = int(
        (train_df["class_id"] == "0").sum()
    )

    pos_weight_value = (
        negative_count / positive_count
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [pos_weight_value],
            device=device
        )
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for name, p in model.named_parameters() if not name.startswith("fc.")],
                "lr": BACKBONE_LR
            },
            {
                "params": model.fc.parameters(),
                "lr": CLASSIFIER_LR
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    config = {
        "run_name": RUN_NAME,
        "architecture": "ResNet50",
        "pretrained": "ImageNet",
        "train_csv": str(TRAIN_CSV),
        "val_csv": str(VAL_CSV),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch_size": (
            BATCH_SIZE * ACCUMULATION_STEPS
        ),
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "backbone_lr": BACKBONE_LR,
        "classifier_lr": CLASSIFIER_LR,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "selection_metric": "val_roc_auc",
        "validation_threshold": 0.5,
        "pos_weight": pos_weight_value,
        "train_transform": str(train_transform),
        "val_transform": str(val_transform),
    }

    with (
        RESULT_DIR / "run_config.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False
        )

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    best_auc = -1.0
    best_epoch = 0

    no_improvement = 0

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        print("\n" + "=" * 90)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")
        print("=" * 90)

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        train_loss_sum = 0.0

        total_batches = len(train_loader)

        for batch_idx, (
            images,
            labels,
            indices
        ) in enumerate(train_loader):

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda")
            ):

                logits = model(
                    images
                ).flatten()

                original_loss = criterion(
                    logits,
                    labels
                )

                # Paskutinis kaupimo blokas gali
                # tureti maziau nei 2 batch.
                block_start = (
                    batch_idx //
                    ACCUMULATION_STEPS
                ) * ACCUMULATION_STEPS

                block_size = min(
                    ACCUMULATION_STEPS,
                    total_batches - block_start
                )

                loss = (
                    original_loss / block_size
                )

            scaler.scale(loss).backward()

            is_step = (
                (batch_idx + 1)
                % ACCUMULATION_STEPS == 0
            )

            is_last = (
                batch_idx + 1
                == total_batches
            )

            if is_step or is_last:

                scaler.step(optimizer)

                scaler.update()

                optimizer.zero_grad(
                    set_to_none=True
                )

            train_loss_sum += (
                original_loss.item()
                * len(labels)
            )

        train_loss = (
            train_loss_sum /
            len(train_dataset)
        )

        (
            val_metrics,
            y_true,
            probabilities,
            val_indices
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        current_auc = (
            val_metrics["roc_auc"]
        )

        history_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
                if k != "loss"
            },
            "lr_backbone": (
                optimizer.param_groups[0]["lr"]
            ),
            "lr_classifier": (
                optimizer.param_groups[1]["lr"]
            ),
        }

        history.append(
            history_record
        )

        print(f"Train loss:       {train_loss:.6f}")
        print(
            f"Val loss:         "
            f"{val_metrics['loss']:.6f}"
        )

        print(
            f"Val ROC-AUC:      "
            f"{val_metrics['roc_auc']:.6f}"
        )

        print(
            f"Val PR-AUC:       "
            f"{val_metrics['pr_auc']:.6f}"
        )

        print(
            f"Val Accuracy:     "
            f"{val_metrics['accuracy']:.6f}"
        )

        print(
            f"Val Balanced Acc: "
            f"{val_metrics['balanced_accuracy']:.6f}"
        )

        print(
            f"Val F1:           "
            f"{val_metrics['f1']:.6f}"
        )

        print(
            f"Sensitivity:      "
            f"{val_metrics['sensitivity']:.6f}"
        )

        print(
            f"Specificity:      "
            f"{val_metrics['specificity']:.6f}"
        )

        print(
            f"LR backbone:      "
            f"{optimizer.param_groups[0]['lr']:.8f}"
        )

        print(
            f"LR classifier:    "
            f"{optimizer.param_groups[1]['lr']:.8f}"
        )

        if current_auc > best_auc + 1e-6:

            best_auc = current_auc
            best_epoch = epoch

            no_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": "resnet50",
                    "epoch": epoch,
                    "best_val_roc_auc": best_auc,
                    "image_size": IMAGE_SIZE,
                    "run_name": RUN_NAME,
                    "config": config,
                },
                MODEL_DIR / "best_model.pt"
            )

            # VALID prognozes saugome tik
            # geriausiam checkpoint.
            pred_df = val_df.iloc[
                val_indices
            ].copy()

            pred_df["gt_fracture"] = y_true

            pred_df["fracture_probability"] = (
                probabilities
            )

            pred_df["predicted_fracture"] = (
                probabilities >= 0.5
            ).astype(int)

            pred_df.to_csv(
                RESULT_DIR /
                "best_val_predictions.csv",
                index=False
            )

            with (
                RESULT_DIR /
                "best_val_metrics.json"
            ).open(
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    {
                        "best_epoch": epoch,
                        **val_metrics
                    },
                    f,
                    indent=2
                )

            print("\nNEW BEST MODEL")

            print(
                "Best validation ROC-AUC:",
                round(best_auc, 6)
            )

        else:

            no_improvement += 1

            print(
                "\nNo ROC-AUC improvement:",
                f"{no_improvement}/{PATIENCE}"
            )

        pd.DataFrame(
            history
        ).to_csv(
            RESULT_DIR / "training_history.csv",
            index=False
        )

        scheduler.step(
            current_auc
        )

        if no_improvement >= PATIENCE:

            print("\nEARLY STOPPING")
            break

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 90)
    print("RESNET50 TRAINING FINISHED")
    print("=" * 90)

    print("Best epoch:", best_epoch)

    print(
        "Best validation ROC-AUC:",
        round(best_auc, 6)
    )

    print(
        "Best model:",
        MODEL_DIR / "best_model.pt"
    )

    print(
        "Training history:",
        RESULT_DIR / "training_history.csv"
    )

    print(
        "Best VALID predictions:",
        RESULT_DIR / "best_val_predictions.csv"
    )

    print("\nTEST-212 NOT USED.")
    print("Previous models unchanged.")


if __name__ == "__main__":
    main()
