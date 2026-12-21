from pathlib import Path
import sys
import json
import random
import hashlib
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from tqdm import tqdm

from torchvision.models import (
    densenet161,
    DenseNet161_Weights,
)


# ============================================================
# PROJECT ROOT / IMPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from src.data.densenet_dataset import (
    create_dataloaders,
    IMAGE_SIZE,
    SEED,
)


# ============================================================
# KONFIGŪRACIJA
# ============================================================

BATCH_SIZE = 8
NUM_WORKERS = 0

MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 7

BACKBONE_LR = 1e-5
CLASSIFIER_LR = 1e-4

WEIGHT_DECAY = 1e-4

SCHEDULER_PATIENCE = 2
SCHEDULER_FACTOR = 0.5

RUN_NAME = "mura_humerus_baseline_v1"


# ============================================================
# KELIAI
# ============================================================

SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "densenet161_new_baseline"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

SECONDARY_CSV = (
    SPLIT_DIR
    / "secondary_evaluation.csv"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


# ============================================================
# SHA256 FAILUI
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


# ============================================================
# METRIKOS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.5,
):

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities
        >= threshold
    ).astype(int)


    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predictions,
        )
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )


    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[
                0,
                1,
            ],
        )
        .ravel()
    )


    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )


    return {
        "accuracy":
            float(accuracy),

        "balanced_accuracy":
            float(
                balanced_accuracy
            ),

        "f1":
            float(f1),

        "roc_auc":
            float(roc_auc),

        "pr_auc":
            float(pr_auc),

        "sensitivity":
            float(sensitivity),

        "specificity":
            float(specificity),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp),
    }


# ============================================================
# MODELIS
# ============================================================

def build_model():

    print()
    print(
        "Loading ImageNet pretrained DenseNet161..."
    )


    weights = (
        DenseNet161_Weights.DEFAULT
    )


    model = densenet161(
        weights=weights
    )


    in_features = (
        model.classifier.in_features
    )


    model.classifier = nn.Linear(
        in_features,
        1,
    )


    return model


# ============================================================
# TRAIN EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    epoch,
    total_epochs,
):

    model.train()


    running_loss = 0.0
    sample_count = 0


    progress = tqdm(
        loader,
        desc=(
            f"Epoch {epoch}/{total_epochs} "
            f"[TRAIN]"
        ),
        leave=False,
    )


    for batch in progress:

        images = batch[
            "image"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(
                device.type
                == "cuda"
            ),
        ):

            logits = model(
                images
            )

            loss = criterion(
                logits,
                labels,
            )


        scaler.scale(
            loss
        ).backward()


        scaler.step(
            optimizer
        )

        scaler.update()


        batch_size = (
            images.size(0)
        )


        running_loss += (
            loss.item()
            * batch_size
        )

        sample_count += (
            batch_size
        )


        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )


    return (
        running_loss
        / sample_count
    )


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()


    running_loss = 0.0
    sample_count = 0

    labels_all = []
    probabilities_all = []


    for batch in tqdm(
        loader,
        desc="[VAL]",
        leave=False,
    ):

        images = batch[
            "image"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )


        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(
                device.type
                == "cuda"
            ),
        ):

            logits = model(
                images
            )

            loss = criterion(
                logits,
                labels,
            )


        probabilities = (
            torch.sigmoid(
                logits
            )
        )


        batch_size = (
            images.size(0)
        )


        running_loss += (
            loss.item()
            * batch_size
        )

        sample_count += (
            batch_size
        )


        labels_all.extend(
            labels
            .detach()
            .cpu()
            .view(-1)
            .numpy()
            .tolist()
        )


        probabilities_all.extend(
            probabilities
            .detach()
            .cpu()
            .view(-1)
            .numpy()
            .tolist()
        )


    mean_loss = (
        running_loss
        / sample_count
    )


    metrics = calculate_metrics(
        labels_all,
        probabilities_all,
        threshold=0.5,
    )


    return (
        mean_loss,
        metrics,
    )


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    val_loss,
    val_metrics,
    pos_weight,
):

    checkpoint = {
        "epoch":
            epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "val_loss":
            val_loss,

        "val_metrics":
            val_metrics,

        "pos_weight":
            pos_weight,

        "image_size":
            IMAGE_SIZE,

        "batch_size":
            BATCH_SIZE,

        "seed":
            SEED,

        "class_mapping": {
            "No fracture": 0,
            "Fracture": 1,
        },

        "architecture":
            "DenseNet161",

        "pretrained":
            "ImageNet",
    }


    torch.save(
        checkpoint,
        path,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
    )


    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )


    args = parser.parse_args()


    if args.smoke_test:

        epochs = 1

        run_name = (
            RUN_NAME
            + "_smoke_test"
        )

    else:

        epochs = args.epochs

        run_name = RUN_NAME


    # --------------------------------------------------------
    # SEED
    # --------------------------------------------------------

    seed_everything(
        SEED
    )


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print()
    print("=" * 110)
    print("DENSENET161 FRACTURE CLASSIFICATION TRAINING")
    print("=" * 110)

    print(
        "Run:",
        run_name,
    )

    print(
        "Device:",
        device,
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

    print(
        "Image size:",
        IMAGE_SIZE,
    )

    print(
        "Batch size:",
        BATCH_SIZE,
    )

    print(
        "Epochs:",
        epochs,
    )

    print(
        "Seed:",
        SEED,
    )


    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    model_dir = (
        PROJECT_ROOT
        / "models"
        / "densenet161"
        / run_name
    )

    result_dir = (
        PROJECT_ROOT
        / "results"
        / "classification"
        / run_name
    )


    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    best_model_path = (
        model_dir
        / "best_model.pt"
    )

    last_model_path = (
        model_dir
        / "last_model.pt"
    )

    history_path = (
        result_dir
        / "training_history.csv"
    )

    config_path = (
        result_dir
        / "run_config.json"
    )


    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    datasets, loaders = (
        create_dataloaders(
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
        )
    )


    train_df = (
        datasets[
            "train"
        ].df
    )


    train_positive = int(
        (
            train_df["class_label"]
            == "Fracture"
        ).sum()
    )

    train_negative = int(
        (
            train_df["class_label"]
            == "No fracture"
        ).sum()
    )


    pos_weight_value = (
        train_negative
        / train_positive
    )


    print()
    print("TRAIN CLASS BALANCE")
    print("-" * 110)

    print(
        "Fracture:",
        train_positive,
    )

    print(
        "No fracture:",
        train_negative,
    )

    print(
        "pos_weight:",
        round(
            pos_weight_value,
            6,
        ),
    )


    # --------------------------------------------------------
    # SPLIT FINGERPRINTS
    # --------------------------------------------------------

    split_fingerprints = {
        "train_csv_sha256":
            sha256_file(
                TRAIN_CSV
            ),

        "val_csv_sha256":
            sha256_file(
                VAL_CSV
            ),

        "test_csv_sha256":
            sha256_file(
                TEST_CSV
            ),

        "secondary_csv_sha256":
            sha256_file(
                SECONDARY_CSV
            ),
    }


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = build_model()

    model = model.to(
        device
    )


    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    pos_weight_tensor = torch.tensor(
        [
            pos_weight_value
        ],
        dtype=torch.float32,
        device=device,
    )


    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=pos_weight_tensor
        )
    )


    # --------------------------------------------------------
    # DIFFERENTIAL LEARNING RATE
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        [
            {
                "params":
                    model.features.parameters(),

                "lr":
                    BACKBONE_LR,
            },
            {
                "params":
                    model.classifier.parameters(),

                "lr":
                    CLASSIFIER_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )


    # --------------------------------------------------------
    # LR SCHEDULER
    #
    # threshold-independent ROC-AUC
    # --------------------------------------------------------

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
        )
    )


    # --------------------------------------------------------
    # AMP
    # --------------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            device.type
            == "cuda"
        ),
    )


    # --------------------------------------------------------
    # RUN CONFIG
    # --------------------------------------------------------

    run_config = {
        "run_name":
            run_name,

        "architecture":
            "DenseNet161",

        "weights":
            "ImageNet pretrained",

        "task":
            "Fracture vs No fracture",

        "image_size":
            IMAGE_SIZE,

        "batch_size":
            BATCH_SIZE,

        "epochs":
            epochs,

        "seed":
            SEED,

        "train_images":
            len(
                datasets[
                    "train"
                ]
            ),

        "val_images":
            len(
                datasets[
                    "val"
                ]
            ),

        "test_images":
            len(
                datasets[
                    "test"
                ]
            ),

        "secondary_images":
            len(
                datasets[
                    "secondary_evaluation"
                ]
            ),

        "train_fracture":
            train_positive,

        "train_no_fracture":
            train_negative,

        "pos_weight":
            pos_weight_value,

        "optimizer":
            "AdamW",

        "backbone_lr":
            BACKBONE_LR,

        "classifier_lr":
            CLASSIFIER_LR,

        "weight_decay":
            WEIGHT_DECAY,

        "scheduler":
            "ReduceLROnPlateau",

        "scheduler_monitor":
            "validation ROC-AUC",

        "early_stopping_monitor":
            "validation ROC-AUC",

        "early_stopping_patience":
            EARLY_STOPPING_PATIENCE,

        "amp":
            (
                device.type
                == "cuda"
            ),

        "device":
            str(device),

        "split_fingerprints":
            split_fingerprints,

        "IMPORTANT":
            (
                "TEST and secondary_evaluation "
                "are NOT evaluated during training."
            ),
    }


    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            run_config,
            f,
            indent=4,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # TRAIN LOOP
    # --------------------------------------------------------

    history = []

    best_val_auc = -np.inf
    epochs_without_improvement = 0


    for epoch in range(
        1,
        epochs + 1,
    ):

        print()
        print("=" * 110)
        print(
            f"EPOCH {epoch}/{epochs}"
        )
        print("=" * 110)


        train_loss = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            total_epochs=epochs,
        )


        val_loss, val_metrics = evaluate(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
        )


        scheduler.step(
            val_metrics[
                "roc_auc"
            ]
        )


        backbone_lr = (
            optimizer
            .param_groups[0]["lr"]
        )

        classifier_lr = (
            optimizer
            .param_groups[1]["lr"]
        )


        row = {
            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_loss":
                val_loss,

            "val_accuracy":
                val_metrics[
                    "accuracy"
                ],

            "val_balanced_accuracy":
                val_metrics[
                    "balanced_accuracy"
                ],

            "val_f1":
                val_metrics[
                    "f1"
                ],

            "val_roc_auc":
                val_metrics[
                    "roc_auc"
                ],

            "val_pr_auc":
                val_metrics[
                    "pr_auc"
                ],

            "val_sensitivity":
                val_metrics[
                    "sensitivity"
                ],

            "val_specificity":
                val_metrics[
                    "specificity"
                ],

            "val_tn":
                val_metrics[
                    "tn"
                ],

            "val_fp":
                val_metrics[
                    "fp"
                ],

            "val_fn":
                val_metrics[
                    "fn"
                ],

            "val_tp":
                val_metrics[
                    "tp"
                ],

            "backbone_lr":
                backbone_lr,

            "classifier_lr":
                classifier_lr,
        }


        history.append(
            row
        )


        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
            encoding="utf-8-sig",
        )


        print()
        print(
            f"Train loss:       "
            f"{train_loss:.6f}"
        )

        print(
            f"Val loss:         "
            f"{val_loss:.6f}"
        )

        print(
            f"Val ROC-AUC:      "
            f"{val_metrics['roc_auc']:.4f}"
        )

        print(
            f"Val PR-AUC:       "
            f"{val_metrics['pr_auc']:.4f}"
        )

        print(
            f"Val Balanced Acc: "
            f"{val_metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Val F1:           "
            f"{val_metrics['f1']:.4f}"
        )

        print(
            f"Sensitivity:      "
            f"{val_metrics['sensitivity']:.4f}"
        )

        print(
            f"Specificity:      "
            f"{val_metrics['specificity']:.4f}"
        )

        print(
            f"LR backbone:      "
            f"{backbone_lr:.8f}"
        )

        print(
            f"LR classifier:    "
            f"{classifier_lr:.8f}"
        )


        # ----------------------------------------------------
        # LAST CHECKPOINT
        # ----------------------------------------------------

        save_checkpoint(
            path=last_model_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            val_loss=val_loss,
            val_metrics=val_metrics,
            pos_weight=pos_weight_value,
        )


        # ----------------------------------------------------
        # BEST CHECKPOINT PAGAL ROC-AUC
        # ----------------------------------------------------

        current_auc = (
            val_metrics[
                "roc_auc"
            ]
        )


        if current_auc > (
            best_val_auc
            + 1e-6
        ):

            best_val_auc = (
                current_auc
            )

            epochs_without_improvement = 0


            save_checkpoint(
                path=best_model_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                val_loss=val_loss,
                val_metrics=val_metrics,
                pos_weight=pos_weight_value,
            )


            print()
            print(
                "NEW BEST MODEL"
            )

            print(
                "Best validation ROC-AUC:",
                f"{best_val_auc:.4f}",
            )


        else:

            epochs_without_improvement += 1


            print()
            print(
                "No ROC-AUC improvement:",
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}",
            )


        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            not args.smoke_test
            and
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print()
            print(
                "EARLY STOPPING"
            )

            break


    # --------------------------------------------------------
    # DONE
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("TRAINING FINISHED")
    print("=" * 110)

    print(
        "Best validation ROC-AUC:",
        f"{best_val_auc:.4f}",
    )

    print(
        "Best model:"
    )

    print(
        best_model_path
    )

    print()
    print(
        "Training history:"
    )

    print(
        history_path
    )

    print()
    print(
        "Run config:"
    )

    print(
        config_path
    )

    print()
    print(
        "TEST and SECONDARY EVALUATION "
        "were NOT used."
    )

    print()
    print("=" * 110)


if __name__ == "__main__":
    main()