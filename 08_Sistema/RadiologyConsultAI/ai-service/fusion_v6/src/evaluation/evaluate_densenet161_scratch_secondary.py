from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision.models import densenet161

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from src.data.densenet_dataset import (
    HumerusFractureDataset,
    get_eval_transform,
    SPLIT_FILES,
    IMAGE_SIZE,
    SEED,
)


# ============================================================
# RUN
# ============================================================

RUN_NAME = "mura_humerus_scratch_v1"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "densenet161"
    / RUN_NAME
    / "best_model.pt"
)

RUN_CONFIG_PATH = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "run_config.json"
)

THRESHOLD_JSON = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "threshold_selection"
    / "selected_threshold.json"
)

SECONDARY_CSV = (
    SPLIT_FILES[
        "secondary_evaluation"
    ]
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "secondary_evaluation"
)

PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "secondary_predictions.csv"
)

RESULT_JSON = (
    OUTPUT_DIR
    / "secondary_results.json"
)


BATCH_SIZE = 8
NUM_WORKERS = 0


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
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
        probabilities >= threshold
    ).astype(int)


    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()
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

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    npv = (
        tn / (tn + fn)
        if (tn + fn) > 0
        else 0.0
    )


    return {
        "threshold":
            float(threshold),

        "roc_auc":
            float(
                roc_auc_score(
                    y_true,
                    probabilities,
                )
            ),

        "pr_auc":
            float(
                average_precision_score(
                    y_true,
                    probabilities,
                )
            ),

        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    predictions,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    predictions,
                )
            ),

        "sensitivity":
            float(sensitivity),

        "specificity":
            float(specificity),

        "f1":
            float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),

        "precision_ppv":
            float(precision),

        "npv":
            float(npv),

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
# MAIN
# ============================================================

def main():

    print()
    print("=" * 110)
    print("DENSENET161 SECONDARY HELD-OUT EVALUATION")
    print("=" * 110)


    # --------------------------------------------------------
    # NEPERRAŠOME JAU GAUTO REZULTATO
    # --------------------------------------------------------

    if RESULT_JSON.exists():

        raise RuntimeError(
            "Secondary evaluation jau buvo atliktas:\n"
            f"{RESULT_JSON}"
        )


    for path in [
        MODEL_PATH,
        RUN_CONFIG_PATH,
        THRESHOLD_JSON,
        SECONDARY_CSV,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    # --------------------------------------------------------
    # CONFIG
    # --------------------------------------------------------

    with open(
        RUN_CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        run_config = json.load(f)


    expected_sha = (
        run_config[
            "split_fingerprints"
        ][
            "secondary_csv_sha256"
        ]
    )

    current_sha = sha256_file(
        SECONDARY_CSV
    )


    print(
        "Secondary CSV fingerprint match:",
        current_sha == expected_sha,
    )


    if current_sha != expected_sha:

        raise RuntimeError(
            "Secondary CSV pasikeitė po modelio mokymo."
        )


    # --------------------------------------------------------
    # LOCKED THRESHOLD
    # --------------------------------------------------------

    with open(
        THRESHOLD_JSON,
        "r",
        encoding="utf-8",
    ) as f:

        threshold_data = json.load(f)


    locked_threshold = float(
        threshold_data[
            "selected_threshold"
        ]
    )


    print(
        "Locked threshold:",
        f"{locked_threshold:.6f}",
    )


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "Device:",
        device,
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )


    print()
    print("LOCKED MODEL")
    print("-" * 110)

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"],
    )

    print(
        "Validation ROC-AUC:",
        f"{checkpoint['val_metrics']['roc_auc']:.6f}",
    )


    if checkpoint["image_size"] != IMAGE_SIZE:
        raise RuntimeError(
            "Image size nesutampa."
        )

    if checkpoint["seed"] != SEED:
        raise RuntimeError(
            "Seed nesutampa."
        )


    model = densenet161(
        weights=None
    )

    model.classifier = nn.Linear(
        model.classifier.in_features,
        1,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    model = model.to(
        device
    )

    model.eval()


    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    dataset = HumerusFractureDataset(
        SECONDARY_CSV,
        transform=get_eval_transform(),
    )


    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        drop_last=False,
    )


    print()
    print("SECONDARY DATASET")
    print("-" * 110)

    print(
        "Images:",
        len(dataset),
    )

    print(
        "Patients:",
        dataset.df[
            "patient_id"
        ].nunique(),
    )

    print()

    print(
        dataset.df[
            "class_label"
        ]
        .value_counts()
        .reindex(
            [
                "Fracture",
                "No fracture",
            ],
            fill_value=0,
        )
        .to_string()
    )


    if len(dataset) != 102:

        raise RuntimeError(
            f"Tikėtasi 102 vaizdų, "
            f"bet rasta {len(dataset)}."
        )


    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    y_true = []
    probabilities = []

    patient_ids = []
    sha_values = []
    source_refs = []


    with torch.no_grad():

        for batch in loader:

            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )


            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(
                    device.type == "cuda"
                ),
            ):

                logits = model(
                    images
                )


            probs = torch.sigmoid(
                logits
            )


            y_true.extend(
                batch[
                    "label"
                ]
                .view(-1)
                .cpu()
                .numpy()
                .astype(int)
                .tolist()
            )


            probabilities.extend(
                probs
                .view(-1)
                .cpu()
                .numpy()
                .tolist()
            )


            patient_ids.extend(
                batch[
                    "patient_id"
                ]
            )

            sha_values.extend(
                batch[
                    "sha256"
                ]
            )

            source_refs.extend(
                batch[
                    "source_ref"
                ]
            )


    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )


    # --------------------------------------------------------
    # LOCKED THRESHOLD
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_true,
        probabilities,
        locked_threshold,
    )


    metrics_05 = calculate_metrics(
        y_true,
        probabilities,
        0.5,
    )


    predictions = (
        probabilities
        >= locked_threshold
    ).astype(int)


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    predictions_df = pd.DataFrame(
        {
            "patient_id":
                patient_ids,

            "sha256":
                sha_values,

            "source_ref":
                source_refs,

            "true_label":
                y_true,

            "probability_fracture":
                probabilities,

            "locked_threshold":
                locked_threshold,

            "prediction":
                predictions,

            "correct":
                predictions == y_true,
        }
    )


    predictions_df.to_csv(
        PREDICTIONS_CSV,
        index=False,
        encoding="utf-8-sig",
    )


    result = {
        "run_name":
            RUN_NAME,

        "evaluation":
            "secondary_held_out",

        "checkpoint_epoch":
            int(
                checkpoint["epoch"]
            ),

        "locked_threshold":
            locked_threshold,

        "threshold_source":
            "validation only",

        "images":
            int(len(dataset)),

        "patients":
            int(
                dataset.df[
                    "patient_id"
                ].nunique()
            ),

        "fracture":
            int(
                (y_true == 1).sum()
            ),

        "no_fracture":
            int(
                (y_true == 0).sum()
            ),

        "metrics_locked_threshold":
            metrics,

        "metrics_threshold_0_5_reference":
            metrics_05,

        "secondary_csv_sha256":
            current_sha,

        "threshold_changed":
            False,
    }


    with open(
        RESULT_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("SECONDARY EVALUATION RESULT")
    print("=" * 110)

    print(
        "Threshold:",
        f"{locked_threshold:.6f}",
    )

    print()
    print(
        "ROC-AUC:           ",
        f"{metrics['roc_auc']:.4f}",
    )

    print(
        "PR-AUC:            ",
        f"{metrics['pr_auc']:.4f}",
    )

    print(
        "Accuracy:          ",
        f"{metrics['accuracy']:.4f}",
    )

    print(
        "Balanced accuracy: ",
        f"{metrics['balanced_accuracy']:.4f}",
    )

    print(
        "Sensitivity:       ",
        f"{metrics['sensitivity']:.4f}",
    )

    print(
        "Specificity:       ",
        f"{metrics['specificity']:.4f}",
    )

    print(
        "F1:                ",
        f"{metrics['f1']:.4f}",
    )

    print(
        "Precision / PPV:   ",
        f"{metrics['precision_ppv']:.4f}",
    )

    print(
        "NPV:               ",
        f"{metrics['npv']:.4f}",
    )


    print()
    print("CONFUSION MATRIX")
    print("-" * 110)

    print(
        f"TN = {metrics['tn']}"
    )

    print(
        f"FP = {metrics['fp']}"
    )

    print(
        f"FN = {metrics['fn']}"
    )

    print(
        f"TP = {metrics['tp']}"
    )


    print()
    print("REFERENCE ONLY – THRESHOLD 0.5")
    print("-" * 110)

    print(
        "Balanced accuracy:",
        f"{metrics_05['balanced_accuracy']:.4f}",
    )

    print(
        "Sensitivity:",
        f"{metrics_05['sensitivity']:.4f}",
    )

    print(
        "Specificity:",
        f"{metrics_05['specificity']:.4f}",
    )


    print()
    print("FILES")
    print("-" * 110)

    print(PREDICTIONS_CSV)
    print(RESULT_JSON)


    print()
    print(
        "Threshold changed:",
        False,
    )

    print()
    print("=" * 110)
    print("SECONDARY EVALUATION LOCKED")
    print("=" * 110)


if __name__ == "__main__":
    main()
