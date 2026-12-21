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

TEST_CSV = SPLIT_FILES["test"]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "internal_test"
)

PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "test_predictions.csv"
)

RESULT_JSON = (
    OUTPUT_DIR
    / "internal_test_results.json"
)


# ============================================================
# KONFIGŪRACIJA
# ============================================================

BATCH_SIZE = 8
NUM_WORKERS = 0


# ============================================================
# FUNKCIJOS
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

    ppv = (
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

        "accuracy":
            float(accuracy),

        "balanced_accuracy":
            float(balanced_accuracy),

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

        "ppv_precision":
            float(ppv),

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
    print("DENSENET161 INTERNAL TEST – LOCKED MODEL + LOCKED THRESHOLD")
    print("=" * 110)


    # --------------------------------------------------------
    # SAUGOMĖS NUO ATSITIKTINIO PERRAŠYMO
    # --------------------------------------------------------

    if RESULT_JSON.exists():

        raise RuntimeError(
            "Internal test rezultatas jau egzistuoja:\n"
            f"{RESULT_JSON}\n\n"
            "Jo automatiškai neperrašome."
        )


    # --------------------------------------------------------
    # FAILŲ PATIKRA
    # --------------------------------------------------------

    for path in [
        MODEL_PATH,
        RUN_CONFIG_PATH,
        THRESHOLD_JSON,
        TEST_CSV,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    # --------------------------------------------------------
    # RUN CONFIG
    # --------------------------------------------------------

    with open(
        RUN_CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        run_config = json.load(f)


    expected_test_sha = (
        run_config[
            "split_fingerprints"
        ][
            "test_csv_sha256"
        ]
    )

    current_test_sha = sha256_file(
        TEST_CSV
    )


    print(
        "Test CSV fingerprint match:",
        current_test_sha
        == expected_test_sha,
    )


    if current_test_sha != expected_test_sha:

        raise RuntimeError(
            "TEST CSV pasikeitė po modelio mokymo."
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


    if (
        threshold_data["run_name"]
        != RUN_NAME
    ):

        raise RuntimeError(
            "Threshold priklauso kitam run."
        )


    if (
        threshold_data[
            "test_evaluated"
        ]
        is not False
    ):

        raise RuntimeError(
            "Threshold faile test_evaluated nėra False."
        )


    print(
        "Locked threshold:",
        f"{locked_threshold:.6f}",
    )

    print(
        "Threshold method:",
        threshold_data[
            "threshold_selection_method"
        ],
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
    # CHECKPOINT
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
        "Validation ROC-AUC used for model selection:",
        f"{checkpoint['val_metrics']['roc_auc']:.6f}",
    )

    print(
        "Image size:",
        checkpoint["image_size"],
    )

    print(
        "Seed:",
        checkpoint["seed"],
    )


    if checkpoint["image_size"] != IMAGE_SIZE:

        raise RuntimeError(
            "Checkpoint image size nesutampa."
        )


    if checkpoint["seed"] != SEED:

        raise RuntimeError(
            "Checkpoint seed nesutampa."
        )


    # --------------------------------------------------------
    # MODELIS
    # --------------------------------------------------------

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
    # TIK INTERNAL TEST
    #
    # secondary_evaluation čia sąmoningai nekuriamas.
    # --------------------------------------------------------

    test_dataset = (
        HumerusFractureDataset(
            TEST_CSV,
            transform=get_eval_transform(),
        )
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        drop_last=False,
    )


    print()
    print("INTERNAL TEST SET")
    print("-" * 110)

    print(
        "Images:",
        len(test_dataset),
    )

    print(
        "Patients:",
        test_dataset.df[
            "patient_id"
        ].nunique(),
    )

    print()

    print(
        test_dataset.df[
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


    if len(test_dataset) != 108:

        raise RuntimeError(
            f"Tikėtasi 108 test vaizdų, "
            f"bet rasta {len(test_dataset)}."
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

        for batch in test_loader:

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
    # METRIKOS
    #
    # Threshold NEPARENKAMAS.
    # Naudojamas tik užrakintas VAL threshold.
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold=locked_threshold,
    )


    # 0.5 skaičiuojame tik kaip techninį reference,
    # bet jis NĖRA galutinis sprendimo threshold.

    metrics_05 = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.5,
    )


    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    predictions = (
        probabilities
        >= locked_threshold
    ).astype(int)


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
                predictions
                == y_true,
        }
    )


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    predictions_df.to_csv(
        PREDICTIONS_CSV,
        index=False,
        encoding="utf-8-sig",
    )


    # --------------------------------------------------------
    # RESULT JSON
    # --------------------------------------------------------

    result = {
        "run_name":
            RUN_NAME,

        "evaluation":
            "internal_test",

        "model_path":
            str(MODEL_PATH),

        "checkpoint_epoch":
            int(
                checkpoint["epoch"]
            ),

        "model_selection":
            (
                "Best validation ROC-AUC"
            ),

        "validation_roc_auc_at_selected_model":
            float(
                checkpoint[
                    "val_metrics"
                ][
                    "roc_auc"
                ]
            ),

        "threshold":
            locked_threshold,

        "threshold_source":
            (
                "Validation set only"
            ),

        "threshold_method":
            threshold_data[
                "threshold_selection_method"
            ],

        "test_images":
            int(
                len(test_dataset)
            ),

        "test_patients":
            int(
                test_dataset.df[
                    "patient_id"
                ].nunique()
            ),

        "test_fracture":
            int(
                (
                    y_true == 1
                ).sum()
            ),

        "test_no_fracture":
            int(
                (
                    y_true == 0
                ).sum()
            ),

        "metrics_locked_threshold":
            metrics,

        "metrics_threshold_0_5_reference_only":
            metrics_05,

        "test_csv_sha256":
            current_test_sha,

        "secondary_evaluation_used":
            False,

        "threshold_changed_using_test":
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
    print("INTERNAL TEST RESULT – LOCKED THRESHOLD")
    print("=" * 110)

    print(
        "Threshold:",
        f"{locked_threshold:.6f}",
    )

    print()
    print(
        "ROC-AUC:          ",
        f"{metrics['roc_auc']:.4f}",
    )

    print(
        "PR-AUC:           ",
        f"{metrics['pr_auc']:.4f}",
    )

    print(
        "Accuracy:         ",
        f"{metrics['accuracy']:.4f}",
    )

    print(
        "Balanced accuracy:",
        f"{metrics['balanced_accuracy']:.4f}",
    )

    print(
        "Sensitivity:      ",
        f"{metrics['sensitivity']:.4f}",
    )

    print(
        "Specificity:      ",
        f"{metrics['specificity']:.4f}",
    )

    print(
        "F1:               ",
        f"{metrics['f1']:.4f}",
    )

    print(
        "Precision / PPV:  ",
        f"{metrics['ppv_precision']:.4f}",
    )

    print(
        "NPV:              ",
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

    print(
        PREDICTIONS_CSV
    )

    print(
        RESULT_JSON
    )


    print()
    print(
        "Threshold changed using TEST:",
        False,
    )

    print(
        "Secondary evaluation used:",
        False,
    )


    print()
    print("=" * 110)
    print("INTERNAL TEST EVALUATION LOCKED")
    print("=" * 110)


if __name__ == "__main__":
    main()
